"""Qualitative side-by-side PCA RGB rollout video renderer for Stage-2 Feature Dynamics."""
from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(1, str(SCRIPTS_DIR))

try:
    from . import config_utils
except ImportError:
    try:
        import config_utils
    except ImportError:
        config_utils = None


def _get_cfg(cfg: dict[str, Any], *paths: tuple[str, ...], default: Any = None) -> Any:
    for path in paths:
        cur: Any = cfg
        ok = True
        for key in path:
            if isinstance(cur, dict) and key in cur and cur[key] is not None:
                cur = cur[key]
            else:
                ok = False
                break
        if ok:
            return cur
    return default


def pca_to_rgb01(
    g_centred: np.ndarray,
    components_top3: np.ndarray,
    eigvals_top3: np.ndarray,
) -> np.ndarray:
    """Project centred D-dim features onto fixed train-only top-3 PCA basis at +/- 2 sqrt(lambda).

    Never auto-scales per panel or per frame so norm shrinkage visibly desaturates toward 0.5 grey.
    """
    v3 = np.asarray(components_top3[:3], dtype=np.float32)
    scales = 2.0 * np.sqrt(np.maximum(np.asarray(eigvals_top3[:3], dtype=np.float32), 1e-12))
    proj = np.asarray(g_centred, dtype=np.float32) @ v3.T
    rgb01 = proj / (2.0 * scales[None, :]) + 0.5
    return np.clip(rgb01, 0.0, 1.0)


def _orbit_viewmat(target: np.ndarray, az_deg: float, el_deg: float, radius: float) -> np.ndarray:
    az, el = np.deg2rad(float(az_deg)), np.deg2rad(float(el_deg))
    eye = np.asarray(target, dtype=np.float64) + float(radius) * np.array(
        [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float64
    )
    fwd = np.asarray(target, dtype=np.float64) - eye
    fwd /= max(float(np.linalg.norm(fwd)), 1e-8)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    right /= max(float(np.linalg.norm(right)), 1e-8)
    down = np.cross(fwd, right)
    V = np.eye(4, dtype=np.float32)
    V[:3, :3] = np.stack([right, down, fwd], axis=0).astype(np.float32)
    V[:3, 3] = (-V[:3, :3] @ eye.astype(np.float32)).astype(np.float32)
    return V


def _camera_intrinsics(W: int, H: int, fov_deg: float) -> np.ndarray:
    f = 0.5 * float(H) / max(math.tan(math.radians(float(fov_deg)) * 0.5), 1e-4)
    return np.array([[f, 0.0, W * 0.5], [0.0, f, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)


def _infer_az_from_latent_h5(latent_dir: Path | None, ep_id: int, s0: int, target: np.ndarray) -> float | None:
    if latent_dir is None:
        return None
    h5_path = latent_dir / f"episode_{int(ep_id)}_latents.h5"
    if not h5_path.is_file():
        return None
    try:
        import h5py

        with h5py.File(h5_path, "r") as f:
            if "E" not in f:
                return None
            E = f["E"]
            idx = min(int(s0), E.shape[0] - 1)
            cam_pos = np.asarray(E[idx, 0, :3, 3], dtype=np.float64)
            delta = cam_pos - np.asarray(target, dtype=np.float64)
            if float(np.hypot(delta[0], delta[1])) < 1e-4:
                return None
            return float(np.degrees(np.arctan2(delta[1], delta[0])))
    except Exception:
        return None


def _voxel_centers_from_flat(
    cell_idx: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    grid_xyz: tuple[int, int, int],
) -> np.ndarray:
    nx, ny, nz = (int(v) for v in grid_xyz)
    idx = np.asarray(cell_idx, dtype=np.int64)
    iz = idx // (nx * ny)
    rem = idx % (nx * ny)
    iy = rem // nx
    ix = rem % nx
    ijk = np.stack([ix, iy, iz], axis=-1).astype(np.float32)
    size = (np.asarray(bounds_max, dtype=np.float32) - np.asarray(bounds_min, dtype=np.float32)) / np.array(
        [nx, ny, nz], dtype=np.float32
    )
    return np.asarray(bounds_min, dtype=np.float32)[None, :] + (ijk + 0.5) * size[None, :]


def _cell_index_np(xyz: np.ndarray, bounds_min: np.ndarray, bounds_max: np.ndarray, grid_xyz: tuple[int, int, int]) -> np.ndarray:
    g = np.asarray(grid_xyz, dtype=np.int64)
    lo = np.asarray(bounds_min, dtype=np.float32)
    size = (np.asarray(bounds_max, dtype=np.float32) - lo) / g.astype(np.float32)
    ijk = ((np.asarray(xyz, dtype=np.float32) - lo) / size).astype(np.int64)
    ijk = np.clip(ijk, 0, g - 1)
    return (ijk[:, 2] * g[1] + ijk[:, 1]) * g[0] + ijk[:, 0]


def render_point_cloud_panel(
    pts_xyz: np.ndarray,
    rgb01: np.ndarray,
    viewmat: np.ndarray,
    K: np.ndarray,
    W: int,
    H: int,
    point_radius_px: int = 2,
    bg_rgb: tuple[int, int, int] = (245, 246, 248),
) -> np.ndarray:
    """Render 3D coloured points onto an RGB uint8 canvas via painter's-order disk splatting."""
    canvas = np.empty((H, W, 3), dtype=np.uint8)
    canvas[:, :] = bg_rgb
    if len(pts_xyz) == 0:
        return canvas

    p_cam = np.asarray(pts_xyz, dtype=np.float32) @ viewmat[:3, :3].T + viewmat[:3, 3]
    z = p_cam[:, 2]
    ok = z > 0.05
    if not np.any(ok):
        return canvas

    p_cam = p_cam[ok]
    z = z[ok]
    col = np.clip(np.asarray(rgb01, dtype=np.float32)[ok] * 255.0, 0.0, 255.0).astype(np.uint8)

    u = np.rint(K[0, 0] * p_cam[:, 0] / z + K[0, 2]).astype(np.int32)
    v = np.rint(K[1, 1] * p_cam[:, 1] / z + K[1, 2]).astype(np.int32)
    in_bounds = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if not np.any(in_bounds):
        return canvas

    u = u[in_bounds]
    v = v[in_bounds]
    z = z[in_bounds]
    col = col[in_bounds]

    order = np.argsort(z)[::-1]
    u = u[order]
    v = v[order]
    col = col[order]

    r = max(0, int(point_radius_px))
    if r == 0:
        canvas[v, u] = col
        return canvas

    offsets = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dx * dx + dy * dy <= r * r + 1]
    for dy, dx in offsets:
        yy = np.clip(v + dy, 0, H - 1)
        xx = np.clip(u + dx, 0, W - 1)
        canvas[yy, xx] = col
    return canvas


def _annotate_grid_frame(
    panels: list[tuple[str, np.ndarray]],
    header_text: str,
) -> np.ndarray:
    """Compose 4 panels side-by-side with clean labels and a top status banner."""
    tile_h, tile_w = panels[0][1].shape[:2]
    bar_h = 26
    top_h = 30
    total_w = tile_w * len(panels)
    total_h = top_h + bar_h + tile_h
    if total_w % 2:
        total_w += 1
    if total_h % 2:
        total_h += 1

    frame = np.full((total_h, total_w, 3), 24, dtype=np.uint8)
    for idx, (_, img) in enumerate(panels):
        x0 = idx * tile_w
        frame[top_h + bar_h : top_h + bar_h + tile_h, x0 : x0 + tile_w] = img

    try:
        from PIL import Image, ImageDraw

        pil_img = Image.fromarray(frame)
        draw = ImageDraw.Draw(pil_img)
        draw.text((10, 8), header_text, fill=(240, 240, 245))
        for idx, (label, _) in enumerate(panels):
            x0 = idx * tile_w
            draw.rectangle([x0, top_h, x0 + tile_w - 1, top_h + bar_h - 1], fill=(42, 46, 54))
            draw.text((x0 + 8, top_h + 6), label, fill=(235, 240, 248))
        return np.asarray(pil_img, dtype=np.uint8)
    except Exception:
        return frame


def write_mp4_atomic(frames: list[np.ndarray], out_path: str | Path, fps: float = 5.0) -> Path:
    """Encode RGB uint8 frames to H.264/MP4 atomically via PyAV, ffmpeg CLI, or cv2."""
    if not frames:
        raise ValueError("Cannot write video with zero frames")
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.stem}.{os.getpid()}.tmp.mp4")

    h, w = frames[0].shape[:2]
    even_h = h - (h % 2)
    even_w = w - (w % 2)
    clipped = [np.ascontiguousarray(f[:even_h, :even_w, :3], dtype=np.uint8) for f in frames]

    # 1. Try PyAV (included in 3dws cluster env)
    try:
        import av

        container = av.open(str(tmp), mode="w")
        try:
            codec_name = "libx264"
            try:
                stream = container.add_stream(codec_name, rate=max(1, int(round(fps))))
            except Exception:
                stream = container.add_stream("mpeg4", rate=max(1, int(round(fps))))
            stream.width = even_w
            stream.height = even_h
            stream.pix_fmt = "yuv420p"
            for arr in clipped:
                vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
                for packet in stream.encode(vf):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        finally:
            container.close()
        if tmp.is_file() and tmp.stat().st_size > 0:
            os.replace(tmp, target)
            return target
    except Exception:
        if tmp.exists():
            tmp.unlink()

    # 2. Try ffmpeg CLI
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{even_w}x{even_h}",
            "-r",
            f"{float(fps):.3f}",
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(tmp),
        ]
        ff_env = dict(os.environ)
        ff_env.setdefault("OMP_NUM_THREADS", "1")
        ff_env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        proc = subprocess.run(cmd, input=b"".join(arr.tobytes() for arr in clipped), capture_output=True, env=ff_env)
        if proc.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 0:
            os.replace(tmp, target)
            return target
        if tmp.exists():
            tmp.unlink()

    # 3. Fallback to OpenCV VideoWriter
    import cv2

    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (even_w, even_h))
    try:
        for arr in clipped:
            writer.write(np.ascontiguousarray(arr[..., ::-1]))
    finally:
        writer.release()
    if not tmp.is_file() or tmp.stat().st_size <= 0:
        raise RuntimeError(f"Failed to write video {target} via PyAV, ffmpeg, and cv2")
    os.replace(tmp, target)
    return target


def select_representative_windows(
    val_loader: Any,
    occ_cache: dict[tuple[int, int], np.ndarray],
    n_hist: int,
    horizon: int,
    n_windows: int = 6,
) -> list[dict[str, Any]]:
    """Select top active-motion validation windows, prioritizing episode diversity."""
    candidates: list[dict[str, Any]] = []
    for batch in val_loader:
        z = batch["z_seq"]
        act = batch["actions"]
        obj_occ = batch["obj_occ"]
        ep_ids = [int(x) for x in batch["ep_id"].tolist()]
        start_frames = [int(x) for x in batch["start_frame"].tolist()]
        B = z.shape[0]
        for b in range(B):
            ep_id = ep_ids[b]
            sf = start_frames[b]
            s0 = sf + n_hist - 1
            obj_s0 = obj_occ[b, n_hist - 1] > 0.5
            occ_s0 = set(occ_cache.get((ep_id, s0), np.empty(0, dtype=np.int32)).tolist())
            score = 0.0
            for h in range(1, horizon + 1):
                obj_t = obj_occ[b, n_hist - 1 + h] > 0.5
                score += float((obj_t ^ obj_s0).sum().item())
                occ_t = occ_cache.get((ep_id, s0 + h), np.empty(0, dtype=np.int32))
                if len(occ_t):
                    newly = sum(1 for c in occ_t.tolist() if c not in occ_s0)
                    score += 0.1 * float(newly)
            candidates.append(
                {
                    "score": score,
                    "ep_id": ep_id,
                    "start_frame": sf,
                    "s0": s0,
                    "z_seq": z[b : b + 1].clone(),
                    "actions": act[b : b + 1].clone(),
                    "obj_occ": obj_occ[b : b + 1].clone(),
                }
            )

    candidates.sort(key=lambda item: (-item["score"], item["ep_id"], item["start_frame"]))
    chosen: list[dict[str, Any]] = []
    seen_eps: set[int] = set()
    for item in candidates:
        if item["ep_id"] in seen_eps:
            continue
        chosen.append(item)
        seen_eps.add(item["ep_id"])
        if len(chosen) >= n_windows:
            return chosen
    for item in candidates:
        if item not in chosen:
            chosen.append(item)
            if len(chosen) >= n_windows:
                break
    return chosen


def _geometry_and_colors_gt_occ(
    pf: Any,
    ep_id: int,
    t_ep: int,
    cell_idx: np.ndarray,
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    grid_xyz: tuple[int, int, int],
    panel_g_list: list[np.ndarray],
    v3: np.ndarray,
    eig3: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Map cell-level PCA RGB colours onto dense point cloud if ``pf.points`` exists, else voxel centres."""
    panel_rgbs_cell = [pca_to_rgb01(g, v3, eig3) for g in panel_g_list]
    if hasattr(pf, "points"):
        try:
            pts, _ = pf.points(ep_id, t_ep)
            pts = np.asarray(pts, dtype=np.float32)
            in_box = np.all((pts >= bounds_min) & (pts <= bounds_max), axis=1)
            pts = pts[in_box]
            if len(pts) > 0 and len(cell_idx) > 0:
                nx, ny, nz = (int(v) for v in grid_xyz)
                lut = np.full(nx * ny * nz, -1, dtype=np.int32)
                lut[np.asarray(cell_idx, dtype=np.int64)] = np.arange(len(cell_idx), dtype=np.int32)
                pt_cells = _cell_index_np(pts, bounds_min, bounds_max, grid_xyz)
                pos = lut[pt_cells]
                valid = pos >= 0
                if np.any(valid):
                    pts_valid = pts[valid]
                    pos_valid = pos[valid]
                    return pts_valid, [rgb[pos_valid] for rgb in panel_rgbs_cell]
        except Exception:
            pass

    pts_vox = _voxel_centers_from_flat(cell_idx, bounds_min, bounds_max, grid_xyz)
    return pts_vox, panel_rgbs_cell


@torch.no_grad()
def render_representative_videos(
    geo_exec: Any,
    feat_exec: Any,
    ae: Any,
    val_loader: Any,
    occ_cache: dict[tuple[int, int], np.ndarray],
    pf: Any,
    stats_data: Any,
    cfg: dict[str, Any],
    n_hist: int,
    horizon: int,
    base: int,
    out_dir: str | Path,
    device: str | torch.device,
    bounds_min: Iterable[float] | None = None,
    bounds_max: Iterable[float] | None = None,
    grid_xyz: Iterable[int] | None = None,
    val_latent_dir: str | Path | None = None,
) -> list[Path]:
    """Render side-by-side 4-panel PCA RGB rollout videos on ``best.pth``."""
    from train_dyn import feat_step, geo_step

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    use_cuda = torch.cuda.is_available() and dev.type == "cuda"
    use_bf16 = bool(_get_cfg(cfg, ("bf16",), default=True)) and use_cuda

    n_windows = int(_get_cfg(cfg, ("videos", "n_windows"), default=6))
    fps = float(_get_cfg(cfg, ("videos", "fps"), default=5.0))
    panel_w = int(_get_cfg(cfg, ("videos", "panel_width"), default=360))
    panel_h = int(_get_cfg(cfg, ("videos", "panel_height"), default=320))
    el_deg = float(_get_cfg(cfg, ("videos", "cam_el_deg"), default=28.0))
    radius = float(_get_cfg(cfg, ("videos", "cam_radius"), default=0.85))
    fov_deg = float(_get_cfg(cfg, ("videos", "cam_fov_deg"), default=46.0))
    point_r = int(_get_cfg(cfg, ("videos", "point_radius_px"), default=2))
    az_cfg = _get_cfg(cfg, ("videos", "cam_az_deg"), default="auto")
    render_pred_occ = bool(_get_cfg(cfg, ("videos", "render_pred_occ"), default=False))

    infer_hist_noise = float(_get_cfg(cfg, ("infer_hist_noise",), default=0.1))
    future_cond = float(_get_cfg(cfg, ("future_slot_noise_cond",), default=1.0))
    future_geo = str(_get_cfg(cfg, ("future_geo",), default="pred"))
    rollout_renorm = str(_get_cfg(cfg, ("rollout_renorm",), default="off"))
    val_seed = int(_get_cfg(cfg, ("val_seed", "seed"), ("seed",), default=42))

    if bounds_min is None:
        xr = _get_cfg(cfg, ("x_range",), default=[-0.3027, 0.3027])
        yr = _get_cfg(cfg, ("y_range",), default=[-0.3281, 0.3281])
        zr = _get_cfg(cfg, ("z_range",), default=[-0.09, 0.36])
        bmin = np.array([xr[0], yr[0], zr[0]], dtype=np.float32)
        bmax = np.array([xr[1], yr[1], zr[1]], dtype=np.float32)
    else:
        bmin = np.asarray(list(bounds_min), dtype=np.float32)
        bmax = np.asarray(list(bounds_max), dtype=np.float32)

    if grid_xyz is None:
        g_cfg = _get_cfg(cfg, ("grid",), default=[64, 64, 32])
        g_xyz = (int(g_cfg[0]), int(g_cfg[1]), int(g_cfg[2]))
    else:
        g_list = list(grid_xyz)
        g_xyz = (int(g_list[0]), int(g_list[1]), int(g_list[2]))

    stats_mu = np.asarray(stats_data["mu"], dtype=np.float32)
    stats_mu_t = torch.from_numpy(stats_mu).to(dev)
    ae_mu_t = ae.feat_mu.to(device=dev, dtype=torch.float32)
    v3 = np.asarray(stats_data["components"][:3], dtype=np.float32)
    eig3 = np.asarray(stats_data["eigvals"][:3], dtype=np.float32)

    if val_latent_dir is None:
        lat_dir_str = _get_cfg(cfg, ("resolved_paths", "val_latent_dir"), default=None)
        val_lat_path = Path(lat_dir_str) if lat_dir_str else None
    else:
        val_lat_path = Path(val_latent_dir)

    target = ((bmin + bmax) * 0.5).astype(np.float64) + np.array([0.0, 0.0, -0.02], dtype=np.float64)
    K = _camera_intrinsics(panel_w, panel_h, fov_deg)

    windows = select_representative_windows(val_loader, occ_cache, n_hist=n_hist, horizon=horizon, n_windows=n_windows)
    written: list[Path] = []
    if not windows:
        return written

    feat_exec.eval()
    if geo_exec is not None:
        geo_exec.eval()
    ae.eval()

    for w_idx, win in enumerate(windows):
        ep_id = int(win["ep_id"])
        s0 = int(win["s0"])
        z = win["z_seq"].to(dev)
        act = win["actions"].to(dev)
        obj_occ = win["obj_occ"].to(dev)

        if str(az_cfg).lower() == "auto":
            az_deg = _infer_az_from_latent_h5(val_lat_path, ep_id, s0, target)
            if az_deg is None:
                az_deg = -129.0
        else:
            az_deg = float(az_cfg)
        viewmat = _orbit_viewmat(target, az_deg, el_deg, radius)

        gen_geo = torch.Generator(device=dev).manual_seed(val_seed + w_idx)
        gen_feat = torch.Generator(device=dev).manual_seed(val_seed + 10007 + w_idx)

        z_hist = z[:, :n_hist].clone()
        z_s0_feat = z[:, n_hist - 1, base:].float()
        occ_s0_np = occ_cache.get((ep_id, s0), np.empty(0, dtype=np.int32))
        occ_s0_set = set(occ_s0_np.tolist())
        obj_s0_flat = obj_occ[0, n_hist - 1].reshape(-1) > 0.5

        frames_gt_occ: list[np.ndarray] = []
        frames_pred_occ: list[np.ndarray] = []

        for step in range(horizon):
            h = step + 1
            t_loc = n_hist + step
            t_ep = s0 + h
            ah = act[:, t_loc - n_hist : t_loc]
            an = act[:, t_loc : t_loc + 1]

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and use_cuda)):
                if future_geo == "pred":
                    g = geo_step(
                        geo_exec,
                        z_hist[:, :, :base],
                        ah,
                        an,
                        hist_noise=infer_hist_noise,
                        future_cond=future_cond,
                        generator=gen_geo,
                    ).float()
                else:
                    g = z[:, t_loc : t_loc + 1, :base].float()
                ns = torch.full((1, n_hist), infer_hist_noise, device=dev, dtype=z_hist.dtype)
                pred = feat_step(
                    feat_exec,
                    z_hist,
                    ah,
                    an,
                    ns,
                    g,
                    future_cond=future_cond,
                    generator=gen_feat,
                ).float()

            pred_feat = pred[:, 0, base:]
            if rollout_renorm == "decode_only":
                pred_feat_dec = F.normalize(pred_feat, dim=1, eps=1e-8)
            else:
                pred_feat_dec = pred_feat
            gt_feat = z[:, t_loc, base:].float()

            cell_idx_np, cell_feat_np, _ = pf.frame(ep_id, t_ep)
            cell_idx_np = np.asarray(cell_idx_np, dtype=np.int64)
            cb = torch.zeros(len(cell_idx_np), dtype=torch.long, device=dev)
            ci_t = torch.from_numpy(cell_idx_np).to(dev)
            cf_t = torch.from_numpy(np.asarray(cell_feat_np, dtype=np.float32)).to(dev)

            t_gt = F.normalize(cf_t, dim=-1, eps=1e-6)
            g_gt = t_gt - stats_mu_t

            g_ae = ae.feature_decoder(gt_feat, cb, ci_t).float() + ae_mu_t - stats_mu_t
            g_pred = ae.feature_decoder(pred_feat_dec, cb, ci_t).float() + ae_mu_t - stats_mu_t
            g_pers = ae.feature_decoder(z_s0_feat, cb, ci_t).float() + ae_mu_t - stats_mu_t

            obj_t_flat = obj_occ[0, t_loc].reshape(-1) > 0.5
            newly_mask = torch.tensor([int(c) not in occ_s0_set for c in cell_idx_np], dtype=torch.bool, device=dev)
            mov_mask = newly_mask | obj_s0_flat[ci_t] | obj_t_flat[ci_t]
            if bool(mov_mask.any()):
                cos_c_mov = float(F.cosine_similarity(g_pred[mov_mask], g_gt[mov_mask], dim=-1, eps=1e-6).mean().item())
            else:
                cos_c_mov = float(F.cosine_similarity(g_pred, g_gt, dim=-1, eps=1e-6).mean().item())

            pts_gt, rgbs = _geometry_and_colors_gt_occ(
                pf,
                ep_id,
                t_ep,
                cell_idx_np,
                bmin,
                bmax,
                g_xyz,
                [g_gt.cpu().numpy(), g_ae.cpu().numpy(), g_pred.cpu().numpy(), g_pers.cpu().numpy()],
                v3,
                eig3,
            )

            titles = [
                "1. GT VINO Features",
                "2. Stage-1 AE Ceiling (ae_recon)",
                "3. Stage-2 Dynamics (pred)",
                "4. Persistence (frame s0 frozen)",
            ]
            panel_imgs = [
                (ttl, render_point_cloud_panel(pts_gt, rgb, viewmat, K, panel_w, panel_h, point_radius_px=point_r))
                for ttl, rgb in zip(titles, rgbs)
            ]
            header = f"ep {ep_id:03d} | s0 {s0:03d} | step h={h:02d}/{horizon:02d} ({h / 15.0:.2f}s) | cos_c_mov={cos_c_mov:.3f}"
            frames_gt_occ.append(_annotate_grid_frame(panel_imgs, header))

            if render_pred_occ and hasattr(ae, "decode"):
                gt_occ_pts = _voxel_centers_from_flat(cell_idx_np, bmin, bmax, g_xyz)
                pred_geo_full = torch.cat([g[:, 0], pred_feat_dec], dim=1)
                occ_pred_logits = ae.decode(pred_geo_full, occ_mask_0=None, use_gt_mask=False)["scene_occ_0"].reshape(-1)
                idx_pred = torch.nonzero(occ_pred_logits > 0).squeeze(1)
                z_s0_full = z[:, n_hist - 1, :base].float()
                occ_s0_logits = ae.decode(z_s0_full, occ_mask_0=None, use_gt_mask=False)["scene_occ_0"].reshape(-1)
                idx_s0 = torch.nonzero(occ_s0_logits > 0).squeeze(1)

                g_pred_occ = ae.feature_decoder(pred_feat_dec, torch.zeros_like(idx_pred), idx_pred).float() + ae_mu_t - stats_mu_t
                g_pers_occ = ae.feature_decoder(z_s0_feat, torch.zeros_like(idx_s0), idx_s0).float() + ae_mu_t - stats_mu_t

                pts_pred_occ = _voxel_centers_from_flat(idx_pred.cpu().numpy(), bmin, bmax, g_xyz)
                pts_pers_occ = _voxel_centers_from_flat(idx_s0.cpu().numpy(), bmin, bmax, g_xyz)
                pred_occ_panels = [
                    ("1. GT VINO Features", render_point_cloud_panel(gt_occ_pts, pca_to_rgb01(g_gt.cpu().numpy(), v3, eig3), viewmat, K, panel_w, panel_h, point_radius_px=point_r)),
                    ("2. Stage-1 AE Ceiling", render_point_cloud_panel(gt_occ_pts, pca_to_rgb01(g_ae.cpu().numpy(), v3, eig3), viewmat, K, panel_w, panel_h, point_radius_px=point_r)),
                    ("3. Stage-2 Pred (pred occ)", render_point_cloud_panel(pts_pred_occ, pca_to_rgb01(g_pred_occ.cpu().numpy(), v3, eig3), viewmat, K, panel_w, panel_h, point_radius_px=point_r)),
                    ("4. Persistence (s0 occ)", render_point_cloud_panel(pts_pers_occ, pca_to_rgb01(g_pers_occ.cpu().numpy(), v3, eig3), viewmat, K, panel_w, panel_h, point_radius_px=point_r)),
                ]
                frames_pred_occ.append(_annotate_grid_frame(pred_occ_panels, header + " [pred_occ]"))

            nxt_feat = pred[:, :, base:].detach()
            if rollout_renorm == "feedback":
                nxt_feat = F.normalize(nxt_feat, dim=2, eps=1e-8)
            nxt = torch.cat([g.to(dtype=z_hist.dtype), nxt_feat.to(dtype=z_hist.dtype)], dim=2)
            z_hist = torch.cat([z_hist[:, 1:], nxt], dim=1)

        out_mp4 = out_path / f"ep{ep_id:03d}_s{s0:03d}_pca_rollout.mp4"
        written.append(write_mp4_atomic(frames_gt_occ, out_mp4, fps=fps))
        if frames_pred_occ:
            out_pred_mp4 = out_path / f"ep{ep_id:03d}_s{s0:03d}_pca_rollout_pred_occ.mp4"
            written.append(write_mp4_atomic(frames_pred_occ, out_pred_mp4, fps=fps))

    return written


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=None, help="YAML run config (falls back to <run-dir>/config.yaml)")
    p.add_argument("--set", action="append", nargs="+", default=None, metavar="KEY=VAL")
    p.add_argument("--run-dir", default=None, help="Run directory containing checkpoints/best.pth and config.yaml")
    p.add_argument("--checkpoint", default=None, help="Dynamics checkpoint (default: <run-dir>/checkpoints/best.pth)")
    p.add_argument("--features-root", default=None)
    p.add_argument("--base-ckpt-root", default=None)
    p.add_argument("--exp-root", default=None)
    p.add_argument("--lat-root", default=None)
    p.add_argument("--val-latent-dir", default=None)
    p.add_argument("--parent-ae-ckpt", default=None)
    p.add_argument("--geo-model", default=None)
    p.add_argument("--stats-path", default=None)
    p.add_argument("--out-dir", default=None, help="Video output dir (default: <run-dir>/eval/videos)")
    p.add_argument("--render-pred-occ", action="store_true", help="Also render secondary video on predicted occupancy")
    args = p.parse_args(argv)

    global config_utils
    if config_utils is None:
        import config_utils as _config_utils

        config_utils = _config_utils

    from torch.utils.data import DataLoader, Subset
    from datasets.latent_seq import LatentSeqDataset
    from datasets.point_features import PointFeatures
    from models.build import load_vae
    from tasks import TASKS
    from train_dyn import (
        _strip_orig_mod,
        build_dynamics_model,
        build_occ_cache,
        load_frozen_geo_model,
        resolve_ar_schedule,
        select_val_indices,
    )

    cfg_path: str | Path | None = args.config
    if cfg_path is None and args.run_dir is not None:
        cand = Path(args.run_dir) / "config.yaml"
        if cand.is_file():
            cfg_path = cand
    if cfg_path is None:
        raise SystemExit("Pass --config or --run-dir containing config.yaml")

    overrides = config_utils._flatten_overrides(args.set)
    cfg = config_utils.load_config(cfg_path, overrides=overrides)
    if args.render_pred_occ:
        cfg.setdefault("videos", {})["render_pred_occ"] = True

    exp_root = args.exp_root or os.environ.get("EXP_ROOT") or _get_cfg(cfg, ("paths", "exp_root"))
    features_root = args.features_root or os.environ.get("FEAT") or _get_cfg(cfg, ("paths", "features_root"))
    base_ckpt_root = args.base_ckpt_root or os.environ.get("BASE_CKPT") or _get_cfg(cfg, ("paths", "base_ckpt_root"))
    lat_root = args.lat_root or os.environ.get("LAT") or (str(Path(exp_root) / "latents") if exp_root else None)

    run_dir = Path(args.run_dir) if args.run_dir else (Path(exp_root) / config_utils.relative_experiment_dir(cfg))
    ckpt_path = Path(args.checkpoint) if args.checkpoint else (run_dir / "checkpoints" / "best.pth")
    stats_path = Path(args.stats_path) if args.stats_path else (
        Path(_get_cfg(cfg, ("resolved_paths", "stats_path"), default=""))
        if _get_cfg(cfg, ("resolved_paths", "stats_path"))
        else Path(exp_root) / config_utils.relative_stats_dir(cfg) / "stats.npz"
    )
    parent_ae_run = config_utils.resolve_parent_ae_run_name(cfg)
    val_lat_dir = Path(args.val_latent_dir) if args.val_latent_dir else (
        Path(_get_cfg(cfg, ("resolved_paths", "val_latent_dir")))
        if _get_cfg(cfg, ("resolved_paths", "val_latent_dir"))
        else Path(lat_root) / parent_ae_run / "val"
    )
    parent_ae_ckpt = Path(args.parent_ae_ckpt) if args.parent_ae_ckpt else (
        Path(_get_cfg(cfg, ("resolved_paths", "parent_ae_ckpt")))
        if _get_cfg(cfg, ("resolved_paths", "parent_ae_ckpt"))
        else config_utils.resolve_parent_ae_ckpt_path(cfg, exp_root=exp_root, base_ckpt_root=base_ckpt_root)
    )
    geo_ckpt = Path(args.geo_model) if args.geo_model else (
        Path(_get_cfg(cfg, ("resolved_paths", "base_dyn_ckpt")))
        if _get_cfg(cfg, ("resolved_paths", "base_dyn_ckpt"))
        else config_utils.resolve_base_dyn_ckpt_path(cfg, base_ckpt_root=base_ckpt_root)
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    task_name = str(cfg.get("task", "droid_cup_bowl"))
    T_ = TASKS[task_name]
    lo = [float(x) for x in (T_["x_range"][0], T_["y_range"][0], T_["z_range"][0])]
    hi = [float(x) for x in (T_["x_range"][1], T_["y_range"][1], T_["z_range"][1])]
    grid_xyz = tuple(int(v) for v in cfg.get("grid", T_["grid"]))

    geo_model, amean, astd, _, _ = load_frozen_geo_model(geo_ckpt, device)
    ae = load_vae(torch.load(parent_ae_ckpt, map_location="cpu", weights_only=False), device).eval()
    stats_npz = np.load(stats_path, allow_pickle=False)
    pf = PointFeatures(features_root, str(cfg["feature_model"]), int(cfg["feature_zoom"]), lo, hi, grid_xyz)

    ar_values, _ = resolve_ar_schedule(cfg)
    val_max_ar = int(cfg.get("val_max_ar", max(ar_values)))
    n_hist = int(cfg.get("n_history", geo_model.T - 1))
    val_horizon = 1 + val_max_ar
    seq_len = n_hist + 1 + max(val_max_ar, max(ar_values))

    val_ds = LatentSeqDataset(val_lat_dir, seq_len, action_mean=amean, action_std=astd, return_meta=True)
    val_idx = select_val_indices(val_ds, int(cfg.get("val_windows", 160)))
    val_loader = DataLoader(Subset(val_ds, val_idx), batch_size=int(cfg.get("val_batch_size", 4)), shuffle=False)
    occ_cache = build_occ_cache(pf, [(val_ds, val_idx)], n_hist=n_hist, horizon=val_horizon)

    groups = val_ds.latent_groups
    base = int(groups[0] + groups[1])
    C = sum(int(g) for g in groups)
    feat_model = build_dynamics_model(C, val_ds.action_dim, n_hist, cfg=cfg).to(device)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    feat_model.load_state_dict(_strip_orig_mod(ck["model_state_dict"]))
    feat_model.eval()

    out_dir = Path(args.out_dir) if args.out_dir else (run_dir / "eval" / "videos")
    videos = render_representative_videos(
        geo_exec=geo_model,
        feat_exec=feat_model,
        ae=ae,
        val_loader=val_loader,
        occ_cache=occ_cache,
        pf=pf,
        stats_data=stats_npz,
        cfg=cfg,
        n_hist=n_hist,
        horizon=val_horizon,
        base=base,
        out_dir=out_dir,
        device=device,
        bounds_min=lo,
        bounds_max=hi,
        grid_xyz=grid_xyz,
        val_latent_dir=val_lat_dir,
    )
    for vp in videos:
        print(f"wrote {vp}", flush=True)


if __name__ == "__main__":
    main()
