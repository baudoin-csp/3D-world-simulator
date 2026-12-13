"""Matched PCA k=1..128 vs. Stage-1 AE evaluation on cached validation frames.

Computes exact voxel-weighted metrics across all occupied voxels and semantic splits
(all, object, gripper, rest = arm U scene) on the same validation frames and masks.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(1, str(SCRIPTS_DIR))

SCENE = 0
ARM = 1
GRIPPER = 2
OBJECT = 3
SPLITS = ("all", "object", "gripper", "rest")


def _unpack_mask(packed_row: np.ndarray, height: int, width: int) -> np.ndarray:
    arr = np.asarray(packed_row)
    if arr.ndim == 2 and arr.shape == (height, width):
        return arr.astype(bool)
    return np.unpackbits(arr)[: height * width].reshape(height, width).astype(bool)


def _cell_index(xyz: np.ndarray, bounds_min: Any, bounds_max: Any, grid_xyz: Any) -> np.ndarray:
    """Flat latent-cell index matching datasets.point_features.cell_index."""
    try:
        from datasets.point_features import cell_index

        return cell_index(xyz, bounds_min, bounds_max, grid_xyz)
    except ImportError:
        g = np.asarray(grid_xyz, np.int64)
        lo = np.asarray(bounds_min, np.float32)
        size = (np.asarray(bounds_max, np.float32) - lo) / g.astype(np.float32)
        ijk = ((np.asarray(xyz, np.float32) - lo) / size).astype(np.int64)
        ijk = np.clip(ijk, 0, g - 1)
        return (ijk[:, 2] * g[1] + ijk[:, 1]) * g[0] + ijk[:, 0]


def _render_obj_labels_fallback(h5_file: Any, cam_id: int, t: int, pts_world: np.ndarray) -> np.ndarray:
    try:
        from datasets.aloha_packed import _render_obj_labels

        return _render_obj_labels(h5_file, cam_id, t, pts_world)
    except ImportError:
        lab = np.zeros(len(pts_world), np.uint8)
        if len(pts_world) == 0:
            return lab
        g = h5_file[f"render/camera_{cam_id}"]
        vr = np.asarray(g["viewmat"][t], dtype=np.float32)
        if not np.isfinite(vr).all():
            return lab
        hw = (int(g.attrs["H"]), int(g.attrs["W"]))
        m = np.unpackbits(g["obj_mask"][t])[: hw[0] * hw[1]].reshape(hw)
        K = np.asarray(g["K"][t], dtype=np.float32)
        pc = pts_world @ vr[:3, :3].T + vr[:3, 3]
        z = pc[:, 2]
        ok = z > 0.01
        u = (K[0, 0] * pc[:, 0] / np.where(ok, z, 1.0) + K[0, 2]).astype(np.int64)
        v = (K[1, 1] * pc[:, 1] / np.where(ok, z, 1.0) + K[1, 2]).astype(np.int64)
        ok &= (u >= 0) & (u < hw[1]) & (v >= 0) & (v < hw[0])
        lab[ok] = m[v[ok], u[ok]]
        return lab


def _lift_masked_pixels(
    depth: np.ndarray,
    mask: np.ndarray,
    K_ir: np.ndarray,
    E_c2w: np.ndarray,
) -> np.ndarray:
    vy, vx = np.nonzero(mask)
    if len(vy) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    z = depth[vy, vx].astype(np.float32)
    fx, fy = float(K_ir[0, 0]), float(K_ir[1, 1])
    cx, cy = float(K_ir[0, 2]), float(K_ir[1, 2])
    x = (vx.astype(np.float32) - cx) * z / fx
    y = (vy.astype(np.float32) - cy) * z / fy
    pts_ir = np.stack([x, y, z], axis=-1)
    R = np.asarray(E_c2w[:3, :3], dtype=np.float32)
    tr = np.asarray(E_c2w[:3, 3], dtype=np.float32)
    return (pts_ir @ R.T + tr).astype(np.float32)


def _find_label_dataset(labels_group: Any, kind: str, target_zyx: tuple[int, int, int]) -> Any:
    if kind not in labels_group:
        raise KeyError(f"Missing 'labels/{kind}' group in HDF5 file")
    subgroup = labels_group[kind]
    available: dict[tuple[int, int, int], str] = {}
    for lv in subgroup:
        shape = tuple(int(v) for v in subgroup[lv].attrs["shape"])
        available[shape] = lv
    if target_zyx not in available:
        raise ValueError(
            f"Label resolution mismatch for labels/{kind}: expected {target_zyx}, found {list(available)}"
        )
    return subgroup[available[target_zyx]]


def extract_frame_voxel_classes(
    h5_file: Any,
    t: int,
    grid_xyz: tuple[int, int, int] | list[int],
    bounds_min: Any,
    bounds_max: Any,
    use_sor_filter: bool = True,
) -> np.ndarray:
    """Extract per-voxel class IDs (nz*ny*nx,) uint8 with priority object > gripper > arm > scene."""
    nx, ny, nz = (int(v) for v in grid_xyz)
    n_cells = nz * ny * nx
    cls_grid = np.zeros(n_cells, dtype=np.uint8)

    if "labels" not in h5_file:
        raise KeyError("HDF5 file is missing consolidated 'labels' group")
    labels_grp = h5_file["labels"]
    expected_bounds = np.stack(
        [np.asarray(bounds_min, dtype=np.float64), np.asarray(bounds_max, dtype=np.float64)],
        axis=0,
    )
    if not np.allclose(np.asarray(labels_grp.attrs["bounds"], dtype=np.float64), expected_bounds):
        raise ValueError(
            f"labels bounds {labels_grp.attrs['bounds']} do not match expected {expected_bounds.tolist()}"
        )

    target_zyx = (nz, ny, nx)
    for kind, cls_id in (("robot", ARM), ("gripper", GRIPPER)):
        ds = _find_label_dataset(labels_grp, kind, target_zyx)
        raw = np.asarray(ds[t])
        if raw.ndim == 3 and raw.shape == target_zyx:
            mask = raw.reshape(-1).astype(bool)
        else:
            mask = np.unpackbits(raw)[:n_cells].astype(bool)
        cls_grid[mask] = cls_id

    cam_ids = [int(c) for c in h5_file.attrs["cam_ids"]]
    has_obj_mask = bool(h5_file.attrs.get("has_obj_mask", False))
    has_render_obj = bool(cam_ids) and f"render/camera_{cam_ids[0]}/obj_mask" in h5_file
    has_filter = "filter_kind" in h5_file.attrs

    lo = np.asarray(bounds_min, dtype=np.float32)
    hi = np.asarray(bounds_max, dtype=np.float32)

    obj_pts_all: list[np.ndarray] = []
    for c in cam_ids:
        depth = np.asarray(h5_file[f"img/camera_{c}/depth"][t], dtype=np.float32)
        mkey = (
            f"img/camera_{c}/filter_mask"
            if use_sor_filter and has_filter
            else f"img/camera_{c}/valid_mask"
        )
        valid = _unpack_mask(h5_file[mkey][t], *depth.shape)
        K_ir = np.asarray(h5_file[f"cam/camera_{c}/K_ir"][t], dtype=np.float32)
        E_c2w = np.asarray(h5_file[f"cam/camera_{c}/E_cam2world"][t], dtype=np.float32)

        if has_obj_mask:
            raw_obj = np.asarray(h5_file[f"img/camera_{c}/obj_mask"][t])
            obj_mask = _unpack_mask(raw_obj, *depth.shape) if raw_obj.ndim == 1 else (raw_obj > 0)
            pts_world = _lift_masked_pixels(depth, valid & obj_mask, K_ir, E_c2w)
        elif has_render_obj:
            pts_world = _lift_masked_pixels(depth, valid, K_ir, E_c2w)
            if len(pts_world):
                obj_lab = _render_obj_labels_fallback(h5_file, c, t, pts_world)
                pts_world = pts_world[obj_lab > 0]
        else:
            continue

        if len(pts_world):
            keep = np.all((pts_world >= lo) & (pts_world <= hi), axis=1)
            if np.any(keep):
                obj_pts_all.append(pts_world[keep])

    if obj_pts_all:
        pts_cat = np.concatenate(obj_pts_all, axis=0)
        obj_cells = _cell_index(pts_cat, lo, hi, (nx, ny, nz))
        cls_grid[np.unique(obj_cells)] = OBJECT

    return cls_grid


def build_val_cache(
    pf: Any,
    val_data_dir: str | Path,
    val_episodes: Iterable[int],
    val_stride: int,
    bounds_min: Any,
    bounds_max: Any,
    grid_xyz: tuple[int, int, int] | list[int],
    use_sor_filter: bool = True,
) -> list[dict[str, Any]]:
    """Build in-RAM validation cache with per-frame cell features and voxel class labels."""
    import h5video

    val_dir = Path(val_data_dir)
    stride = max(1, int(val_stride))
    cache: list[dict[str, Any]] = []
    for ep in val_episodes:
        ep_int = int(ep)
        ep_path = val_dir / f"episode_{ep_int}.hdf5"
        with h5video.File(ep_path, "r") as f:
            T = int(f.attrs["num_frames"])
            for t in range(0, T, stride):
                cls_grid = extract_frame_voxel_classes(
                    f,
                    t,
                    grid_xyz=grid_xyz,
                    bounds_min=bounds_min,
                    bounds_max=bounds_max,
                    use_sor_filter=use_sor_filter,
                )
                cell_idx, cell_feat, _ = pf.frame(ep_int, t)
                cell_idx_i64 = np.asarray(cell_idx, dtype=np.int64)
                cell_cls = cls_grid[cell_idx_i64].astype(np.uint8)
                cache.append(
                    {
                        "ep": ep_int,
                        "t": int(t),
                        "cell_idx": cell_idx_i64,
                        "cell_feat": cell_feat,
                        "cell_cls": cell_cls,
                    }
                )
    return cache


def summarize_voxel_counts(val_cache: Iterable[dict[str, Any]]) -> dict[str, int]:
    """Return exact total voxel counts across all, object, gripper, and rest (arm U scene)."""
    counts = {split: 0 for split in SPLITS}
    for item in val_cache:
        cls = np.asarray(item["cell_cls"], dtype=np.uint8)
        counts["all"] += int(cls.size)
        counts["object"] += int((cls == OBJECT).sum())
        counts["gripper"] += int((cls == GRIPPER).sum())
        counts["rest"] += int((cls < GRIPPER).sum())
    return counts


def _split_masks_np(cell_cls: np.ndarray) -> dict[str, np.ndarray]:
    cls = np.asarray(cell_cls, dtype=np.uint8)
    return {
        "all": np.ones(cls.shape[0], dtype=bool),
        "object": cls == OBJECT,
        "gripper": cls == GRIPPER,
        "rest": cls < GRIPPER,
    }


def _normalize_np(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, eps)


def _new_split_accumulators() -> dict[str, dict[str, float]]:
    return {
        split: {
            "count": 0.0,
            "loss": 0.0,
            "cos_centred": 0.0,
            "squared_error": 0.0,
            "cos": 0.0,
            "cos_mean_baseline": 0.0,
        }
        for split in SPLITS
    }


def _finalize_split_metrics(acc: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for split in SPLITS:
        n = acc[split]["count"]
        if n <= 0.0:
            out[split] = {
                "loss": float("nan"),
                "cos_centred": float("nan"),
                "squared_error": float("nan"),
                "cos": float("nan"),
                "cos_mean_baseline": float("nan"),
            }
        else:
            out[split] = {
                "loss": acc[split]["loss"] / n,
                "cos_centred": acc[split]["cos_centred"] / n,
                "squared_error": acc[split]["squared_error"] / n,
                "cos": acc[split]["cos"] / n,
                "cos_mean_baseline": acc[split]["cos_mean_baseline"] / n,
            }
    return out


def evaluate_pca(
    val_cache: Iterable[dict[str, Any]],
    mu: np.ndarray,
    eigvals: np.ndarray,
    components: np.ndarray,
    ks: Iterable[int],
    beta_feat: float = 1.0,
    device: str = "cpu",
) -> dict[str, Any]:
    """Evaluate PCA linear reconstructions for each k in ks on cached validation frames."""
    cache_list = list(val_cache)
    ks_list = [int(k) for k in ks]
    if not ks_list:
        raise ValueError("ks must be non-empty")

    V_np = np.asarray(components, dtype=np.float32)
    if V_np.ndim != 2:
        raise ValueError(f"components must be 2D (n_components, D), got shape {V_np.shape}")
    if V_np.shape[0] < max(ks_list):
        raise ValueError(f"components has {V_np.shape[0]} rows, need >= max(ks)={max(ks_list)}")
    gram = V_np.astype(np.float64) @ V_np.astype(np.float64).T
    if not np.allclose(gram, np.eye(V_np.shape[0], dtype=np.float64), atol=1e-3):
        raise ValueError("PCA components failed orthonormality check (V @ V.T != I within atol=1e-3)")

    mu_np = np.asarray(mu, dtype=np.float32)
    eig_np = np.asarray(eigvals, dtype=np.float64)
    eig_total = float(eig_np.sum())

    use_torch = False
    try:
        import torch
        import torch.nn.functional as F

        use_torch = True
    except ImportError:
        if device != "cpu":
            raise

    voxel_counts = summarize_voxel_counts(cache_list)
    acc_by_k = {k: _new_split_accumulators() for k in ks_list}
    sum_sq_by_k = {k: 0.0 for k in ks_list}
    sum_g_sq = 0.0
    mb_sum = {split: 0.0 for split in SPLITS}
    mb_cnt = {split: 0 for split in SPLITS}

    if use_torch:
        dev = torch.device(device)
        mu_t = torch.from_numpy(mu_np).to(dev)
        mu_unit_t = F.normalize(mu_t, dim=0, eps=1e-6)
        V_t = torch.from_numpy(V_np).to(dev)

        with torch.no_grad():
            for item in cache_list:
                cf_arr = np.asarray(item["cell_feat"], dtype=np.float32)
                if len(cf_arr) == 0:
                    continue
                cf = torch.from_numpy(cf_arr).to(dev)
                t = F.normalize(cf, dim=-1, eps=1e-6)
                g = t - mu_t
                g_unit = F.normalize(g, dim=-1, eps=1e-6)
                proj = g @ V_t.T

                sum_g_sq += float((g.double() ** 2).sum().item())
                mb_cos = (t @ mu_unit_t).double()

                cls = np.asarray(item["cell_cls"], dtype=np.uint8)
                masks_np = _split_masks_np(cls)
                masks_t = {s: torch.from_numpy(m).to(dev) for s, m in masks_np.items()}

                for s in SPLITS:
                    sel = masks_t[s]
                    cnt = int(masks_np[s].sum())
                    if cnt > 0:
                        mb_sum[s] += float(mb_cos[sel].sum().item())
                        mb_cnt[s] += cnt

                for k in ks_list:
                    g_hat = proj[:, :k] @ V_t[:k]
                    cos_c = (F.normalize(g_hat, dim=-1, eps=1e-6) * g_unit).sum(-1)
                    sq = ((g_hat - g) ** 2).sum(-1)
                    loss = (1.0 - cos_c) + float(beta_feat) * sq
                    cos_raw = (F.normalize(g_hat + mu_t, dim=-1, eps=1e-6) * t).sum(-1)

                    sum_sq_by_k[k] += float(sq.double().sum().item())
                    for s in SPLITS:
                        sel = masks_t[s]
                        cnt = int(masks_np[s].sum())
                        if cnt == 0:
                            continue
                        a = acc_by_k[k][s]
                        a["count"] += float(cnt)
                        a["loss"] += float(loss[sel].double().sum().item())
                        a["cos_centred"] += float(cos_c[sel].double().sum().item())
                        a["squared_error"] += float(sq[sel].double().sum().item())
                        a["cos"] += float(cos_raw[sel].double().sum().item())
                        a["cos_mean_baseline"] += float(mb_cos[sel].sum().item())
    else:
        mu_unit_np = _normalize_np(mu_np[None])[0]
        for item in cache_list:
            cf = np.asarray(item["cell_feat"], dtype=np.float32)
            if len(cf) == 0:
                continue
            t = _normalize_np(cf)
            g = t - mu_np
            g_unit = _normalize_np(g)
            proj = g @ V_np.T

            sum_g_sq += float(np.sum(g.astype(np.float64) ** 2))
            mb_cos = (t @ mu_unit_np).astype(np.float64)

            masks_np = _split_masks_np(np.asarray(item["cell_cls"], dtype=np.uint8))
            for s in SPLITS:
                sel = masks_np[s]
                cnt = int(sel.sum())
                if cnt > 0:
                    mb_sum[s] += float(mb_cos[sel].sum())
                    mb_cnt[s] += cnt

            for k in ks_list:
                g_hat = proj[:, :k] @ V_np[:k]
                cos_c = (_normalize_np(g_hat) * g_unit).sum(-1)
                sq = ((g_hat - g) ** 2).sum(-1)
                loss = (1.0 - cos_c) + float(beta_feat) * sq
                cos_raw = (_normalize_np(g_hat + mu_np) * t).sum(-1)

                sum_sq_by_k[k] += float(sq.astype(np.float64).sum())
                for s in SPLITS:
                    sel = masks_np[s]
                    cnt = int(sel.sum())
                    if cnt == 0:
                        continue
                    a = acc_by_k[k][s]
                    a["count"] += float(cnt)
                    a["loss"] += float(loss[sel].astype(np.float64).sum())
                    a["cos_centred"] += float(cos_c[sel].astype(np.float64).sum())
                    a["squared_error"] += float(sq[sel].astype(np.float64).sum())
                    a["cos"] += float(cos_raw[sel].astype(np.float64).sum())
                    a["cos_mean_baseline"] += float(mb_cos[sel].sum())

    mean_baseline = {
        s: (mb_sum[s] / mb_cnt[s] if mb_cnt[s] > 0 else float("nan"))
        for s in SPLITS
    }

    pca_out: dict[str, dict[str, Any]] = {}
    for k in ks_list:
        explained_var = float(eig_np[:k].sum() / eig_total) if eig_total > 0.0 else 0.0
        val_explained_var = 1.0 - (sum_sq_by_k[k] / sum_g_sq) if sum_g_sq > 0.0 else float("nan")
        pca_out[str(k)] = {
            "k": int(k),
            "log2_k": float(math.log2(k)),
            "explained_variance": explained_var,
            "val_explained_variance": float(val_explained_var),
            "metrics": _finalize_split_metrics(acc_by_k[k]),
        }

    return {
        "mean_baseline": mean_baseline,
        "pca": pca_out,
        "voxel_counts": voxel_counts,
    }


def evaluate_ae_on_cache(
    model: Any,
    val_cache: Iterable[dict[str, Any]],
    stats_mu: np.ndarray,
    beta_feat: float = 1.0,
    latent_norm: str = "unit",
    batch_size: int = 8,
    device: str = "cpu",
) -> dict[str, Any]:
    """Evaluate a Stage-1 AE model in eval() mode (no noise) on cached validation frames."""
    import torch
    import torch.nn.functional as F
    from models.feature_branch import centred_target

    cache_list = list(val_cache)
    voxel_counts = summarize_voxel_counts(cache_list)
    acc = _new_split_accumulators()

    dev = torch.device(device)
    eval_mu = torch.as_tensor(np.asarray(stats_mu, dtype=np.float32), dtype=torch.float32, device=dev)
    eval_mu_unit = F.normalize(eval_mu, dim=0, eps=1e-6)
    bs = max(1, int(batch_size))

    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(cache_list), bs):
                batch = cache_list[start : start + bs]
                non_empty = [it for it in batch if len(it["cell_idx"]) > 0]
                if not non_empty:
                    continue
                cb = torch.cat(
                    [torch.full((len(it["cell_idx"]),), j, dtype=torch.long) for j, it in enumerate(batch)]
                ).to(dev)
                ci = torch.cat([torch.as_tensor(it["cell_idx"], dtype=torch.long) for it in batch]).to(dev)
                cf = torch.cat([torch.as_tensor(it["cell_feat"], dtype=torch.float32) for it in batch]).to(dev)
                cls_np = np.concatenate([np.asarray(it["cell_cls"], dtype=np.uint8) for it in batch])

                B = len(batch)
                fz = model.encode_features((cb, ci, cf), B)
                if latent_norm == "unit":
                    fz = fz / (torch.norm(fz, dim=1, keepdim=True) + 1e-8)
                g_hat = model.feature_decoder(fz, cb, ci).float()

                model_mu = model.feat_mu.float().to(dev)
                g = centred_target(cf, model_mu)
                t = F.normalize(cf.float(), dim=-1, eps=1e-6)
                t_hat = F.normalize(g_hat + model_mu, dim=-1, eps=1e-6)

                cos_loss = F.cosine_similarity(g_hat, g, dim=-1, eps=1e-6)
                sq = ((g_hat - g) ** 2).sum(-1)
                loss = (1.0 - cos_loss) + float(beta_feat) * sq
                cos_raw = (t_hat * t).sum(-1)
                mb_cos = (t @ eval_mu_unit).double()

                g_centred_eval = t - eval_mu
                if torch.equal(model_mu, eval_mu):
                    g_hat_eval = g_hat
                else:
                    g_hat_eval = g_hat + model_mu - eval_mu
                cos_c = (
                    F.normalize(g_hat_eval, dim=-1, eps=1e-6)
                    * F.normalize(g_centred_eval, dim=-1, eps=1e-6)
                ).sum(-1)

                masks_np = _split_masks_np(cls_np)
                for s in SPLITS:
                    mask_np = masks_np[s]
                    cnt = int(mask_np.sum())
                    if cnt == 0:
                        continue
                    sel = torch.from_numpy(mask_np).to(dev)
                    a = acc[s]
                    a["count"] += float(cnt)
                    a["loss"] += float(loss[sel].double().sum().item())
                    a["cos_centred"] += float(cos_c[sel].double().sum().item())
                    a["squared_error"] += float(sq[sel].double().sum().item())
                    a["cos"] += float(cos_raw[sel].double().sum().item())
                    a["cos_mean_baseline"] += float(mb_cos[sel].sum().item())
    finally:
        if was_training:
            model.train()

    return {
        "metrics": _finalize_split_metrics(acc),
        "voxel_counts": voxel_counts,
    }


def _interp_log2_k(ks_sorted: list[int], values: list[float], target: float, higher_is_better: bool) -> float:
    if not ks_sorted or math.isnan(target) or any(math.isnan(v) for v in values):
        return float("nan")
    if len(ks_sorted) == 1:
        return float(ks_sorted[0])

    log_ks = [math.log2(k) for k in ks_sorted]
    for i in range(len(ks_sorted) - 1):
        y0, y1 = values[i], values[i + 1]
        if (y0 <= target <= y1) or (y0 >= target >= y1):
            if y1 == y0:
                return float(ks_sorted[i])
            frac = (target - y0) / (y1 - y0)
            return float(2.0 ** (log_ks[i] + frac * (log_ks[i + 1] - log_ks[i])))

    if higher_is_better:
        return float(ks_sorted[-1] if target >= max(values) else ks_sorted[0])
    return float(ks_sorted[-1] if target <= min(values) else ks_sorted[0])


def compute_effective_linear_dim(
    pca_results: dict[str, Any],
    ae_results: dict[str, Any],
    ks: Iterable[int],
) -> dict[str, dict[str, float]]:
    """Estimate the AE's effective linear PCA dimension via log2-linear interpolation."""
    pca_map = pca_results["pca"] if "pca" in pca_results else pca_results
    ae_metrics = ae_results["metrics"] if "metrics" in ae_results else ae_results
    ks_sorted = sorted(int(k) for k in ks)

    eff: dict[str, dict[str, float]] = {}
    for split in SPLITS:
        cos_curve = [float(pca_map[str(k)]["metrics"][split]["cos_centred"]) for k in ks_sorted]
        loss_curve = [float(pca_map[str(k)]["metrics"][split]["loss"]) for k in ks_sorted]
        ae_cos = float(ae_metrics[split]["cos_centred"])
        ae_loss = float(ae_metrics[split]["loss"])
        eff[split] = {
            "cos_centred": _interp_log2_k(ks_sorted, cos_curve, ae_cos, higher_is_better=True),
            "loss": _interp_log2_k(ks_sorted, loss_curve, ae_loss, higher_is_better=False),
        }
    return eff


def build_pca_val_report(
    pca_results: dict[str, Any],
    ae_results: dict[str, Any],
    ae_k: int,
    ks: Iterable[int] | None = None,
    *,
    checkpoint: str | Path | None = None,
    stats_path: str | Path | None = None,
    cfg: dict[str, Any] | None = None,
    val_episodes: Iterable[int] | None = None,
    val_stride: int | None = None,
    num_val_frames: int | None = None,
) -> dict[str, Any]:
    """Assemble the complete pca_val.json report payload."""
    ks_list = sorted(int(k) for k in (ks if ks is not None else pca_results["pca"].keys()))
    effective_dim = compute_effective_linear_dim(pca_results, ae_results, ks_list)
    report: dict[str, Any] = {
        "ae_k": int(ae_k),
        "ks": ks_list,
        "voxel_counts": pca_results.get("voxel_counts") or ae_results.get("voxel_counts"),
        "mean_baseline": pca_results["mean_baseline"],
        "pca": pca_results["pca"],
        "ae": {
            "k": int(ae_k),
            "metrics": ae_results["metrics"],
        },
        "effective_linear_dim": effective_dim,
    }
    if checkpoint is not None:
        report["checkpoint"] = str(checkpoint)
    if stats_path is not None:
        report["stats_path"] = str(stats_path)
    if val_episodes is not None:
        report["val_episodes"] = [int(e) for e in val_episodes]
    if val_stride is not None:
        report["val_stride"] = int(val_stride)
    if num_val_frames is not None:
        report["num_val_frames"] = int(num_val_frames)
    if cfg is not None:
        for key in ("task", "fusion", "feature_model", "feature_zoom", "beta_feat", "target_centring", "latent_norm"):
            if key in cfg:
                report[key] = cfg[key]
    return report


def save_pca_val_report(report: dict[str, Any], path: str | Path) -> Path:
    """Atomically write pca_val.json to ``path``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, out_path)
    return out_path


def run_matched_pca_eval(
    model: Any,
    val_cache: Iterable[dict[str, Any]],
    stats_data: Any,
    cfg: dict[str, Any],
    device: str = "cpu",
    *,
    checkpoint: str | Path | None = None,
    stats_path: str | Path | None = None,
    val_episodes: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Run matched PCA k=1..128 and AE evaluation on ``val_cache`` and return the pca_val report dict."""
    cache_list = list(val_cache)
    mu = np.asarray(stats_data["mu"], dtype=np.float32)
    eigvals = np.asarray(stats_data["eigvals"], dtype=np.float32)
    components = np.asarray(stats_data["components"], dtype=np.float32)
    ks = [int(k) for k in cfg.get("pca_ks", [1, 2, 4, 8, 16, 32, 64, 128])]
    beta_feat = float(cfg.get("beta_feat", 1.0))
    latent_norm = str(cfg.get("latent_norm", "unit"))
    val_batch_size = int(cfg.get("val_batch_size", 8))
    ae_k = int(cfg.get("feat_k", 8))
    val_stride = int(cfg.get("val_stride", 5))

    pca_results = evaluate_pca(cache_list, mu, eigvals, components, ks, beta_feat=beta_feat, device=device)
    ae_results = evaluate_ae_on_cache(
        model,
        cache_list,
        stats_mu=mu,
        beta_feat=beta_feat,
        latent_norm=latent_norm,
        batch_size=val_batch_size,
        device=device,
    )
    return build_pca_val_report(
        pca_results,
        ae_results,
        ae_k=ae_k,
        ks=ks,
        checkpoint=checkpoint,
        stats_path=stats_path,
        cfg=cfg,
        val_episodes=val_episodes,
        val_stride=val_stride,
        num_val_frames=len(cache_list),
    )


def _resolve_root(cli_value: str | None, *env_keys: str, label: str) -> Path:
    if cli_value:
        return Path(cli_value)
    for key in env_keys:
        val = os.environ.get(key)
        if val:
            return Path(val)
    raise SystemExit(f"Missing {label}: pass CLI flag or set one of {env_keys}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=None, help="YAML run config (falls back to <run-dir>/config.yaml)")
    p.add_argument("--set", action="append", nargs="+", default=None, metavar="KEY=VAL", help="Config override in key=value form")
    p.add_argument("--run-dir", default=None, help="Run directory containing checkpoints/ and config.yaml")
    p.add_argument("--checkpoint", default=None, help="Checkpoint path (default: <run-dir>/checkpoints/best.pth)")
    p.add_argument("--data-root", default=None, help="Dataset root (falls back to $DATA / $DATA_ROOT)")
    p.add_argument("--features-root", default=None, help="Features root (falls back to $FEAT / $FEATURES_ROOT)")
    p.add_argument("--exp-root", default=None, help="Experiment root (falls back to $EXP_ROOT / $SCRATCH)")
    p.add_argument("--stats-path", default=None, help="stats.npz path (default: <exp-root>/<rel_stats_dir>/stats.npz)")
    p.add_argument("--device", default=None, help="Torch device (default: cuda if available else cpu)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    import torch
    import config_utils
    import feature_stats as ff_stats
    from datasets.point_features import PointFeatures
    from models.build import load_vae
    from tasks import TASKS

    cfg_path: str | Path | None = args.config
    if cfg_path is None and args.run_dir is not None:
        candidate = Path(args.run_dir) / "config.yaml"
        if candidate.exists():
            cfg_path = candidate
    if cfg_path is None:
        raise SystemExit("Pass --config or --run-dir containing config.yaml")

    overrides = [x for g in (args.set or []) for x in (g if isinstance(g, list) else [g])]
    cfg = config_utils.load_config(cfg_path, overrides)
    data_root = _resolve_root(args.data_root, "DATA_ROOT", "DATA", label="--data-root")
    features_root = _resolve_root(args.features_root, "FEATURES_ROOT", "FEAT", label="--features-root")

    exp_root = None
    if args.run_dir is None or args.stats_path is None:
        exp_root = _resolve_root(args.exp_root, "EXP_ROOT", "SCRATCH", label="--exp-root")

    run_dir = Path(args.run_dir) if args.run_dir else (exp_root / config_utils.relative_experiment_dir(cfg))
    ckpt_path = Path(args.checkpoint) if args.checkpoint else (run_dir / "checkpoints" / "best.pth")
    stats_path = (
        Path(args.stats_path)
        if args.stats_path
        else (exp_root / config_utils.relative_stats_dir(cfg) / "stats.npz")
    )
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    task = str(cfg["task"])
    task_meta = TASKS[task]
    dataset = str(cfg.get("dataset") or task_meta["datasets"][0])
    lo = [task_meta["x_range"][0], task_meta["y_range"][0], task_meta["z_range"][0]]
    hi = [task_meta["x_range"][1], task_meta["y_range"][1], task_meta["z_range"][1]]
    grid = tuple(int(v) for v in cfg.get("grid", task_meta["grid"]))

    stats = np.load(stats_path)
    mu = np.asarray(stats["mu"], dtype=np.float32)
    eigvals = np.asarray(stats["eigvals"], dtype=np.float32)
    components = np.asarray(stats["components"], dtype=np.float32)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = load_vae(ck, device)

    pf = PointFeatures(features_root, str(cfg["feature_model"]), int(cfg["feature_zoom"]), lo, hi, grid)
    splits = ff_stats.split_episodes(data_root / dataset)
    val_stride = int(cfg.get("val_stride", 5))
    use_sor = bool(cfg.get("val_use_sor_filter", True))
    val_cache = build_val_cache(
        pf,
        data_root / dataset / "val",
        splits["val"],
        val_stride=val_stride,
        bounds_min=lo,
        bounds_max=hi,
        grid_xyz=grid,
        use_sor_filter=use_sor,
    )

    pca_ks = [int(k) for k in cfg.get("pca_ks", [1, 2, 4, 8, 16, 32, 64, 128])]
    beta_feat = float(cfg.get("beta_feat", 1.0))
    latent_norm = str(cfg.get("latent_norm", "unit"))
    val_batch_size = int(cfg.get("val_batch_size", 8))

    pca_results = evaluate_pca(val_cache, mu, eigvals, components, pca_ks, beta_feat=beta_feat, device=device)
    ae_results = evaluate_ae_on_cache(
        model,
        val_cache,
        stats_mu=mu,
        beta_feat=beta_feat,
        latent_norm=latent_norm,
        batch_size=val_batch_size,
        device=device,
    )

    report = build_pca_val_report(
        pca_results,
        ae_results,
        ae_k=int(cfg["feat_k"]),
        ks=pca_ks,
        checkpoint=ckpt_path,
        stats_path=stats_path,
        cfg=cfg,
        val_episodes=splits["val"],
        val_stride=val_stride,
        num_val_frames=len(val_cache),
    )
    out_path = save_pca_val_report(report, run_dir / "pca_val.json")
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
