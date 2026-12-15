"""Stage-2 Feature Dynamics training and evaluation script (config-driven, no-fusion baseline & ablations)."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from models.dynamics_coarse3d import CoarseDynamics3D  # noqa: E402

try:
    from . import config_utils, plot_dyn, eval_dyn_videos, wandb_utils
except ImportError:
    try:
        import config_utils
    except ImportError:
        config_utils = None
    try:
        import plot_dyn
    except ImportError:
        plot_dyn = None
    try:
        import eval_dyn_videos
    except ImportError:
        eval_dyn_videos = None
    try:
        import wandb_utils
    except ImportError:
        wandb_utils = None

LATENT_REGIONS = ("all", "moving", "static", "object", "newly_occupied", "vacated", "empty_static")
COS_REGIONS = ("all", "moving", "static", "object")
DECODED_REGIONS = ("all", "moving", "static", "object", "newly_occupied")
NORM_REGIONS = ("occupied", "moving", "empty")


def _get_cfg(cfg: dict[str, Any], *paths: tuple[str, ...], default: Any = None) -> Any:
    """Return the first non-None value found across candidate key paths."""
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


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if math.isnan(f) else f


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0.0 else float("nan")


def _strip_orig_mod(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}


def save_checkpoint_atomic(ck: dict[str, Any], path: str | Path) -> None:
    """Atomically write a PyTorch checkpoint via a .tmp sibling file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    torch.save(ck, tmp)
    os.replace(tmp, target)


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """Atomically write a JSON file with fsync."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)
    return target


def verify_frozen_tensors(model: torch.nn.Module, frozen_snapshot: dict[str, torch.Tensor] | None) -> None:
    """Raise RuntimeError if any parameter or buffer in ``model`` drifted from ``frozen_snapshot``."""
    if not frozen_snapshot:
        return
    state = model.state_dict()
    for name, ref in frozen_snapshot.items():
        if name not in state:
            raise RuntimeError(f"frozen tensor {name} missing from model state_dict")
        cur = state[name]
        ref_cmp = ref if cur.device == ref.device else ref.to(cur.device)
        if not torch.equal(cur, ref_cmp):
            raise RuntimeError(f"frozen tensor {name} changed")


def build_dynamics_model(
    latent_channels: int,
    action_dim: int,
    n_history: int,
    cfg: dict[str, Any] | None = None,
) -> CoarseDynamics3D:
    """Construct CoarseDynamics3D from Stage-2 config parameters."""
    cfg = cfg or {}
    return CoarseDynamics3D(
        latent_channels=int(latent_channels),
        action_dim=int(action_dim),
        n_history=int(n_history),
        n_future=int(_get_cfg(cfg, ("n_future",), default=1)),
        width=int(_get_cfg(cfg, ("dyn_width",), ("width",), default=56)),
        action_emb_dim=int(_get_cfg(cfg, ("action_emb_dim",), default=128)),
        n_time_blocks=int(_get_cfg(cfg, ("n_time_blocks",), default=2)),
        n_levels=int(_get_cfg(cfg, ("n_levels",), default=3)),
        film=bool(_get_cfg(cfg, ("film",), default=True)),
    )


def expand_state(
    old: dict[str, torch.Tensor],
    new: dict[str, torch.Tensor],
    c_old: int,
    c_new: int,
    T: int,
) -> tuple[dict[str, torch.Tensor], list[str], list[str]]:
    """Map an 8-channel dynamics state dict onto an 8 + k model, keeping new feature slices fresh."""
    k = c_new - c_old
    fin_old, fin_new = c_old + 9, c_new + 9
    idx_old = torch.arange(fin_old)
    idx_new = torch.where(idx_old < c_old, idx_old, idx_old + k)
    out = {name: v.clone() for name, v in new.items()}
    loaded: list[str] = []
    skipped: list[str] = []
    for name, v in old.items():
        if name not in out:
            skipped.append(name)
            continue
        tgt = out[name]
        if tgt.shape == v.shape:
            out[name] = v.clone()
        elif name == "enc0.0.weight":
            for t in range(T):
                tgt[:, t * fin_new + idx_new] = v[:, t * fin_old + idx_old].to(dtype=tgt.dtype, device=tgt.device)
        elif name == "lat.weight":
            tgt[:, idx_new] = v.to(dtype=tgt.dtype, device=tgt.device)
        elif name in ("out.weight", "out.bias"):
            tgt[:c_old] = v.to(dtype=tgt.dtype, device=tgt.device)
        else:
            skipped.append(name)
            continue
        loaded.append(name)
    return out, loaded, skipped


def capture_backbone_reference(
    state_dict: dict[str, torch.Tensor],
    c_old: int,
    c_new: int,
    T: int,
) -> dict[str, torch.Tensor]:
    """Snapshot copied backbone slices on CPU, excluding unused ``out[:c_old]`` and new feature slices."""
    k = c_new - c_old
    fin_old, fin_new = c_old + 9, c_new + 9
    idx_old = torch.arange(fin_old)
    idx_new = torch.where(idx_old < c_old, idx_old, idx_old + k)
    ref: dict[str, torch.Tensor] = {}
    for name, val in state_dict.items():
        if name in ("out.weight", "out.bias"):
            continue
        t_cpu = val.detach().float().cpu()
        if name == "enc0.0.weight":
            slices = torch.stack([t_cpu[:, t * fin_new + idx_new] for t in range(T)], dim=0)
            ref[name] = slices.contiguous()
        elif name == "lat.weight":
            ref[name] = t_cpu[:, idx_new].contiguous()
        else:
            ref[name] = t_cpu.clone()
    return ref


def compute_backbone_drift(
    model: torch.nn.Module,
    ref_slices: dict[str, torch.Tensor],
    c_old: int,
    c_new: int,
    T: int,
) -> float:
    """Relative L2 parameter drift of copied backbone slices from initialization."""
    k = c_new - c_old
    fin_old, fin_new = c_old + 9, c_new + 9
    idx_old = torch.arange(fin_old)
    idx_new = torch.where(idx_old < c_old, idx_old, idx_old + k)
    state = model.state_dict()
    sq_diff = 0.0
    sq_ref = 0.0
    for name, ref in ref_slices.items():
        if name not in state:
            continue
        cur_cpu = state[name].detach().float().cpu()
        if name == "enc0.0.weight":
            cur = torch.stack([cur_cpu[:, t * fin_new + idx_new] for t in range(T)], dim=0)
        elif name == "lat.weight":
            cur = cur_cpu[:, idx_new]
        else:
            cur = cur_cpu
        diff = (cur - ref).double()
        sq_diff += float((diff * diff).sum().item())
        ref_d = ref.double()
        sq_ref += float((ref_d * ref_d).sum().item())
    return math.sqrt(sq_diff) / max(math.sqrt(sq_ref), 1e-12)


def load_frozen_geo_model(
    path: str | Path,
    device: str | torch.device,
) -> tuple[CoarseDynamics3D, np.ndarray, np.ndarray, dict[str, torch.Tensor], dict[str, Any]]:
    """Load frozen 8-channel geometry/colour dynamics model and its action normalization."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = _strip_orig_mod(ck["model_state_dict"])
    a = ck.get("args", {})
    c_old = int(sd["out.weight"].shape[0])
    action_dim = int(sd["action_ch.0.weight"].shape[1]) if "action_ch.0.weight" in sd else int(a.get("action_dim", 14))
    model = CoarseDynamics3D(
        latent_channels=c_old,
        action_dim=action_dim,
        n_history=int(a["n_history"]),
        n_future=1,
        width=int(a.get("dim", a.get("width", 56))),
        action_emb_dim=int(a.get("action_emb_dim", 128)),
        n_time_blocks=int(a.get("n_time_blocks", 2)),
        n_levels=int(a.get("n_levels", 3)),
        film=bool(a.get("film", True)),
    )
    model.load_state_dict(sd)
    model = model.to(device).eval()
    model.requires_grad_(False)
    amean = np.asarray(ck["action_mean"], np.float32)
    astd = np.maximum(np.asarray(ck["action_std"], np.float32), 1e-9)
    return model, amean, astd, sd, a


def select_val_indices(ds: Any, n_windows: int = 160) -> list[int]:
    """Pick up to ``n_windows`` indices spread evenly across every episode and start frame."""
    by_ep: dict[int, list[int]] = {}
    for idx, (ei, _) in enumerate(ds.index):
        by_ep.setdefault(int(ei), []).append(idx)
    eps = sorted(by_ep)
    if not eps:
        return []
    if sum(len(by_ep[e]) for e in eps) <= n_windows:
        return [idx for e in eps for idx in by_ep[e]]
    counts = {e: 0 for e in eps}
    rem = int(n_windows)
    while rem > 0:
        avail = [e for e in eps if counts[e] < len(by_ep[e])]
        if not avail:
            break
        q = max(1, rem // len(avail))
        for e in avail:
            if rem == 0:
                break
            add = min(q, len(by_ep[e]) - counts[e], rem)
            counts[e] += add
            rem -= add
    out: list[int] = []
    for e in eps:
        idxs, k = by_ep[e], counts[e]
        if k == 0:
            continue
        pos = np.linspace(0, len(idxs) - 1, k).round().astype(int)
        out.extend(idxs[int(p)] for p in pos)
    return out


def select_train_eval_indices(ds: Any, n_windows: int = 64) -> list[int]:
    """Sample up to ``n_windows`` evenly spaced episodes (1 window/ep) across trajectory phases."""
    by_ep: dict[int, list[int]] = {}
    for idx, (ei, _) in enumerate(ds.index):
        by_ep.setdefault(int(ei), []).append(idx)
    eps = [e for e in sorted(by_ep) if by_ep[e]]
    if not eps:
        return []
    k = min(int(n_windows), len(eps))
    ep_pos = np.linspace(0, len(eps) - 1, k).round().astype(int)
    out: list[int] = []
    for rank, pos_ep in enumerate(ep_pos):
        idxs = by_ep[eps[int(pos_ep)]]
        if len(idxs) == 1:
            out.append(idxs[0])
        else:
            frac = (rank % 9) / 8.0
            win_pos = int(round(frac * (len(idxs) - 1)))
            out.append(idxs[win_pos])
    return out


def build_occ_cache(
    pf: Any,
    datasets_and_indices: Iterable[tuple[Any, list[int]]],
    n_hist: int,
    horizon: int,
) -> dict[tuple[int, int], np.ndarray]:
    """Preload GT ``feat_occ`` cell indices for every (ep_id, frame_t) in eval windows."""
    needed: set[tuple[int, int]] = set()
    for ds, indices in datasets_and_indices:
        for idx in indices:
            ei, s = ds.index[idx]
            ep_id = int(ds.ep_ids[ei])
            s0 = int(s) + int(n_hist) - 1
            for dt in range(0, int(horizon) + 1):
                needed.add((ep_id, s0 + dt))
    cache: dict[tuple[int, int], np.ndarray] = {}
    for ep_id, t_ep in sorted(needed):
        cell_idx, _, _ = pf.frame(ep_id, t_ep)
        cache[(ep_id, t_ep)] = np.asarray(cell_idx, dtype=np.int32)
    return cache


def resolve_ar_schedule(cfg: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Return ``(values, start_epochs)`` for the configured AR curriculum preset."""
    sched_name = str(_get_cfg(cfg, ("ar_schedule_name",), default="ar10"))
    presets = _get_cfg(cfg, ("ar_presets",), default={}) or {}
    fallback = {
        "ar10": {"values": [1, 2, 4, 6, 8, 10], "start_epochs": [0, 10, 20, 30, 40, 50]},
        "ar5": {"values": [1, 2, 3, 4, 5], "start_epochs": [0, 10, 20, 30, 40]},
        "ar10_slow": {"values": [1, 2, 4, 6, 8, 10], "start_epochs": [0, 20, 40, 60, 80, 100]},
        "no_curr": {"values": [10], "start_epochs": [0]},
    }
    entry = presets.get(sched_name) or fallback.get(sched_name)
    if not entry:
        raise ValueError(f"Unknown ar_schedule_name={sched_name!r}")
    values = [int(v) for v in entry["values"]]
    starts = [int(s) for s in entry["start_epochs"]]
    if len(values) != len(starts) or not values:
        raise ValueError(f"Invalid AR schedule for {sched_name!r}: values={values}, start_epochs={starts}")
    return values, starts


def max_ar_for_epoch(epoch: int, values: list[int], start_epochs: list[int]) -> int:
    """Return active ``max_ar`` at ``epoch`` given sorted ``start_epochs``."""
    active = values[0]
    for val, start_ep in zip(values, start_epochs):
        if int(epoch) >= int(start_ep):
            active = int(val)
    return active


def make_cosine_lr_lambda(warmup_steps: int, total_steps: int, lr: float, min_lr: float):
    """Linear warmup + cosine decay multiplier for LambdaLR."""
    warmup_steps = int(warmup_steps)
    total_steps = int(total_steps)
    lr = float(lr)
    min_lr = float(min_lr)

    def lr_at(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        q = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        q = min(max(q, 0.0), 1.0)
        return (min_lr + (lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * q))) / lr

    return lr_at


def geo_step(
    geo_exec: Any,
    z_geo_hist: torch.Tensor,
    act_hist: torch.Tensor,
    act_next: torch.Tensor,
    hist_noise: float,
    future_cond: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Single-step prediction of frozen geometry/colour dynamics (noise sampled eagerly outside compile)."""
    B, n = z_geo_hist.shape[:2]
    device = z_geo_hist.device
    z_noise = torch.randn(
        (B, 1, *z_geo_hist.shape[2:]),
        generator=generator,
        device=device,
        dtype=z_geo_hist.dtype,
    )
    z_in = torch.cat([z_geo_hist, z_noise], dim=1)
    actions = torch.cat([act_hist, act_next], dim=1).permute(1, 0, 2)
    noise_std = torch.cat(
        [
            torch.full((B, n), float(hist_noise), device=device, dtype=z_geo_hist.dtype),
            torch.full((B, 1), float(future_cond), device=device, dtype=z_geo_hist.dtype),
        ],
        dim=1,
    )
    return geo_exec(z_in, actions, noise_std=noise_std, future_only=True)


def feat_step(
    feat_exec: Any,
    z_hist_input: torch.Tensor,
    act_hist: torch.Tensor,
    act_next: torch.Tensor,
    ns_hist: torch.Tensor,
    future_gc: torch.Tensor,
    future_cond: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Single-step prediction of feature dynamics with ``future_gc`` in slot 9."""
    B, _, C, nz, ny, nx = z_hist_input.shape
    base = future_gc.shape[2]
    k = C - base
    device = z_hist_input.device
    z_feat_noise = torch.randn(
        (B, 1, k, nz, ny, nx),
        generator=generator,
        device=device,
        dtype=z_hist_input.dtype,
    )
    z_next = torch.cat([future_gc.to(dtype=z_hist_input.dtype), z_feat_noise], dim=2)
    z_in = torch.cat([z_hist_input, z_next], dim=1)
    actions = torch.cat([act_hist, act_next], dim=1).permute(1, 0, 2)
    noise_std = torch.cat(
        [
            ns_hist.to(device=device, dtype=z_hist_input.dtype),
            torch.full((B, 1), float(future_cond), device=device, dtype=z_hist_input.dtype),
        ],
        dim=1,
    )
    return feat_exec(z_in, actions, noise_std=noise_std, future_only=True)


def _occ_mask_from_indices(indices: np.ndarray, nvox: int, device: torch.device) -> torch.Tensor:
    mask = torch.zeros(nvox, dtype=torch.bool, device=device)
    if len(indices) > 0:
        idx_t = torch.from_numpy(np.asarray(indices, dtype=np.int64)).to(device=device)
        mask[idx_t] = True
    return mask


def compute_region_masks(
    feat_occ_s0: torch.Tensor,
    feat_occ_t: torch.Tensor,
    obj_s0: torch.Tensor,
    obj_t: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute the 7 disjoint/semantic voxel masks on a flattened ``(nvox,)`` boolean grid."""
    newly_occupied = feat_occ_t & (~feat_occ_s0)
    moving = feat_occ_t & (newly_occupied | obj_s0 | obj_t)
    static = feat_occ_t & (~moving)
    obj = feat_occ_t & obj_t
    vacated = feat_occ_s0 & (~feat_occ_t)
    empty_static = (~feat_occ_s0) & (~feat_occ_t)
    return {
        "all": feat_occ_t,
        "moving": moving,
        "static": static,
        "object": obj,
        "newly_occupied": newly_occupied,
        "vacated": vacated,
        "empty_static": empty_static,
    }


def _decode_feature_metrics(
    ae: Any,
    z_feat: torch.Tensor,
    cell_idx_list: list[np.ndarray],
    cell_feat_list: list[np.ndarray],
    region_masks_list: list[dict[str, torch.Tensor]],
    stats_mu: torch.Tensor,
    beta_feat: float,
    chunk_size: int = 32,
) -> list[dict[str, dict[str, float]]]:
    """Decode ``z_feat`` ``(B, k, nz, ny, nx)`` at GT ``feat_occ`` cells and return per-sample region sums."""
    B = z_feat.shape[0]
    device = z_feat.device
    ae_mu = ae.feat_mu.to(device=device, dtype=torch.float32)
    mu_eval = stats_mu.to(device=device, dtype=torch.float32)
    same_mu = torch.equal(ae_mu, mu_eval)
    per_sample: list[dict[str, dict[str, float]]] = [
        {r: {"count": 0.0, "cos_centred": 0.0, "cos": 0.0, "dec_l2": 0.0, "dec_loss": 0.0} for r in DECODED_REGIONS}
        for _ in range(B)
    ]

    for c0 in range(0, B, max(1, int(chunk_size))):
        c1 = min(B, c0 + max(1, int(chunk_size)))
        sub_idx = cell_idx_list[c0:c1]
        sub_feat = cell_feat_list[c0:c1]
        cb_parts = [torch.full((len(ci),), j, dtype=torch.long, device=device) for j, ci in enumerate(sub_idx) if len(ci) > 0]
        if not cb_parts:
            continue
        cb = torch.cat(cb_parts)
        ci = torch.cat([torch.from_numpy(np.asarray(x, dtype=np.int64)).to(device) for x in sub_idx if len(x) > 0])
        cf = torch.cat([torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device) for x in sub_feat if len(x) > 0])

        g_hat = ae.feature_decoder(z_feat[c0:c1].float(), cb, ci).float()
        t = F.normalize(cf, dim=-1, eps=1e-6)
        g_eval = t - mu_eval
        g_hat_eval = g_hat if same_mu else (g_hat + ae_mu - mu_eval)

        cos_c = F.cosine_similarity(g_hat_eval, g_eval, dim=-1, eps=1e-6)
        t_hat = F.normalize(g_hat + ae_mu, dim=-1, eps=1e-6)
        cos_raw = (t_hat * t).sum(dim=-1)
        dec_l2 = ((g_hat_eval - g_eval) ** 2).sum(dim=-1)
        dec_loss = (1.0 - cos_c) + float(beta_feat) * dec_l2

        offset = 0
        for local_j, global_i in enumerate(range(c0, c1)):
            m_len = len(cell_idx_list[global_i])
            if m_len == 0:
                continue
            sl = slice(offset, offset + m_len)
            offset += m_len
            ci_i = torch.from_numpy(np.asarray(cell_idx_list[global_i], dtype=np.int64)).to(device)
            rmasks = region_masks_list[global_i]
            for r in DECODED_REGIONS:
                sel = rmasks[r][ci_i]
                cnt = int(sel.sum().item())
                if cnt == 0:
                    continue
                acc = per_sample[global_i][r]
                acc["count"] += float(cnt)
                acc["cos_centred"] += float(cos_c[sl][sel].double().sum().item())
                acc["cos"] += float(cos_raw[sl][sel].double().sum().item())
                acc["dec_l2"] += float(dec_l2[sl][sel].double().sum().item())
                acc["dec_loss"] += float(dec_loss[sl][sel].double().sum().item())
    return per_sample


class _StepAccumulator:
    """Accumulates per-step latent, norm-health, and decoded metrics across all windows."""

    def __init__(self, horizon: int) -> None:
        self.horizon = int(horizon)
        self.steps: list[dict[str, Any]] = [self._new_step() for _ in range(self.horizon)]

    @staticmethod
    def _new_step() -> dict[str, Any]:
        return {
            "n_win": 0,
            "weighted_num": 0.0,
            "weighted_den": 0.0,
            "grid_mse_sum": 0.0,
            "geo_mse_sum": 0.0,
            "col_mse_sum": 0.0,
            "region_mse": {r: {"sum": 0.0, "cnt": 0.0} for r in LATENT_REGIONS},
            "region_cos": {r: {"sum": 0.0, "cnt": 0.0} for r in COS_REGIONS},
            "norm": {r: {"cnt": 0.0, "sum": 0.0, "sum_sq": 0.0} for r in NORM_REGIONS},
            "decoded_raw": {r: {"count": 0.0, "cos_centred": 0.0, "cos": 0.0, "dec_l2": 0.0, "dec_loss": 0.0} for r in DECODED_REGIONS},
            "decoded_renorm": {r: {"count": 0.0, "cos_centred": 0.0, "cos": 0.0, "dec_l2": 0.0, "dec_loss": 0.0} for r in DECODED_REGIONS},
        }

    def merge_decoded(self, step_idx: int, key: str, sample_list: list[dict[str, dict[str, float]]]) -> None:
        dst = self.steps[step_idx][key]
        for smp in sample_list:
            for r in DECODED_REGIONS:
                for m_k, val in smp[r].items():
                    dst[r][m_k] += val

    def finalize_step(self, step_idx: int, renorm_primary: bool = False) -> dict[str, float]:
        s = self.steps[step_idx]
        n = max(s["n_win"], 1)
        out: dict[str, float] = {
            "feat_weighted": _safe_div(s["weighted_num"], s["weighted_den"]),
            "feat": s["grid_mse_sum"] / n,
            "geo": s["geo_mse_sum"] / n,
            "col": s["col_mse_sum"] / n,
        }
        for r in LATENT_REGIONS:
            st = s["region_mse"][r]
            out[f"latent_mse/{r}"] = _safe_div(st["sum"], st["cnt"])
            out[f"voxel_count/{r}"] = float(st["cnt"])
        for r in COS_REGIONS:
            st = s["region_cos"][r]
            out[f"latent_cos/{r}"] = _safe_div(st["sum"], st["cnt"])
        for r in NORM_REGIONS:
            st = s["norm"][r]
            if st["cnt"] > 0:
                mean = st["sum"] / st["cnt"]
                var = max(st["sum_sq"] / st["cnt"] - mean * mean, 0.0)
                out[f"norm_mean/{r}"] = float(mean)
                out[f"norm_std/{r}"] = float(math.sqrt(var))
            else:
                out[f"norm_mean/{r}"] = float("nan")
                out[f"norm_std/{r}"] = float("nan")

        primary_key = "decoded_renorm" if renorm_primary else "decoded_raw"
        for src_key, prefix in ((primary_key, ""), ("decoded_renorm", "renorm_")):
            dec = s[src_key]
            for r in DECODED_REGIONS:
                cnt = dec[r]["count"]
                for m_k in ("cos_centred", "cos", "dec_l2", "dec_loss"):
                    out[f"{prefix}{m_k}/{r}"] = _safe_div(dec[r][m_k], cnt)
        return out


def _mean_across_steps(per_step: dict[int, dict[str, float]], keys: Iterable[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in keys:
        vals = [per_step[h][k] for h in sorted(per_step) if k in per_step[h] and not math.isnan(per_step[h][k])]
        out[k] = float(sum(vals) / len(vals)) if vals else float("nan")
    return out


def _save_rng_state(device: str | torch.device) -> tuple[torch.Tensor, torch.Tensor | None]:
    cpu_state = torch.random.get_rng_state()
    use_cuda = torch.cuda.is_available() and str(device).startswith("cuda")
    cuda_state = torch.cuda.get_rng_state(device) if use_cuda else None
    return cpu_state, cuda_state


def _restore_rng_state(device: str | torch.device, saved: tuple[torch.Tensor, torch.Tensor | None]) -> None:
    cpu_state, cuda_state = saved
    torch.random.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device)


@torch.no_grad()
def evaluate_rollout(
    geo_exec: Any,
    feat_exec: Any,
    ae: Any,
    loader: Any,
    occ_cache: dict[tuple[int, int], np.ndarray],
    pf: Any,
    stats_mu: torch.Tensor,
    n_hist: int,
    horizon: int,
    base: int,
    object_alpha: float,
    beta_feat: float,
    infer_hist_noise: float,
    future_slot_noise_cond: float,
    future_geo: str,
    rollout_renorm: str,
    val_seed: int,
    device: str | torch.device,
    use_bf16: bool = True,
    decode: bool = False,
    decode_cell_chunk: int = 32,
) -> dict[str, Any]:
    """Run deterministic H-step rollout evaluation with separate RNG generators for geo vs feat."""
    was_feat_training = bool(getattr(feat_exec, "training", False))
    feat_exec.eval()
    if geo_exec is not None:
        geo_exec.eval()
    if ae is not None:
        ae.eval()

    saved_rng = _save_rng_state(device)
    dev = torch.device(device)
    use_cuda = torch.cuda.is_available() and dev.type == "cuda"
    gen_geo = torch.Generator(device=dev).manual_seed(int(val_seed))
    gen_feat = torch.Generator(device=dev).manual_seed(int(val_seed) + 10007)

    acc = _StepAccumulator(horizon)
    renorm_feedback = rollout_renorm == "feedback"
    renorm_decode_primary = rollout_renorm == "decode_only"

    try:
        for batch in loader:
            z = batch["z_seq"].to(dev, non_blocking=True)
            act = batch["actions"].to(dev, non_blocking=True)
            obj_occ = batch["obj_occ"].to(dev, non_blocking=True)
            ep_ids = [int(x) for x in batch["ep_id"].tolist()]
            start_frames = [int(x) for x in batch["start_frame"].tolist()]

            B, _, C, nz, ny, nx = z.shape
            k = C - base
            nvox = nz * ny * nx
            z_hist = z[:, :n_hist].clone()
            s0_frames = [sf + n_hist - 1 for sf in start_frames]
            feat_occ_s0_list = [_occ_mask_from_indices(occ_cache[(ep, s0)], nvox, dev) for ep, s0 in zip(ep_ids, s0_frames)]
            obj_s0_list = [obj_occ[b, n_hist - 1].reshape(-1) > 0.5 for b in range(B)]

            for step in range(horizon):
                h = step + 1
                t_loc = n_hist + step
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
                            future_cond=future_slot_noise_cond,
                            generator=gen_geo,
                        ).float()
                    else:
                        g = z[:, t_loc : t_loc + 1, :base].float()

                    ns = torch.full((B, n_hist), float(infer_hist_noise), device=dev, dtype=z_hist.dtype)
                    pred = feat_step(
                        feat_exec,
                        z_hist,
                        ah,
                        an,
                        ns,
                        g,
                        future_cond=future_slot_noise_cond,
                        generator=gen_feat,
                    ).float()

                pred_feat = pred[:, 0, base:]
                gt_feat = z[:, t_loc, base:].float()
                sq_feat = (pred_feat - gt_feat) ** 2  # (B, k, nz, ny, nx)

                w_t = 1.0 + (float(object_alpha) - 1.0) * obj_occ[:, t_loc]  # (B, nz, ny, nx)
                st_acc = acc.steps[step]
                st_acc["n_win"] += B
                st_acc["weighted_num"] += float((sq_feat.sum(dim=1) * w_t).double().sum().item())
                st_acc["weighted_den"] += float(k * w_t.double().sum().item())
                st_acc["grid_mse_sum"] += float(sq_feat.mean(dim=(1, 2, 3, 4)).double().sum().item())

                geo_sq = (g[:, 0] - z[:, t_loc, :base].float()) ** 2
                st_acc["geo_mse_sum"] += float(geo_sq[:, :4].mean(dim=(1, 2, 3, 4)).double().sum().item())
                st_acc["col_mse_sum"] += float(geo_sq[:, 4:base].mean(dim=(1, 2, 3, 4)).double().sum().item())

                sq_vox = sq_feat.mean(dim=1).reshape(B, nvox)
                pred_flat = pred_feat.reshape(B, k, nvox)
                gt_flat = gt_feat.reshape(B, k, nvox)
                cos_vox = F.cosine_similarity(pred_flat, gt_flat, dim=1, eps=1e-8)
                norms_vox = torch.linalg.vector_norm(pred_flat, dim=1)

                region_masks_batch: list[dict[str, torch.Tensor]] = []
                cell_idx_batch: list[np.ndarray] = []
                cell_feat_batch: list[np.ndarray] = []

                for b in range(B):
                    t_ep = s0_frames[b] + h
                    ci_np = occ_cache[(ep_ids[b], t_ep)]
                    feat_occ_t = _occ_mask_from_indices(ci_np, nvox, dev)
                    obj_t = obj_occ[b, t_loc].reshape(-1) > 0.5
                    rmasks = compute_region_masks(feat_occ_s0_list[b], feat_occ_t, obj_s0_list[b], obj_t)
                    region_masks_batch.append(rmasks)

                    for r in LATENT_REGIONS:
                        sel = rmasks[r]
                        cnt = int(sel.sum().item())
                        if cnt > 0:
                            st_acc["region_mse"][r]["sum"] += float(sq_vox[b][sel].double().sum().item())
                            st_acc["region_mse"][r]["cnt"] += float(cnt)
                    for r in COS_REGIONS:
                        sel = rmasks[r]
                        cnt = int(sel.sum().item())
                        if cnt > 0:
                            st_acc["region_cos"][r]["sum"] += float(cos_vox[b][sel].double().sum().item())
                            st_acc["region_cos"][r]["cnt"] += float(cnt)

                    norm_masks = {
                        "occupied": feat_occ_t,
                        "moving": rmasks["moving"],
                        "empty": ~feat_occ_t,
                    }
                    for r, sel in norm_masks.items():
                        cnt = int(sel.sum().item())
                        if cnt > 0:
                            nv = norms_vox[b][sel].double()
                            st_acc["norm"][r]["cnt"] += float(cnt)
                            st_acc["norm"][r]["sum"] += float(nv.sum().item())
                            st_acc["norm"][r]["sum_sq"] += float((nv * nv).sum().item())

                    if decode and pf is not None:
                        idx_f, cf_np, _ = pf.frame(ep_ids[b], t_ep)
                        cell_idx_batch.append(idx_f)
                        cell_feat_batch.append(cf_np)

                if decode and ae is not None and pf is not None:
                    dec_raw = _decode_feature_metrics(
                        ae,
                        pred_feat,
                        cell_idx_batch,
                        cell_feat_batch,
                        region_masks_batch,
                        stats_mu,
                        beta_feat,
                        chunk_size=decode_cell_chunk,
                    )
                    acc.merge_decoded(step, "decoded_raw", dec_raw)

                    pred_renorm = F.normalize(pred_feat, dim=1, eps=1e-8)
                    dec_renorm = _decode_feature_metrics(
                        ae,
                        pred_renorm,
                        cell_idx_batch,
                        cell_feat_batch,
                        region_masks_batch,
                        stats_mu,
                        beta_feat,
                        chunk_size=decode_cell_chunk,
                    )
                    acc.merge_decoded(step, "decoded_renorm", dec_renorm)

                nxt_feat = pred[:, :, base:].detach()
                if renorm_feedback:
                    nxt_feat = F.normalize(nxt_feat, dim=2, eps=1e-8)
                nxt = torch.cat([g.to(dtype=z_hist.dtype), nxt_feat.to(dtype=z_hist.dtype)], dim=2)
                z_hist = torch.cat([z_hist[:, 1:], nxt], dim=1)
    finally:
        _restore_rng_state(device, saved_rng)
        if was_feat_training:
            feat_exec.train()

    per_step = {
        h_idx + 1: acc.finalize_step(h_idx, renorm_primary=renorm_decode_primary)
        for h_idx in range(horizon)
    }
    all_keys = list(per_step[1].keys()) if per_step else []
    mean_metrics = _mean_across_steps(per_step, all_keys)
    return {
        "per_step": per_step,
        "mean": mean_metrics,
        "geo_sanity": {
            "val/geo": float(mean_metrics.get("geo", float("nan"))),
            "val/col": float(mean_metrics.get("col", float("nan"))),
            "val/geo_last": float(per_step[horizon]["geo"]),
            "val/col_last": float(per_step[horizon]["col"]),
        },
    }


@torch.no_grad()
def compute_static_baselines(
    ae: Any,
    loader: Any,
    occ_cache: dict[tuple[int, int], np.ndarray],
    pf: Any,
    stats_mu: torch.Tensor,
    n_hist: int,
    horizon: int,
    base: int,
    object_alpha: float,
    beta_feat: float,
    device: str | torch.device,
    decode_cell_chunk: int = 32,
) -> dict[str, Any]:
    """Compute persistence baseline, AE reconstruction ceiling, and mean-feature baseline once at startup."""
    dev = torch.device(device)
    if ae is not None:
        ae.eval()
    mu_eval = stats_mu.to(device=dev, dtype=torch.float32)
    mu_unit = F.normalize(mu_eval, dim=0, eps=1e-6)

    persist_acc = _StepAccumulator(horizon)
    ae_acc = _StepAccumulator(horizon)
    mb_sums = [{r: {"sum": 0.0, "cnt": 0.0} for r in DECODED_REGIONS} for _ in range(horizon)]

    for batch in loader:
        z = batch["z_seq"].to(dev, non_blocking=True)
        obj_occ = batch["obj_occ"].to(dev, non_blocking=True)
        ep_ids = [int(x) for x in batch["ep_id"].tolist()]
        start_frames = [int(x) for x in batch["start_frame"].tolist()]

        B, _, C, nz, ny, nx = z.shape
        k = C - base
        nvox = nz * ny * nx
        s0_frames = [sf + n_hist - 1 for sf in start_frames]
        z_s0_feat = z[:, n_hist - 1, base:].float()
        feat_occ_s0_list = [_occ_mask_from_indices(occ_cache[(ep, s0)], nvox, dev) for ep, s0 in zip(ep_ids, s0_frames)]
        obj_s0_list = [obj_occ[b, n_hist - 1].reshape(-1) > 0.5 for b in range(B)]

        for step in range(horizon):
            h = step + 1
            t_loc = n_hist + step
            gt_feat = z[:, t_loc, base:].float()
            sq_persist = (z_s0_feat - gt_feat) ** 2
            w_t = 1.0 + (float(object_alpha) - 1.0) * obj_occ[:, t_loc]

            st_p = persist_acc.steps[step]
            st_p["n_win"] += B
            st_p["weighted_num"] += float((sq_persist.sum(dim=1) * w_t).double().sum().item())
            st_p["weighted_den"] += float(k * w_t.double().sum().item())
            st_p["grid_mse_sum"] += float(sq_persist.mean(dim=(1, 2, 3, 4)).double().sum().item())

            sq_vox = sq_persist.mean(dim=1).reshape(B, nvox)
            cos_vox = F.cosine_similarity(z_s0_feat.reshape(B, k, nvox), gt_feat.reshape(B, k, nvox), dim=1, eps=1e-8)

            region_masks_batch: list[dict[str, torch.Tensor]] = []
            cell_idx_batch: list[np.ndarray] = []
            cell_feat_batch: list[np.ndarray] = []

            for b in range(B):
                t_ep = s0_frames[b] + h
                ci_np = occ_cache[(ep_ids[b], t_ep)]
                feat_occ_t = _occ_mask_from_indices(ci_np, nvox, dev)
                obj_t = obj_occ[b, t_loc].reshape(-1) > 0.5
                rmasks = compute_region_masks(feat_occ_s0_list[b], feat_occ_t, obj_s0_list[b], obj_t)
                region_masks_batch.append(rmasks)

                for r in LATENT_REGIONS:
                    sel = rmasks[r]
                    cnt = int(sel.sum().item())
                    if cnt > 0:
                        st_p["region_mse"][r]["sum"] += float(sq_vox[b][sel].double().sum().item())
                        st_p["region_mse"][r]["cnt"] += float(cnt)
                for r in COS_REGIONS:
                    sel = rmasks[r]
                    cnt = int(sel.sum().item())
                    if cnt > 0:
                        st_p["region_cos"][r]["sum"] += float(cos_vox[b][sel].double().sum().item())
                        st_p["region_cos"][r]["cnt"] += float(cnt)

                if pf is not None:
                    idx_f, cf_np, _ = pf.frame(ep_ids[b], t_ep)
                    cell_idx_batch.append(idx_f)
                    cell_feat_batch.append(cf_np)
                    if len(idx_f) > 0:
                        ci_t = torch.from_numpy(np.asarray(idx_f, dtype=np.int64)).to(dev)
                        t_gt = F.normalize(torch.from_numpy(np.asarray(cf_np, dtype=np.float32)).to(dev), dim=-1, eps=1e-6)
                        mb_cos = (t_gt @ mu_unit).double()
                        for r in DECODED_REGIONS:
                            sel = rmasks[r][ci_t]
                            cnt = int(sel.sum().item())
                            if cnt > 0:
                                mb_sums[step][r]["sum"] += float(mb_cos[sel].sum().item())
                                mb_sums[step][r]["cnt"] += float(cnt)

            if ae is not None and pf is not None:
                persist_acc.merge_decoded(
                    step,
                    "decoded_raw",
                    _decode_feature_metrics(
                        ae,
                        z_s0_feat,
                        cell_idx_batch,
                        cell_feat_batch,
                        region_masks_batch,
                        stats_mu,
                        beta_feat,
                        chunk_size=decode_cell_chunk,
                    ),
                )
                ae_acc.merge_decoded(
                    step,
                    "decoded_raw",
                    _decode_feature_metrics(
                        ae,
                        gt_feat,
                        cell_idx_batch,
                        cell_feat_batch,
                        region_masks_batch,
                        stats_mu,
                        beta_feat,
                        chunk_size=decode_cell_chunk,
                    ),
                )

    persist_per_step = {h_idx + 1: persist_acc.finalize_step(h_idx) for h_idx in range(horizon)}
    ae_per_step = {h_idx + 1: ae_acc.finalize_step(h_idx) for h_idx in range(horizon)}
    persist_mean = _mean_across_steps(persist_per_step, persist_per_step[1].keys()) if persist_per_step else {}
    ae_mean = _mean_across_steps(ae_per_step, ae_per_step[1].keys()) if ae_per_step else {}

    mb_per_step = {
        h_idx + 1: {r: _safe_div(mb_sums[h_idx][r]["sum"], mb_sums[h_idx][r]["cnt"]) for r in DECODED_REGIONS}
        for h_idx in range(horizon)
    }
    mb_mean = {
        r: float(np.nanmean([mb_per_step[h][r] for h in sorted(mb_per_step)])) if mb_per_step else float("nan")
        for r in DECODED_REGIONS
    }

    return {
        "persist": {"per_step": persist_per_step, "mean": persist_mean},
        "ae_recon": {"per_step": ae_per_step, "mean": ae_mean},
        "cos_mean_baseline": {"per_step": mb_per_step, "mean": mb_mean},
    }


def _format_epoch_payload(
    epoch: int,
    global_step: int,
    train_loss: float,
    max_ar: int,
    lr: float,
    backbone_drift: float,
    val_res: dict[str, Any],
    baselines: dict[str, Any],
    train_eval_res: dict[str, Any] | None = None,
    decoded_this_epoch: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build (wandb_payload, jsonl_record) from epoch results."""
    vm = val_res["mean"]
    vp = val_res["per_step"]
    horizon = len(vp)
    h1 = 1
    h6 = min(6, horizon)
    h11 = horizon
    pm = baselines["persist"]["mean"]
    am = baselines["ae_recon"]["mean"]
    mb = baselines["cos_mean_baseline"]["mean"]

    wandb_payload: dict[str, Any] = {
        "train/loss": float(train_loss),
        "latent_mse/feat_weighted": float(vm["feat_weighted"]),
        "latent_mse/feat": float(vm["feat"]),
        "latent_mse/all": float(vm["latent_mse/all"]),
        "latent_mse/moving": float(vm["latent_mse/moving"]),
        "latent_mse/static": float(vm["latent_mse/static"]),
        "latent_mse/object": float(vm["latent_mse/object"]),
        "latent_mse/newly_occupied": float(vm["latent_mse/newly_occupied"]),
        "latent_mse/vacated": float(vm["latent_mse/vacated"]),
        "latent_mse/empty_static": float(vm["latent_mse/empty_static"]),
        "latent_mse/persist_moving": float(pm["latent_mse/moving"]),
        "latent_mse/persist_object": float(pm["latent_mse/object"]),
        "horizon/h1_moving": float(vp[h1]["latent_mse/moving"]),
        "horizon/h6_moving": float(vp[h6]["latent_mse/moving"]),
        "horizon/h11_moving": float(vp[h11]["latent_mse/moving"]),
        "horizon/h1_object": float(vp[h1]["latent_mse/object"]),
        "horizon/h6_object": float(vp[h6]["latent_mse/object"]),
        "horizon/h11_object": float(vp[h11]["latent_mse/object"]),
        "latent_health/cos_all": float(vm["latent_cos/all"]),
        "latent_health/cos_moving": float(vm["latent_cos/moving"]),
        "latent_health/cos_static": float(vm["latent_cos/static"]),
        "latent_health/cos_object": float(vm["latent_cos/object"]),
        "latent_health/norm_h1_moving": float(vp[h1]["norm_mean/moving"]),
        "latent_health/norm_h11_moving": float(vp[h11]["norm_mean/moving"]),
        "latent_health/norm_h11_occupied": float(vp[h11]["norm_mean/occupied"]),
        "latent_health/norm_h11_empty": float(vp[h11]["norm_mean/empty"]),
        "opt/backbone_drift": float(backbone_drift),
        "opt/max_ar": int(max_ar),
    }

    # Static baselines re-emitted every epoch so each chart draws them as flat reference
    # lines next to the metric they bound (persist = floor, ae_recon = ceiling).
    pps = baselines["persist"]["per_step"]
    latent_refs = {
        "latent_mse/persist_feat_weighted": pm.get("feat_weighted"),
        "horizon/persist_h1_moving": pps[h1].get("latent_mse/moving"),
        "horizon/persist_h6_moving": pps[h6].get("latent_mse/moving"),
        "horizon/persist_h11_moving": pps[h11].get("latent_mse/moving"),
        "horizon/persist_h1_object": pps[h1].get("latent_mse/object"),
        "horizon/persist_h6_object": pps[h6].get("latent_mse/object"),
        "horizon/persist_h11_object": pps[h11].get("latent_mse/object"),
        "latent_health/persist_cos_moving": pm.get("latent_cos/moving"),
        "latent_health/persist_cos_object": pm.get("latent_cos/object"),
    }
    wandb_payload.update({k: float(v) for k, v in latent_refs.items() if v is not None})

    if decoded_this_epoch:
        wandb_payload.update(
            {
                "decoded/cos_centred": float(vm["cos_centred/all"]),
                "decoded/cos_centred_moving": float(vm["cos_centred/moving"]),
                "decoded/cos_centred_static": float(vm["cos_centred/static"]),
                "decoded/cos_centred_object": float(vm["cos_centred/object"]),
                "decoded/cos_centred_newly_occupied": float(vm["cos_centred/newly_occupied"]),
                "decoded/cos_centred_h11_moving": float(vp[h11]["cos_centred/moving"]),
                "decoded/cos_centred_renorm_moving": float(vm["renorm_cos_centred/moving"]),
                "decoded/cos_centred_renorm_object": float(vm["renorm_cos_centred/object"]),
                "decoded/cos_moving": float(vm["cos/moving"]),
                "decoded/persist_cos_centred_moving": float(pm["cos_centred/moving"]),
                "decoded/ae_recon_cos_centred_moving": float(am["cos_centred/moving"]),
                "decoded/persist_cos_moving": float(pm["cos/moving"]),
                "decoded/ae_recon_cos_moving": float(am["cos/moving"]),
                "decoded/cos_mean_baseline": float(mb["moving"]),
                "decoded/dec_l2_all": float(vm["dec_l2/all"]),
                "decoded/dec_l2_moving": float(vm["dec_l2/moving"]),
                "decoded/dec_l2_object": float(vm["dec_l2/object"]),
            }
        )
        decoded_refs = {
            "decoded/persist_cos_centred_object": pm.get("cos_centred/object"),
            "decoded/ae_recon_cos_centred_object": am.get("cos_centred/object"),
            "decoded/persist_dec_l2_moving": pm.get("dec_l2/moving"),
            "decoded/persist_dec_l2_object": pm.get("dec_l2/object"),
            "decoded/ae_recon_dec_l2_moving": am.get("dec_l2/moving"),
            "decoded/ae_recon_dec_l2_object": am.get("dec_l2/object"),
        }
        wandb_payload.update({k: float(v) for k, v in decoded_refs.items() if v is not None})

    if train_eval_res is not None:
        tem = train_eval_res["mean"]
        wandb_payload.update(
            {
                "train_eval/feat_weighted": float(tem["feat_weighted"]),
                "train_eval/feat_moving": float(tem["latent_mse/moving"]),
                "train_eval/feat_object": float(tem["latent_mse/object"]),
                "train_eval/cos_centred_moving": float(tem["cos_centred/moving"]),
            }
        )

    rec: dict[str, Any] = {
        "epoch": int(epoch),
        "global_step": int(global_step),
        "lr": float(lr),
        "max_ar": int(max_ar),
        "train/loss": float(train_loss),
        **wandb_payload,
        **val_res["geo_sanity"],
        "horizon/h1_all": float(vp[h1]["latent_mse/all"]),
        "horizon/h6_all": float(vp[h6]["latent_mse/all"]),
        "horizon/h11_all": float(vp[h11]["latent_mse/all"]),
    }

    for h_lbl, h_step in (("h1", h1), ("h11", h11)):
        for nr in NORM_REGIONS:
            rec[f"latent_health/norm_mean_{h_lbl}_{nr}"] = float(vp[h_step][f"norm_mean/{nr}"])
            rec[f"latent_health/norm_std_{h_lbl}_{nr}"] = float(vp[h_step][f"norm_std/{nr}"])

    if decoded_this_epoch:
        rec["decoded/cos_centred_renorm_all"] = float(vm["renorm_cos_centred/all"])
        for dr in DECODED_REGIONS:
            for mk in ("cos_centred", "cos", "dec_l2", "dec_loss"):
                rec[f"decoded/{mk}_{dr}"] = float(vm[f"{mk}/{dr}"])
                rec[f"decoded/h1_{mk}_{dr}"] = float(vp[h1][f"{mk}/{dr}"])
                rec[f"decoded/h11_{mk}_{dr}"] = float(vp[h11][f"{mk}/{dr}"])

    if train_eval_res is not None:
        tem = train_eval_res["mean"]
        tep = train_eval_res["per_step"]
        rec["train_eval/feat"] = float(tem["feat"])
        for lr_reg in LATENT_REGIONS:
            rec[f"train_eval/feat_{lr_reg}"] = float(tem[f"latent_mse/{lr_reg}"])
        for dr in DECODED_REGIONS:
            for mk in ("cos_centred", "cos", "dec_l2", "dec_loss"):
                rec[f"train_eval/{mk}_{dr}"] = float(tem[f"{mk}/{dr}"])
                rec[f"train_eval/h11_{mk}_{dr}"] = float(tep[h11][f"{mk}/{dr}"])

    return wandb_payload, rec


def train_one_epoch(
    geo_exec: Any,
    feat_exec: Any,
    raw_feat: torch.nn.Module,
    train_loader: Any,
    opt: torch.optim.Optimizer,
    sched: Any,
    n_hist: int,
    max_ar: int,
    base: int,
    cfg: dict[str, Any],
    device: str | torch.device,
    global_step: int = 0,
    tracker: Any = None,
    lr_log_path: str | Path | None = None,
) -> tuple[float, int, float]:
    """Run one epoch of truncated-BPTT Stage-2 feature dynamics training."""
    raw_feat.train()
    feat_exec.train()
    if geo_exec is not None:
        geo_exec.eval()

    dev = torch.device(device)
    use_cuda = torch.cuda.is_available() and dev.type == "cuda"
    use_bf16 = bool(_get_cfg(cfg, ("bf16",), default=True)) and use_cuda
    iters = int(_get_cfg(cfg, ("iters_per_epoch",), ("iters",), default=500))
    object_alpha = float(_get_cfg(cfg, ("object_alpha",), default=20.0))
    discount = float(_get_cfg(cfg, ("discount",), default=0.95))
    max_hist_noise = float(_get_cfg(cfg, ("max_hist_noise",), default=0.4))
    infer_hist_noise = float(_get_cfg(cfg, ("infer_hist_noise",), default=0.1))
    future_cond = float(_get_cfg(cfg, ("future_slot_noise_cond",), default=1.0))
    future_geo = str(_get_cfg(cfg, ("future_geo",), default="pred"))
    rollout_renorm = str(_get_cfg(cfg, ("rollout_renorm",), default="off"))
    grad_clip = float(_get_cfg(cfg, ("grad_clip",), default=10.0))
    lr_schedule = str(_get_cfg(cfg, ("lr_schedule",), default="const"))
    lr_log_interval = int(_get_cfg(cfg, ("lr_log_interval",), default=50))

    lr_fh = None
    if lr_log_path is not None:
        lp = Path(lr_log_path)
        lp.parent.mkdir(parents=True, exist_ok=True)
        lr_fh = open(lp, "a", encoding="utf-8")

    total_loss = 0.0
    it = iter(train_loader)
    t0 = time.time()
    try:
        for b_idx in range(iters):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(train_loader)
                batch = next(it)

            z = batch["z_seq"].to(dev, non_blocking=True)
            act = batch["actions"].to(dev, non_blocking=True)
            obj_occ = batch["obj_occ"].to(dev, non_blocking=True)
            B, _, C, _, _, _ = z.shape
            k = C - base

            opt.zero_grad(set_to_none=True)
            z_hist = z[:, :n_hist].clone()
            batch_loss = 0.0

            for ar in range(1 + int(max_ar)):
                t_loc = n_hist + ar
                ah = act[:, t_loc - n_hist : t_loc]
                an = act[:, t_loc : t_loc + 1]

                with torch.no_grad():
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        if future_geo == "pred":
                            g = geo_step(
                                geo_exec,
                                z_hist[:, :, :base],
                                ah,
                                an,
                                hist_noise=infer_hist_noise,
                                future_cond=future_cond,
                            ).float()
                        else:
                            g = z[:, t_loc : t_loc + 1, :base].float()

                ns = torch.rand(B, n_hist, device=dev, dtype=z_hist.dtype) * max_hist_noise
                noisy_hist = z_hist + torch.randn_like(z_hist) * ns[:, :, None, None, None, None]

                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    pred = feat_step(
                        feat_exec,
                        noisy_hist,
                        ah,
                        an,
                        ns,
                        g,
                        future_cond=future_cond,
                    )
                pred_f32 = pred.float()
                w_t = 1.0 + (object_alpha - 1.0) * obj_occ[:, t_loc]
                sq_feat = (pred_f32[:, 0, base:] - z[:, t_loc, base:].float()) ** 2
                frame_loss = (sq_feat.sum(dim=1) * w_t).sum() / (k * w_t.sum().clamp(min=1.0))
                step_loss = (discount ** ar) * frame_loss
                step_loss.backward()
                batch_loss += float(step_loss.detach().item())

                nxt_feat = pred_f32[:, :, base:].detach()
                if rollout_renorm == "feedback":
                    nxt_feat = F.normalize(nxt_feat, dim=2, eps=1e-8)
                nxt = torch.cat([g.to(dtype=z_hist.dtype), nxt_feat.to(dtype=z_hist.dtype)], dim=2)
                z_hist = torch.cat([z_hist[:, 1:], nxt], dim=1)

            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(raw_feat.parameters(), grad_clip)
            current_lr = float(opt.param_groups[0]["lr"])
            opt.step()
            if sched is not None:
                sched.step()

            should_log_lr = (
                (lr_schedule != "const" and lr_log_interval > 0 and (global_step == 0 or global_step % lr_log_interval == 0))
                or (lr_schedule == "const" and b_idx == 0)
            )
            if should_log_lr:
                if tracker is not None and hasattr(tracker, "log_lr"):
                    tracker.log_lr(global_step, current_lr)
                if lr_fh is not None:
                    lr_fh.write(json.dumps({"global_step": int(global_step), "lr": current_lr}) + "\n")

            total_loss += batch_loss
            global_step += 1
    finally:
        if lr_fh is not None:
            lr_fh.close()

    dt = max(time.time() - t0, 1e-6)
    return total_loss / max(iters, 1), global_step, iters / dt


def _build_horizon_val_payload(
    cfg: dict[str, Any],
    best_epoch: int,
    best_val_weighted: float,
    pred_res: dict[str, Any],
    oracle_res: dict[str, Any],
    baselines: dict[str, Any],
) -> dict[str, Any]:
    """Assemble ``horizon_val.json`` across pred, pred_renorm, persist, ae_recon, and oracle_geo."""
    per_step_pred = pred_res["per_step"]
    per_step_oracle = oracle_res["per_step"]

    def _extract_variant(per_step_src: dict[int, dict[str, float]], prefix: str = "") -> dict[str, Any]:
        out_steps: dict[str, dict[str, float]] = {}
        for h, row in sorted(per_step_src.items()):
            step_d: dict[str, float] = {}
            for r in LATENT_REGIONS:
                if f"latent_mse/{r}" in row:
                    step_d[f"latent_mse/{r}"] = float(row[f"latent_mse/{r}"])
            for r in COS_REGIONS:
                if f"latent_cos/{r}" in row:
                    step_d[f"latent_cos/{r}"] = float(row[f"latent_cos/{r}"])
            for r in DECODED_REGIONS:
                for mk in ("cos_centred", "cos", "dec_l2", "dec_loss"):
                    src_k = f"{prefix}{mk}/{r}"
                    if src_k in row:
                        step_d[f"{mk}/{r}"] = float(row[src_k])
            for nr in NORM_REGIONS:
                for nk in ("norm_mean", "norm_std"):
                    src_k = f"{nk}/{nr}"
                    if src_k in row:
                        step_d[src_k] = float(row[src_k])
            for scalar in ("feat_weighted", "feat"):
                if scalar in row:
                    step_d[scalar] = float(row[scalar])
            out_steps[str(h)] = step_d
        all_keys = list(next(iter(out_steps.values())).keys()) if out_steps else []
        mean_d = _mean_across_steps({int(h): v for h, v in out_steps.items()}, all_keys)
        return {"per_step": out_steps, "mean": mean_d}

    renorm_primary = str(_get_cfg(cfg, ("rollout_renorm",), default="off")) == "decode_only"
    pred_variant = _extract_variant(per_step_pred, prefix="" if not renorm_primary else "")
    pred_renorm_variant = _extract_variant(per_step_pred, prefix="renorm_")
    oracle_variant = _extract_variant(per_step_oracle, prefix="")
    oracle_renorm_variant = _extract_variant(per_step_oracle, prefix="renorm_")

    persist_steps = {str(h): {k: float(v) for k, v in row.items()} for h, row in baselines["persist"]["per_step"].items()}
    ae_steps = {str(h): {k: float(v) for k, v in row.items()} for h, row in baselines["ae_recon"]["per_step"].items()}

    return {
        "fps": 15.0,
        "horizon": len(per_step_pred),
        "n_windows": int(_get_cfg(cfg, ("val_windows",), default=160)),
        "best_epoch": int(best_epoch),
        "best_val_weighted": float(best_val_weighted),
        "geo_sanity": pred_res["geo_sanity"],
        "cos_mean_baseline": baselines["cos_mean_baseline"]["mean"],
        "cos_mean_baseline_per_step": {str(h): v for h, v in baselines["cos_mean_baseline"]["per_step"].items()},
        "variants": {
            "pred": pred_variant,
            "pred_renorm": pred_renorm_variant,
            "persist": {"per_step": persist_steps, "mean": baselines["persist"]["mean"]},
            "ae_recon": {"per_step": ae_steps, "mean": baselines["ae_recon"]["mean"]},
            "oracle_geo": oracle_variant,
            "oracle_geo_renorm": oracle_renorm_variant,
        },
    }


def _build_final_summary(
    cfg: dict[str, Any],
    best_epoch: int,
    best_val_weighted: float,
    horizon_val: dict[str, Any],
    baselines: dict[str, Any],
) -> dict[str, Any]:
    """Build scalar summary payload for ``wandb.run.summary``."""
    summary: dict[str, Any] = {
        "best_epoch": int(best_epoch),
        "best_val_weighted": float(best_val_weighted),
        **horizon_val["geo_sanity"],
    }
    for r in DECODED_REGIONS:
        summary[f"baseline/cos_mean_{r}"] = float(baselines["cos_mean_baseline"]["mean"][r])
        for vname in ("persist", "ae_recon"):
            vm = baselines[vname]["mean"]
            for mk in ("cos_centred", "cos", "dec_l2"):
                if f"{mk}/{r}" in vm:
                    summary[f"baseline/{vname}_{mk}_{r}"] = float(vm[f"{mk}/{r}"])
    for lr_reg in LATENT_REGIONS:
        pm = baselines["persist"]["mean"]
        if f"latent_mse/{lr_reg}" in pm:
            summary[f"baseline/persist_latent_mse_{lr_reg}"] = float(pm[f"latent_mse/{lr_reg}"])

    variants = horizon_val.get("variants", {})
    for vname in ("pred", "pred_renorm", "oracle_geo"):
        vm = variants.get(vname, {}).get("mean", {})
        for key in ("feat_weighted", "feat", "latent_mse/moving", "latent_mse/object", "cos_centred/moving", "cos_centred/object"):
            if key in vm:
                summary[f"best/{vname}/{key}"] = float(vm[key])
    return summary


def run_training(
    cfg: dict[str, Any],
    run_name: str,
    out_dir: str | Path,
    geo_model: CoarseDynamics3D | None,
    geo_snapshot: dict[str, torch.Tensor] | None,
    raw_feat: torch.nn.Module,
    ae: Any,
    train_loader: Any,
    val_loader: Any,
    train_eval_loader: Any | None,
    occ_cache: dict[tuple[int, int], np.ndarray],
    pf: Any,
    stats_data: Any,
    amean: np.ndarray,
    astd: np.ndarray,
    base: int,
    device: str | torch.device,
    *,
    init_backbone_ref: dict[str, torch.Tensor] | None = None,
    resume_path: str | Path | None = None,
    tracker: Any = None,
    skip_videos: bool = False,
    skip_plots: bool = False,
    eval_only: bool = False,
    bounds_min: Iterable[float] | None = None,
    bounds_max: Iterable[float] | None = None,
    grid_xyz: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Run Stage-2 feature dynamics training, periodic decoded eval, best.pth horizon eval, videos & plots."""
    out_path = Path(out_dir)
    ckpt_dir = out_path / "checkpoints"
    plots_dir = out_path / "plots"
    videos_dir = out_path / "eval" / "videos"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(device)
    use_cuda = torch.cuda.is_available() and dev.type == "cuda"
    use_compile = bool(_get_cfg(cfg, ("compile",), default=True)) and use_cuda and hasattr(torch, "compile")
    use_bf16 = bool(_get_cfg(cfg, ("bf16",), default=True)) and use_cuda

    if geo_model is not None:
        geo_model = geo_model.to(dev).eval()
        geo_model.requires_grad_(False)
        geo_exec = torch.compile(geo_model) if use_compile else geo_model
    else:
        geo_exec = None

    raw_feat = raw_feat.to(dev)
    feat_exec = torch.compile(raw_feat) if use_compile else raw_feat

    C = int(getattr(raw_feat, "C", base + int(_get_cfg(cfg, ("feat_k",), default=8))))
    T_slots = int(getattr(raw_feat, "T", int(_get_cfg(cfg, ("n_history",), default=8)) + 1))
    n_hist = T_slots - 1
    ar_values, ar_starts = resolve_ar_schedule(cfg)
    val_max_ar = int(_get_cfg(cfg, ("val_max_ar",), default=max(ar_values)))
    val_horizon = 1 + val_max_ar

    lr = float(_get_cfg(cfg, ("lr",), default=8e-5))
    min_lr = float(_get_cfg(cfg, ("min_lr",), default=1e-5))
    weight_decay = float(_get_cfg(cfg, ("weight_decay",), default=1e-4))
    n_epochs = int(_get_cfg(cfg, ("n_epochs",), default=86))
    iters = int(_get_cfg(cfg, ("iters_per_epoch",), ("iters",), default=500))
    warmup_epochs = float(_get_cfg(cfg, ("warmup_epochs",), default=0))
    lr_schedule = str(_get_cfg(cfg, ("lr_schedule",), default="const"))
    decode_interval = max(1, int(_get_cfg(cfg, ("decode_eval_interval",), default=5)))
    decode_chunk = int(_get_cfg(cfg, ("decode_cell_chunk",), default=32))
    beta_feat = float(_get_cfg(cfg, ("beta_feat",), default=1.0))
    object_alpha = float(_get_cfg(cfg, ("object_alpha",), default=20.0))
    infer_hist_noise = float(_get_cfg(cfg, ("infer_hist_noise",), default=0.1))
    future_cond = float(_get_cfg(cfg, ("future_slot_noise_cond",), default=1.0))
    future_geo = str(_get_cfg(cfg, ("future_geo",), default="pred"))
    rollout_renorm = str(_get_cfg(cfg, ("rollout_renorm",), default="off"))
    val_seed = int(_get_cfg(cfg, ("val_seed", "seed"), ("seed",), default=42))

    opt = torch.optim.AdamW(raw_feat.parameters(), lr=lr, weight_decay=weight_decay)
    sched = None
    if lr_schedule == "cosine":
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            make_cosine_lr_lambda(int(round(warmup_epochs * iters)), max(n_epochs * iters, 1), lr, min_lr),
        )
    elif lr_schedule != "const":
        raise ValueError(f"Unsupported lr_schedule={lr_schedule!r} (expected 'const' or 'cosine')")

    if init_backbone_ref is None:
        init_backbone_ref = capture_backbone_reference(raw_feat.state_dict(), base, C, T_slots)

    start_epoch = 0
    best_val_weighted = float("inf")
    best_epoch = -1
    global_step = 0
    ep0_geo_sanity: dict[str, float] | None = None

    if resume_path is not None:
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        raw_feat.load_state_dict(_strip_orig_mod(ck["model_state_dict"]))
        opt.load_state_dict(ck["optimizer_state_dict"])
        if sched is not None and ck.get("scheduler_state_dict") is not None:
            sched.load_state_dict(ck["scheduler_state_dict"])
        if ck.get("backbone_init") is not None:
            init_backbone_ref = ck["backbone_init"]
        start_epoch = int(ck["epoch"]) + 1
        best_val_weighted = float(ck.get("best_val_weighted", ck.get("best_val", float("inf"))))
        best_epoch = int(ck.get("best_epoch", -1))
        global_step = int(ck.get("global_step", start_epoch * iters))
        ep0_geo_sanity = ck.get("ep0_geo_sanity")

    if eval_only:
        if resume_path is None:
            raise ValueError("eval_only requires a resume checkpoint (latest.pth) to restore best_epoch/best_val")
        print(
            f"[train_dyn] eval-only: skipping epochs {start_epoch}..{n_epochs - 1}; "
            f"final eval on best.pth (best_epoch={best_epoch}, best_val_weighted={best_val_weighted:.5f})",
            flush=True,
        )
    epochs_completed = start_epoch
    loop_end = start_epoch if eval_only else n_epochs

    stats_mu = torch.as_tensor(np.asarray(stats_data["mu"], dtype=np.float32), dtype=torch.float32, device=dev)

    baselines = compute_static_baselines(
        ae=ae,
        loader=val_loader,
        occ_cache=occ_cache,
        pf=pf,
        stats_mu=stats_mu,
        n_hist=n_hist,
        horizon=val_horizon,
        base=base,
        object_alpha=object_alpha,
        beta_feat=beta_feat,
        device=dev,
        decode_cell_chunk=decode_chunk,
    )

    metrics_path = out_path / "metrics.jsonl"
    lr_log_path = out_path / "lr_history.jsonl"

    ck_args = {
        "n_history": n_hist,
        "dim": int(_get_cfg(cfg, ("dyn_width",), ("width",), default=56)),
        "action_emb_dim": int(_get_cfg(cfg, ("action_emb_dim",), default=128)),
        "n_time_blocks": int(_get_cfg(cfg, ("n_time_blocks",), default=2)),
        "n_levels": int(_get_cfg(cfg, ("n_levels",), default=3)),
        "film": bool(_get_cfg(cfg, ("film",), default=True)),
        "infer_hist_noise": infer_hist_noise,
        "latent_groups": [4, base - 4, C - base],
        "role": "feature",
        "run_name": run_name,
        "parent_ae_run": cfg.get("parent_ae_run"),
        "parent_ae_checkpoint": cfg.get("parent_ae_checkpoint"),
        "base_dyn_checkpoint": cfg.get("base_dyn_checkpoint"),
        "future_geo": future_geo,
        "rollout_renorm": rollout_renorm,
    }

    for epoch in range(start_epoch, loop_end):
        max_ar = max_ar_for_epoch(epoch, ar_values, ar_starts)
        train_loss, global_step, it_s = train_one_epoch(
            geo_exec=geo_exec,
            feat_exec=feat_exec,
            raw_feat=raw_feat,
            train_loader=train_loader,
            opt=opt,
            sched=sched,
            n_hist=n_hist,
            max_ar=max_ar,
            base=base,
            cfg=cfg,
            device=dev,
            global_step=global_step,
            tracker=tracker,
            lr_log_path=lr_log_path,
        )

        do_decode = (epoch % decode_interval == 0) or (epoch == n_epochs - 1)
        val_res = evaluate_rollout(
            geo_exec=geo_exec,
            feat_exec=raw_feat,
            ae=ae,
            loader=val_loader,
            occ_cache=occ_cache,
            pf=pf,
            stats_mu=stats_mu,
            n_hist=n_hist,
            horizon=val_horizon,
            base=base,
            object_alpha=object_alpha,
            beta_feat=beta_feat,
            infer_hist_noise=infer_hist_noise,
            future_slot_noise_cond=future_cond,
            future_geo=future_geo,
            rollout_renorm=rollout_renorm,
            val_seed=val_seed,
            device=dev,
            use_bf16=use_bf16,
            decode=do_decode,
            decode_cell_chunk=decode_chunk,
        )

        if geo_model is not None:
            verify_frozen_tensors(geo_model, geo_snapshot)
        cur_geo_sanity = val_res["geo_sanity"]
        if ep0_geo_sanity is None:
            ep0_geo_sanity = dict(cur_geo_sanity)
        else:
            for gkey, gval in cur_geo_sanity.items():
                ref_val = float(ep0_geo_sanity[gkey])
                if not (math.isnan(gval) and math.isnan(ref_val)):
                    if abs(float(gval) - ref_val) >= 1e-6:
                        raise RuntimeError(
                            f"Frozen geo sanity drift on {gkey}: epoch {epoch} = {gval} vs ep0 = {ref_val}"
                        )

        train_eval_res = None
        if do_decode and train_eval_loader is not None:
            train_eval_res = evaluate_rollout(
                geo_exec=geo_exec,
                feat_exec=raw_feat,
                ae=ae,
                loader=train_eval_loader,
                occ_cache=occ_cache,
                pf=pf,
                stats_mu=stats_mu,
                n_hist=n_hist,
                horizon=val_horizon,
                base=base,
                object_alpha=object_alpha,
                beta_feat=beta_feat,
                infer_hist_noise=infer_hist_noise,
                future_slot_noise_cond=future_cond,
                future_geo=future_geo,
                rollout_renorm=rollout_renorm,
                val_seed=val_seed,
                device=dev,
                use_bf16=use_bf16,
                decode=True,
                decode_cell_chunk=decode_chunk,
            )

        drift = compute_backbone_drift(raw_feat, init_backbone_ref, base, C, T_slots)
        cur_lr = float(opt.param_groups[0]["lr"])
        wandb_payload, rec = _format_epoch_payload(
            epoch=epoch,
            global_step=global_step,
            train_loss=train_loss,
            max_ar=max_ar,
            lr=cur_lr,
            backbone_drift=drift,
            val_res=val_res,
            baselines=baselines,
            train_eval_res=train_eval_res,
            decoded_this_epoch=do_decode,
        )
        rec["iters_per_s"] = float(it_s)
        if torch.cuda.is_available() and use_cuda:
            rec["gpu_mem_gb"] = float(torch.cuda.max_memory_allocated() / 2**30)

        with open(metrics_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

        if tracker is not None and hasattr(tracker, "log_dyn_epoch"):
            tracker.log_dyn_epoch(epoch, wandb_payload)

        vm = val_res["mean"]
        pm = baselines["persist"]["mean"]
        msg = (
            f"[ep {epoch}] ar {max_ar} train {train_loss:.5f} "
            f"val_w {vm['feat_weighted']:.5f} moving {vm['latent_mse/moving']:.5f} "
            f"(persist {pm['latent_mse/moving']:.5f}) obj {vm['latent_mse/object']:.5f} "
            f"drift {drift:.4f}"
        )
        if do_decode:
            msg += f" cos_c_mov {vm['cos_centred/moving']:.3f}"
        print(f"{msg} {it_s:.2f} it/s", flush=True)

        cur_val_weighted = float(vm["feat_weighted"])
        is_best = cur_val_weighted < best_val_weighted
        if is_best:
            best_val_weighted = cur_val_weighted
            best_epoch = int(epoch)

        ck = {
            "model_state_dict": raw_feat.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "scheduler_state_dict": sched.state_dict() if sched is not None else None,
            "epoch": int(epoch),
            "global_step": int(global_step),
            "best_val_weighted": float(best_val_weighted),
            "best_val": float(best_val_weighted),
            "best_epoch": int(best_epoch),
            "ep0_geo_sanity": ep0_geo_sanity,
            "action_mean": amean,
            "action_std": astd,
            "backbone_init": init_backbone_ref,
            "args": ck_args,
        }
        save_checkpoint_atomic(ck, ckpt_dir / "latest.pth")
        if is_best:
            save_checkpoint_atomic(ck, ckpt_dir / "best.pth")
        epochs_completed = epoch + 1

    # Reload best.pth for final horizon profile + oracle_geo upper bound + qualitative PCA rollout videos
    best_path = ckpt_dir / "best.pth"
    if best_path.exists():
        best_ck = torch.load(best_path, map_location="cpu", weights_only=False)
        raw_feat.load_state_dict(_strip_orig_mod(best_ck["model_state_dict"]))
    raw_feat.eval()

    best_pred_res = evaluate_rollout(
        geo_exec=geo_exec,
        feat_exec=raw_feat,
        ae=ae,
        loader=val_loader,
        occ_cache=occ_cache,
        pf=pf,
        stats_mu=stats_mu,
        n_hist=n_hist,
        horizon=val_horizon,
        base=base,
        object_alpha=object_alpha,
        beta_feat=beta_feat,
        infer_hist_noise=infer_hist_noise,
        future_slot_noise_cond=future_cond,
        future_geo=future_geo,
        rollout_renorm=rollout_renorm,
        val_seed=val_seed,
        device=dev,
        use_bf16=use_bf16,
        decode=True,
        decode_cell_chunk=decode_chunk,
    )
    oracle_geo_res = evaluate_rollout(
        geo_exec=geo_exec,
        feat_exec=raw_feat,
        ae=ae,
        loader=val_loader,
        occ_cache=occ_cache,
        pf=pf,
        stats_mu=stats_mu,
        n_hist=n_hist,
        horizon=val_horizon,
        base=base,
        object_alpha=object_alpha,
        beta_feat=beta_feat,
        infer_hist_noise=infer_hist_noise,
        future_slot_noise_cond=future_cond,
        future_geo="gt",
        rollout_renorm=rollout_renorm,
        val_seed=val_seed,
        device=dev,
        use_bf16=use_bf16,
        decode=True,
        decode_cell_chunk=decode_chunk,
    )

    horizon_val = _build_horizon_val_payload(
        cfg=cfg,
        best_epoch=best_epoch,
        best_val_weighted=best_val_weighted,
        pred_res=best_pred_res,
        oracle_res=oracle_geo_res,
        baselines=baselines,
    )
    horizon_val["epochs_completed"] = int(epochs_completed)
    horizon_val["n_epochs_planned"] = int(n_epochs)
    horizon_val["eval_only"] = bool(eval_only)
    horizon_json_path = atomic_write_json(out_path / "horizon_val.json", horizon_val)

    video_paths: list[Path] = []
    videos_enabled = bool(_get_cfg(cfg, ("videos", "enabled"), default=True))
    if not skip_videos and videos_enabled and ae is not None and pf is not None:
        global eval_dyn_videos
        if eval_dyn_videos is None:
            import eval_dyn_videos as _eval_dyn_videos

            eval_dyn_videos = _eval_dyn_videos
        video_paths = eval_dyn_videos.render_representative_videos(
            geo_exec=geo_exec,
            feat_exec=raw_feat,
            ae=ae,
            val_loader=val_loader,
            occ_cache=occ_cache,
            pf=pf,
            stats_data=stats_data,
            cfg=cfg,
            n_hist=n_hist,
            horizon=val_horizon,
            base=base,
            out_dir=videos_dir,
            device=dev,
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            grid_xyz=grid_xyz,
        )

    overview_png: Path | None = None
    horizon_png: Path | None = None
    if not skip_plots:
        global plot_dyn
        if plot_dyn is None:
            import plot_dyn as _plot_dyn

            plot_dyn = _plot_dyn
        plot_out = plot_dyn.generate_all_plots(out_path, cfg=cfg)
        overview_png = plot_out.get("training_overview")
        horizon_png = plot_out.get("horizon_profile")

    summary_metrics = _build_final_summary(cfg, best_epoch, best_val_weighted, horizon_val, baselines)
    summary_metrics["epochs_completed"] = int(epochs_completed)
    summary_metrics["n_epochs_planned"] = int(n_epochs)
    if tracker is not None and hasattr(tracker, "log_dyn_final"):
        tracker.log_dyn_final(
            horizon_val=horizon_val,
            horizon_png=horizon_png,
            overview_png=overview_png,
            video_paths=video_paths,
            summary_metrics=summary_metrics,
        )

    return {
        "best_val_weighted": float(best_val_weighted),
        "best_epoch": int(best_epoch),
        "horizon_val_path": horizon_json_path,
        "horizon_val": horizon_val,
        "overview_png": overview_png,
        "horizon_png": horizon_png,
        "video_paths": video_paths,
    }


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def _decode_scalar_str(val: Any) -> str:
    if hasattr(val, "item"):
        val = val.item()
    if isinstance(val, bytes):
        return val.decode("utf-8")
    return str(val)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage-2 Feature Dynamics from YAML config")
    parser.add_argument("--config", required=True, help="Path to Stage-2 experiment YAML config")
    parser.add_argument("--set", action="append", nargs="+", default=None, metavar="KEY=VAL", help="Config override key=value")
    parser.add_argument("--data-root", default=None, help="Dataset root (defaults to $DATA)")
    parser.add_argument("--features-root", default=None, help="Precomputed features root (defaults to $FEAT)")
    parser.add_argument("--base-ckpt-root", default=None, help="Base checkpoints root (defaults to $BASE_CKPT)")
    parser.add_argument("--exp-root", default=None, help="Experiment scratch root (defaults to $EXP_ROOT)")
    parser.add_argument("--lat-root", default=None, help="Exported latents root (defaults to $LAT)")
    parser.add_argument("--latent-dir", default=None, help="Override train latent directory")
    parser.add_argument("--val-latent-dir", default=None, help="Override val latent directory")
    parser.add_argument("--parent-ae-ckpt", default=None, help="Override parent Stage-1 AE checkpoint path")
    parser.add_argument("--geo-model", default=None, help="Override frozen base geo/col dynamics checkpoint")
    parser.add_argument("--stats-path", default=None, help="Override path to stats.npz")
    parser.add_argument("--out-dir", default=None, help="Override run output directory")
    parser.add_argument("--resume", default=None, help="Path to Stage-2 checkpoint to resume from")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging")
    parser.add_argument("--skip-videos", action="store_true", help="Skip final qualitative PCA rollout videos")
    parser.add_argument("--skip-plots", action="store_true", help="Skip post-training matplotlib figures")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="With --resume: skip remaining epochs and run only the final best.pth eval/videos/plots (early stop)",
    )
    args = parser.parse_args()
    if args.eval_only and not args.resume:
        parser.error("--eval-only requires --resume <run_dir>/checkpoints/latest.pth")

    global config_utils, wandb_utils
    if config_utils is None:
        import config_utils as _config_utils

        config_utils = _config_utils
    if wandb_utils is None:
        import wandb_utils as _wandb_utils

        wandb_utils = _wandb_utils

    from datasets.latent_seq import LatentSeqDataset
    from datasets.point_features import PointFeatures
    from models.build import load_vae
    from tasks import TASKS

    overrides = config_utils._flatten_overrides(args.set)
    cfg = config_utils.load_config(args.config, overrides=overrides)

    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    task_name = str(cfg.get("task", "droid_cup_bowl"))
    T_ = TASKS[task_name]
    feature_model = str(cfg.get("feature_model", "vino"))
    feature_zoom = int(cfg.get("feature_zoom", 7))
    feat_k = int(cfg.get("feat_k", 8))

    features_root = args.features_root or os.environ.get("FEAT") or _get_cfg(cfg, ("paths", "features_root"))
    base_ckpt_root = args.base_ckpt_root or os.environ.get("BASE_CKPT") or _get_cfg(cfg, ("paths", "base_ckpt_root"))
    exp_root = args.exp_root or os.environ.get("EXP_ROOT") or _get_cfg(cfg, ("paths", "exp_root"))
    lat_root = args.lat_root or os.environ.get("LAT") or _get_cfg(cfg, ("paths", "lat_root")) or (
        str(Path(exp_root) / "latents") if exp_root else None
    )

    if not features_root:
        raise ValueError("Features root missing: pass --features-root or set FEAT")
    if not base_ckpt_root:
        raise ValueError("Base checkpoint root missing: pass --base-ckpt-root or set BASE_CKPT")

    run_name = config_utils.build_run_name(cfg)
    parent_ae_run = config_utils.resolve_parent_ae_run_name(cfg)

    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
    elif exp_root is not None:
        out_dir = Path(exp_root) / config_utils.relative_experiment_dir(cfg, run_name=run_name)
    else:
        raise ValueError("Output directory missing: pass --out-dir or --exp-root (or set EXP_ROOT)")

    if args.stats_path is not None:
        stats_path = Path(args.stats_path)
    elif exp_root is not None:
        stats_path = Path(exp_root) / config_utils.relative_stats_dir(cfg) / "stats.npz"
    else:
        raise ValueError("Stats path missing: pass --stats-path or --exp-root (or set EXP_ROOT)")

    if args.latent_dir is not None:
        train_lat_dir = Path(args.latent_dir)
    elif lat_root is not None:
        train_lat_dir = Path(lat_root) / parent_ae_run / "train"
    else:
        raise ValueError("Train latent dir missing: pass --latent-dir, --lat-root, or set LAT/EXP_ROOT")

    if args.val_latent_dir is not None:
        val_lat_dir = Path(args.val_latent_dir)
    elif lat_root is not None:
        val_lat_dir = Path(lat_root) / parent_ae_run / "val"
    else:
        raise ValueError("Val latent dir missing: pass --val-latent-dir, --lat-root, or set LAT/EXP_ROOT")

    parent_ae_ckpt = (
        Path(args.parent_ae_ckpt)
        if args.parent_ae_ckpt
        else config_utils.resolve_parent_ae_ckpt_path(cfg, exp_root=exp_root, base_ckpt_root=base_ckpt_root)
    )
    geo_ckpt_path = (
        Path(args.geo_model)
        if args.geo_model
        else config_utils.resolve_base_dyn_ckpt_path(cfg, base_ckpt_root=base_ckpt_root)
    )

    stats_npz = np.load(stats_path, allow_pickle=False)
    stats_model = _decode_scalar_str(stats_npz["feature_model"])
    stats_zoom = int(stats_npz["feature_zoom"])
    if stats_model != feature_model or stats_zoom != feature_zoom:
        raise ValueError(
            f"{stats_path} is for {stats_model} zoom {stats_zoom}, expected {feature_model} zoom {feature_zoom}"
        )

    geo_model, amean, astd, geo_sd, geo_args = load_frozen_geo_model(geo_ckpt_path, device)
    geo_snapshot = {k: v.detach().clone() for k, v in geo_model.state_dict().items()}

    ae_ck = torch.load(parent_ae_ckpt, map_location="cpu", weights_only=False)
    ae = load_vae(ae_ck, device).eval()
    ae.requires_grad_(False)
    if int(getattr(ae, "latent_feat", 0)) != feat_k:
        raise ValueError(f"Parent AE {parent_ae_ckpt} has latent_feat={getattr(ae, 'latent_feat', 0)}, expected {feat_k}")

    lo = [float(x) for x in (cfg.get("x_range", T_["x_range"])[0], cfg.get("y_range", T_["y_range"])[0], cfg.get("z_range", T_["z_range"])[0])]
    hi = [float(x) for x in (cfg.get("x_range", T_["x_range"])[1], cfg.get("y_range", T_["y_range"])[1], cfg.get("z_range", T_["z_range"])[1])]
    grid_xyz = tuple(int(v) for v in cfg.get("grid", T_["grid"]))
    pf = PointFeatures(features_root, feature_model, feature_zoom, lo, hi, grid_xyz)

    n_hist = int(cfg.get("n_history", geo_model.T - 1))
    if geo_model.T - 1 != n_hist:
        raise ValueError(f"Frozen geo model {geo_ckpt_path} uses n_history={geo_model.T - 1}, expected {n_hist}")

    ar_values, _ = resolve_ar_schedule(cfg)
    val_max_ar = int(cfg.get("val_max_ar", max(ar_values)))
    max_horizon = 1 + max(val_max_ar, max(ar_values))
    seq_len = n_hist + max_horizon

    train_ds = LatentSeqDataset(train_lat_dir, seq_len, action_mean=amean, action_std=astd, return_meta=True)
    val_ds = LatentSeqDataset(val_lat_dir, seq_len, action_mean=amean, action_std=astd, return_meta=True)

    groups = train_ds.latent_groups
    base = int(groups[0] + groups[1])
    C = sum(int(g) for g in groups)
    if int(groups[2]) != feat_k or base != int(geo_model.C) or val_ds.latent_groups != groups:
        raise ValueError(
            f"Latent groups {groups} / {val_ds.latent_groups} incompatible with geo C={geo_model.C}, feat_k={feat_k}"
        )

    val_windows = int(cfg.get("val_windows", 160))
    train_eval_windows = int(cfg.get("train_eval_windows", 64))
    val_idx = select_val_indices(val_ds, val_windows)
    train_eval_idx = select_train_eval_indices(train_ds, train_eval_windows)

    batch_size = int(cfg.get("batch_size", 4))
    val_batch_size = int(cfg.get("val_batch_size", batch_size))
    num_workers = int(cfg.get("num_workers", 6))
    pin_memory = bool(cfg.get("pin_memory", device == "cuda")) and (device == "cuda")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        Subset(val_ds, val_idx),
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    train_eval_loader = DataLoader(
        Subset(train_ds, train_eval_idx),
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    print(
        f"[train_dyn] preloading GT feat_occ cache for {len(val_idx)} val + {len(train_eval_idx)} train_eval windows...",
        flush=True,
    )
    occ_cache = build_occ_cache(
        pf,
        [(val_ds, val_idx), (train_ds, train_eval_idx)],
        n_hist=n_hist,
        horizon=1 + val_max_ar,
    )
    print(f"[train_dyn] cached {len(occ_cache)} frame masks", flush=True)

    raw_feat = build_dynamics_model(C, train_ds.action_dim, n_hist, cfg=cfg)
    init_mode = str(cfg.get("init_mode", "init_expand"))
    if init_mode == "init_expand" and not args.resume:
        c_old = int(geo_sd["out.weight"].shape[0])
        if c_old != base:
            raise ValueError(f"Frozen geo model has {c_old} channels, expected base={base}")
        expanded, loaded, skipped = expand_state(geo_sd, raw_feat.state_dict(), c_old, C, raw_feat.T)
        if skipped:
            raise RuntimeError(f"--init-expand skipped tensors: {skipped}")
        raw_feat.load_state_dict(expanded)
        print(f"[train_dyn] init_expand: copied {len(loaded)} tensors ({c_old} -> {C} ch)", flush=True)
    elif init_mode not in ("init_expand", "scratch"):
        raise ValueError(f"Unsupported init_mode={init_mode!r} (expected 'init_expand' or 'scratch')")

    init_backbone_ref = capture_backbone_reference(raw_feat.state_dict(), base, C, raw_feat.T)

    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_cfg = copy.deepcopy(cfg)
    resolved_cfg["parent_ae_run"] = parent_ae_run
    resolved_cfg["resolved_paths"] = {
        "train_latent_dir": str(train_lat_dir),
        "val_latent_dir": str(val_lat_dir),
        "parent_ae_ckpt": str(parent_ae_ckpt),
        "base_dyn_ckpt": str(geo_ckpt_path),
        "stats_path": str(stats_path),
        "out_dir": str(out_dir),
    }

    tracker = wandb_utils.WandbTracker(
        cfg=resolved_cfg,
        run_name=run_name,
        out_dir=out_dir,
        resolved_config=resolved_cfg,
        enabled=not args.no_wandb,
    )
    try:
        if tracker.enabled and bool(cfg.get("wandb", {}).get("setup_workspace", False)):
            meta = wandb_utils._resolve_wandb_metadata(resolved_cfg)
            ws_name = cfg.get("wandb", {}).get("workspace_name", "Dynamics Feature Fusion")
            wandb_utils.setup_dyn_workspace_view(
                meta["entity"],
                meta["project"],
                workspace_name=ws_name,
                group=meta.get("group"),
            )

        ginfo = config_utils.git_info(REPO_ROOT)
        provenance = {
            "run_name": run_name,
            "parent_ae_run": parent_ae_run,
            "parent_ae_checkpoint": str(parent_ae_ckpt),
            "base_dyn_checkpoint": str(geo_ckpt_path),
            "config_source": str(args.config),
            "git_sha": ginfo.get("sha"),
            "git_branch": ginfo.get("branch"),
            "git_dirty": ginfo.get("dirty"),
            "wandb_run_id": tracker.run_id,
            "wandb_url": tracker.run_url,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        if args.eval_only and (out_dir / "config.yaml").exists():
            # Keep the training run's provenance (git sha, timestamp); eval-only reuses the same run dir.
            print("[train_dyn] eval-only: keeping existing config.yaml", flush=True)
        else:
            config_utils.save_resolved_config(resolved_cfg, out_dir / "config.yaml", provenance=provenance)

        run_training(
            cfg=resolved_cfg,
            run_name=run_name,
            out_dir=out_dir,
            geo_model=geo_model,
            geo_snapshot=geo_snapshot,
            raw_feat=raw_feat,
            ae=ae,
            train_loader=train_loader,
            val_loader=val_loader,
            train_eval_loader=train_eval_loader,
            occ_cache=occ_cache,
            pf=pf,
            stats_data=stats_npz,
            amean=amean,
            astd=astd,
            base=base,
            device=device,
            init_backbone_ref=init_backbone_ref,
            resume_path=args.resume,
            tracker=tracker,
            skip_videos=args.skip_videos,
            skip_plots=args.skip_plots,
            eval_only=args.eval_only,
            bounds_min=lo,
            bounds_max=hi,
            grid_xyz=grid_xyz,
        )
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
