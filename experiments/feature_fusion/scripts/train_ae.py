"""Stage-1 Feature Autoencoder training script (config-driven, voxel-weighted, PCA-matched)."""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from models.feature_branch import centred_target, feature_loss  # noqa: E402

try:
    from . import config_utils, pca_eval, plot_ae, wandb_utils
except ImportError:
    try:
        import config_utils
    except ImportError:
        config_utils = None
    try:
        import pca_eval
    except ImportError:
        pca_eval = None
    try:
        import plot_ae
    except ImportError:
        plot_ae = None
    try:
        import wandb_utils
    except ImportError:
        wandb_utils = None

NEW = ("feature_branch.", "feature_decoder.")


class FeatureFrames(Dataset):
    """Per-frame (cell_idx, cell_feat) dataset backed by PointFeatures."""

    def __init__(self, pf: Any, episodes: list[int], stride: int = 1) -> None:
        self.pf = pf
        self.items: list[tuple[int, int]] = []
        for ep in episodes:
            T, _ = pf.episode_info(ep)
            self.items.extend((ep, t) for t in range(0, T, stride))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        ep, t = self.items[i]
        idx, feat, _ = self.pf.frame(ep, t)
        return torch.from_numpy(idx.astype(np.int64)), torch.from_numpy(feat)


def collate_feature_frames(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Collate variable-length per-frame cell indices and features into flat batch tensors."""
    b = torch.cat([torch.full((len(i),), j, dtype=torch.long) for j, (i, _) in enumerate(batch)])
    return b, torch.cat([i for i, _ in batch]), torch.cat([f for _, f in batch]), len(batch)


def _get_cfg(cfg: dict[str, Any], *paths: tuple[str, ...], default: Any = None) -> Any:
    """Read the first present value across candidate nested key paths in cfg."""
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


def _cfg_beta_feat(cfg: dict[str, Any]) -> float:
    return float(
        _get_cfg(
            cfg,
            ("loss", "beta_feat"),
            ("loss", "beta"),
            ("train", "beta_feat"),
            ("ae", "beta_feat"),
            ("ae", "beta"),
            ("beta_feat",),
            default=1.0,
        )
    )


def _cfg_noise(cfg: dict[str, Any]) -> float:
    return float(
        _get_cfg(
            cfg,
            ("train", "noise"),
            ("train", "latent_noise"),
            ("ae", "noise"),
            ("noise",),
            default=0.03,
        )
    )


def _cfg_latent_norm(cfg: dict[str, Any]) -> str:
    return str(
        _get_cfg(
            cfg,
            ("ae", "latent_norm"),
            ("model", "latent_norm"),
            ("train", "latent_norm"),
            ("latent_norm",),
            default="unit",
        )
    )


def _cfg_target_centering(cfg: dict[str, Any]) -> str:
    return str(
        _get_cfg(
            cfg,
            ("ae", "target_centring"),
            ("target_centring",),
            ("ae", "target_centering"),
            ("ae", "centering"),
            ("loss", "target_centring"),
            ("loss", "target_centering"),
            ("train", "target_centring"),
            ("train", "target_centering"),
            ("target_centering",),
            default="centered",
        )
    )


def _cfg_grad_clip(cfg: dict[str, Any]) -> float:
    return float(_get_cfg(cfg, ("train", "grad_clip"), ("grad_clip",), default=1.0))


def _cfg_lr_log_interval(cfg: dict[str, Any]) -> int:
    return int(
        _get_cfg(
            cfg,
            ("wandb", "lr_log_interval"),
            ("train", "lr_log_interval"),
            ("lr_log_interval",),
            default=10,
        )
    )


def _cfg_fixed_empty(cfg: dict[str, Any]) -> bool:
    return bool(
        _get_cfg(
            cfg,
            ("ae", "fixed_empty"),
            ("model", "fixed_empty"),
            ("feature", "fixed_empty"),
            ("fixed_empty",),
            default=True,
        )
    )


def _cfg_pca_ks(cfg: dict[str, Any]) -> list[int]:
    ks = _get_cfg(cfg, ("pca", "ks"), ("eval", "pca_ks"), ("pca_ks",), default=[1, 2, 4, 8, 16, 32, 64, 128])
    return [int(k) for k in ks]


def _call_adapted(fn: Any, candidate_kwargs: dict[str, Any], fallback_args: tuple[Any, ...]) -> Any:
    """Invoke fn matching its signature while supporting *args/**kwargs mocks."""
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for p in params.values()):
        return fn(*fallback_args)
    kwargs = {name: candidate_kwargs[name] for name in params if name in candidate_kwargs}
    return fn(**kwargs)


def unit_group(x: torch.Tensor) -> torch.Tensor:
    """Normalize one latent channel group to unit L2 length per cell."""
    return x / (torch.norm(x, dim=1, keepdim=True) + 1e-8)


def make_lr_lambda(warmup_steps: int, total_steps: int, lr: float, min_lr: float):
    """Build LambdaLR multiplier function for linear warmup followed by cosine decay."""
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


def forward_feature_ae(
    model: torch.nn.Module,
    cb: torch.Tensor,
    ci: torch.Tensor,
    cf: torch.Tensor,
    B: int,
    noise: float,
    latent_norm: str = "unit",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run feature encoder -> optional unit normalization + noise -> feature decoder, returning (g_hat, g)."""
    fz = model.encode_features((cb, ci, cf), B)
    if latent_norm == "unit":
        fz = unit_group(fz)
    elif latent_norm != "unnorm":
        raise ValueError(f"Unsupported latent_norm={latent_norm!r} (expected 'unit' or 'unnorm')")
    if noise > 0:
        sigma = torch.rand(1, device=fz.device).item() * float(noise)
        fz = fz + torch.randn_like(fz) * sigma
    g_hat = model.feature_decoder(fz, cb, ci)
    mu = model.feat_mu.to(device=cf.device, dtype=torch.float32)
    return g_hat, centred_target(cf, mu)


def train_one_epoch(
    model: torch.nn.Module,
    train_loader: Any,
    opt: torch.optim.Optimizer,
    sched: Any,
    params: list[torch.nn.Parameter],
    stats_mu: Any,
    cfg: dict[str, Any],
    device: str | torch.device,
    global_step: int = 0,
    tracker: Any = None,
    lr_log_path: str | Path | None = None,
) -> tuple[dict[str, Any], int]:
    """Train one epoch with voxel-weighted metrics and periodic step/lr logging."""
    model.train()
    beta_feat = _cfg_beta_feat(cfg)
    noise = _cfg_noise(cfg)
    latent_norm = _cfg_latent_norm(cfg)
    centering = _cfg_target_centering(cfg)
    grad_clip = _cfg_grad_clip(cfg)
    lr_log_interval = _cfg_lr_log_interval(cfg)

    if centering == "raw":
        mu = torch.zeros_like(torch.as_tensor(stats_mu, device=device, dtype=torch.float32))
    elif hasattr(model, "feat_mu"):
        mu = model.feat_mu.to(device=device, dtype=torch.float32)
    else:
        mu = torch.as_tensor(stats_mu, device=device, dtype=torch.float32)

    lr_fh = None
    if lr_log_path is not None:
        lr_p = Path(lr_log_path)
        lr_p.parent.mkdir(parents=True, exist_ok=True)
        lr_fh = open(lr_p, "a")

    sums = {"loss": 0.0, "cos_centred": 0.0, "squared_error": 0.0, "cos": 0.0}
    n = 0
    nb = 0
    t0 = time.time()
    try:
        for cb, ci, cf, B in train_loader:
            cb = cb.to(device, non_blocking=True)
            ci = ci.to(device, non_blocking=True)
            cf = cf.to(device, non_blocking=True).float()

            g_hat, g = forward_feature_ae(model, cb, ci, cf, int(B), noise, latent_norm=latent_norm)
            loss, cosc, sq = feature_loss(g_hat, g, beta_feat)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
            current_lr = float(opt.param_groups[0]["lr"])
            opt.step()
            if sched is not None:
                sched.step()

            if lr_log_interval > 0 and (global_step == 0 or global_step % lr_log_interval == 0):
                if tracker is not None:
                    tracker.log_lr(global_step, current_lr)
                if lr_fh is not None:
                    lr_fh.write(json.dumps({"global_step": int(global_step), "lr": current_lr}) + "\n")

            m = int(g.shape[0])
            sums["loss"] += float(loss.detach()) * m
            sums["cos_centred"] += float(cosc) * m
            sums["squared_error"] += float(sq) * m
            t = F.normalize(cf, dim=-1, eps=1e-6)
            t_hat = F.normalize(g_hat.detach().float() + mu, dim=-1, eps=1e-6)
            sums["cos"] += float((t_hat * t).sum())
            n += m
            nb += 1
            global_step += 1
    finally:
        if lr_fh is not None:
            lr_fh.close()

    dt = max(time.time() - t0, 1e-6)
    train_metrics = {
        "loss": sums["loss"] / max(n, 1),
        "cos_centred": sums["cos_centred"] / max(n, 1),
        "squared_error": sums["squared_error"] / max(n, 1),
        "cos": sums["cos"] / max(n, 1),
        "cells": n,
        "iters_per_s": nb / dt,
    }
    return train_metrics, global_step


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if math.isnan(f) else f


def _flatten_val_eval(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize pca_eval.evaluate_ae_on_cache output into the flat val_metrics schema."""
    if "loss" in raw and "cos_centred" in raw and not isinstance(raw.get("all"), dict):
        return {
            "loss": float(raw["loss"]),
            "cos_centred": float(raw["cos_centred"]),
            "cos_centred_object": _opt_float(raw.get("cos_centred_object", raw.get("cos_centred/object"))),
            "cos_centred_gripper": _opt_float(raw.get("cos_centred_gripper", raw.get("cos_centred/gripper"))),
            "cos_centred_rest": _opt_float(raw.get("cos_centred_rest", raw.get("cos_centred/rest"))),
            "squared_error": float(raw["squared_error"]),
            "cos": float(raw["cos"]),
            "cos_mean_baseline": _opt_float(raw.get("cos_mean_baseline", raw.get("mean_baseline_cos"))),
            "voxel_counts": raw.get("voxel_counts", {}),
        }

    if isinstance(raw.get("metrics"), dict):
        splits = raw["metrics"]
    elif isinstance(raw.get("splits"), dict):
        splits = raw["splits"]
    else:
        splits = raw
    all_m = splits["all"]
    obj_m = splits.get("object", {})
    grip_m = splits.get("gripper", {})
    rest_m = splits.get("rest", {})

    voxel_counts = dict(raw.get("voxel_counts") or {})
    if not voxel_counts:
        for s in ("all", "object", "gripper", "rest"):
            if isinstance(splits.get(s), dict) and "voxel_count" in splits[s]:
                voxel_counts[s] = int(splits[s]["voxel_count"])

    mb = all_m.get("mean_baseline_cos", all_m.get("cos_mean_baseline", raw.get("mean_baseline_cos", raw.get("cos_mean_baseline"))))
    return {
        "loss": float(all_m["loss"]),
        "cos_centred": float(all_m["cos_centred"]),
        "cos_centred_object": _opt_float(obj_m.get("cos_centred")) if isinstance(obj_m, dict) else None,
        "cos_centred_gripper": _opt_float(grip_m.get("cos_centred")) if isinstance(grip_m, dict) else None,
        "cos_centred_rest": _opt_float(rest_m.get("cos_centred")) if isinstance(rest_m, dict) else None,
        "squared_error": float(all_m["squared_error"]),
        "cos": float(all_m["cos"]),
        "cos_mean_baseline": _opt_float(mb),
        "voxel_counts": voxel_counts,
    }


def validate_cached(
    model: torch.nn.Module,
    val_cache: Any,
    stats_mu: Any,
    cfg: dict[str, Any],
    device: str | torch.device,
) -> dict[str, Any]:
    """Delegate validation on the cached frames to pca_eval.evaluate_ae_on_cache and flatten."""
    global pca_eval
    if pca_eval is None:
        import pca_eval as _pca_eval
        pca_eval = _pca_eval

    beta_feat = _cfg_beta_feat(cfg)
    latent_norm = _cfg_latent_norm(cfg)
    centering = _cfg_target_centering(cfg)
    val_batch_size = int(_get_cfg(cfg, ("val_batch_size",), ("val", "batch_size"), default=8))
    raw = _call_adapted(
        pca_eval.evaluate_ae_on_cache,
        {
            "model": model,
            "val_cache": val_cache,
            "cache": val_cache,
            "stats_mu": stats_mu,
            "mu": stats_mu,
            "cfg": cfg,
            "config": cfg,
            "device": device,
            "beta": beta_feat,
            "beta_feat": beta_feat,
            "latent_norm": latent_norm,
            "batch_size": val_batch_size,
            "centering": centering,
            "target_centering": centering,
        },
        fallback_args=(model, val_cache, stats_mu, cfg, device),
    )
    return _flatten_val_eval(raw)


def save_checkpoint_atomic(ck: dict[str, Any], path: str | Path) -> None:
    """Atomically write a PyTorch checkpoint via a .tmp sibling file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    torch.save(ck, tmp)
    os.replace(tmp, target)


def verify_frozen_tensors(model: torch.nn.Module, frozen_snapshot: dict[str, torch.Tensor] | None) -> None:
    """Raise RuntimeError if any frozen parameter or buffer differs from frozen_snapshot."""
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


def _select_trainable_params(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    new_params = [p for n, p in model.named_parameters() if n.startswith(NEW)]
    if new_params:
        return new_params
    return [p for p in model.parameters() if p.requires_grad]


def run_training(
    cfg: dict[str, Any],
    run_name: str,
    out_dir: str | Path,
    model: torch.nn.Module,
    init_ck: dict[str, Any],
    train_loader: Any,
    val_cache: Any,
    stats_data: Any,
    device: str | torch.device,
    frozen_snapshot: dict[str, torch.Tensor] | None = None,
    resume_path: str | Path | None = None,
    tracker: Any = None,
    skip_pca: bool = False,
    skip_plots: bool = False,
) -> dict[str, Any]:
    """Run Stage-1 AE training loop, atomic best/latest checkpointing, PCA eval, and plotting."""
    out_path = Path(out_dir)
    ckpt_dir = out_path / "checkpoints"
    plots_dir = out_path / "plots"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    params = _select_trainable_params(model)
    lr = float(_get_cfg(cfg, ("train", "lr"), ("lr",), default=5e-4))
    min_lr = float(_get_cfg(cfg, ("train", "min_lr"), ("min_lr",), default=2e-5))
    weight_decay = float(_get_cfg(cfg, ("train", "weight_decay"), ("weight_decay",), default=1e-4))
    n_epochs = int(_get_cfg(cfg, ("train", "epochs"), ("train", "n_epochs"), ("n_epochs",), ("epochs",), default=50))
    iters_per_epoch = (
        len(train_loader)
        if hasattr(train_loader, "__len__")
        else int(_get_cfg(cfg, ("train", "iters"), ("train", "iters_per_epoch"), ("iters_per_epoch",), ("iters",), default=1000))
    )
    warmup_epochs = float(_get_cfg(cfg, ("train", "warmup_epochs"), ("train", "warmup"), ("warmup_epochs",), default=1))
    warmup_steps = int(round(warmup_epochs * iters_per_epoch))
    total_steps = max(n_epochs * iters_per_epoch, 1)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(warmup_steps, total_steps, lr, min_lr))

    start_epoch = 0
    best_val_loss = float("inf")
    best_epoch = -1
    global_step = 0
    fixed_empty = _cfg_fixed_empty(cfg)

    if resume_path is not None:
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        ck_feat = ck.get("args", {}).get("feat")
        if isinstance(ck_feat, dict) and bool(ck_feat.get("fixed_empty", False)) != fixed_empty:
            raise ValueError(
                f"Cannot resume {resume_path}: checkpoint fixed_empty={ck_feat.get('fixed_empty')} != {fixed_empty}"
            )
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        sched.load_state_dict(ck["scheduler_state_dict"])
        start_epoch = int(ck["epoch"]) + 1
        best_val_loss = float(ck.get("best_val_loss", float("inf")))
        best_epoch = int(ck.get("best_epoch", -1))
        global_step = int(ck.get("global_step", start_epoch * iters_per_epoch))

    stats_mu = stats_data["mu"]
    metrics_path = out_path / "metrics.jsonl"
    lr_log_path = out_path / "lr_history.jsonl"

    ck_args = dict(init_ck.get("args", {}))
    ck_args.setdefault("beta_feat", _cfg_beta_feat(cfg))
    ck_args.setdefault("frozen_base", True)
    ck_args["run_name"] = run_name

    for epoch in range(start_epoch, n_epochs):
        train_metrics, global_step = train_one_epoch(
            model,
            train_loader,
            opt,
            sched,
            params,
            stats_mu,
            cfg,
            device,
            global_step=global_step,
            tracker=tracker,
            lr_log_path=lr_log_path,
        )
        val_metrics = validate_cached(model, val_cache, stats_mu, cfg, device)
        verify_frozen_tensors(model, frozen_snapshot)

        rec = {
            "epoch": int(epoch),
            "lr": float(opt.param_groups[0]["lr"]),
            "global_step": int(global_step),
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        with open(metrics_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")

        if tracker is not None:
            tracker.log_epoch(epoch, train_metrics, val_metrics)

        print(
            f"[ep {epoch}] train {train_metrics['loss']:.4f} (cos_c {train_metrics['cos_centred']:.3f}) "
            f"val {val_metrics['loss']:.4f} (cos_c {val_metrics['cos_centred']:.3f}, cos {val_metrics['cos']:.3f}) "
            f"{train_metrics['iters_per_s']:.1f} it/s",
            flush=True,
        )

        is_best = float(val_metrics["loss"]) < best_val_loss
        if is_best:
            best_val_loss = float(val_metrics["loss"])
            best_epoch = int(epoch)

        ck = {
            "model_state_dict": model.state_dict(),
            "seed_head_state_dict": init_ck.get("seed_head_state_dict"),
            "new_head": init_ck.get("new_head"),
            "bg_bank_state_dict": init_ck.get("bg_bank_state_dict"),
            "optimizer_state_dict": opt.state_dict(),
            "scheduler_state_dict": sched.state_dict(),
            "epoch": int(epoch),
            "global_step": int(global_step),
            "best_val_loss": float(best_val_loss),
            "best_epoch": int(best_epoch),
            "pos_mean": init_ck.get("pos_mean"),
            "pos_std": init_ck.get("pos_std"),
            "args": ck_args,
        }
        save_checkpoint_atomic(ck, ckpt_dir / "latest.pth")
        if is_best:
            save_checkpoint_atomic(ck, ckpt_dir / "best.pth")

    best_path = ckpt_dir / "best.pth"
    if best_path.exists():
        best_ck = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ck["model_state_dict"])
    model.eval()

    pca_val: dict[str, Any] | None = None
    pca_json_path = out_path / "pca_val.json"
    if not skip_pca:
        global pca_eval
        if pca_eval is None:
            import pca_eval as _pca_eval
            pca_eval = _pca_eval
        ks = _cfg_pca_ks(cfg)
        beta_feat = _cfg_beta_feat(cfg)
        latent_norm = _cfg_latent_norm(cfg)
        centering = _cfg_target_centering(cfg)
        feat_k = int(_get_cfg(cfg, ("feature", "k"), ("ae", "k"), ("model", "feat_k"), ("feat_k",), default=8))
        if hasattr(pca_eval, "run_matched_pca_eval"):
            pca_val = pca_eval.run_matched_pca_eval(
                model=model,
                val_cache=val_cache,
                stats_data=stats_data,
                cfg=cfg,
                device=str(device),
                checkpoint=best_path if best_path.exists() else None,
                stats_path=ck_args.get("feature_stats"),
            )
        else:
            pca_val = _call_adapted(
                pca_eval.build_pca_val_report,
                {
                    "model": model,
                    "val_cache": val_cache,
                    "cache": val_cache,
                    "stats": stats_data,
                    "stats_data": stats_data,
                    "stats_mu": stats_mu,
                    "mu": stats_mu,
                    "cfg": cfg,
                    "config": cfg,
                    "device": device,
                    "ks": ks,
                    "pca_ks": ks,
                    "beta": beta_feat,
                    "beta_feat": beta_feat,
                    "latent_norm": latent_norm,
                    "centering": centering,
                    "target_centering": centering,
                    "ae_k": feat_k,
                    "k": feat_k,
                },
                fallback_args=(model, val_cache, stats_data, cfg, device),
            )
        _call_adapted(
            pca_eval.save_pca_val_report,
            {
                "report": pca_val,
                "pca_val": pca_val,
                "data": pca_val,
                "out_path": pca_json_path,
                "path": pca_json_path,
            },
            fallback_args=(pca_val, pca_json_path),
        )

    overview_png: Path | None = None
    pca_png: Path | None = None
    if not skip_plots:
        global plot_ae
        if plot_ae is None:
            import plot_ae as _plot_ae
            plot_ae = _plot_ae
        plot_res = _call_adapted(
            plot_ae.generate_all_plots,
            {
                "run_dir": out_path,
                "out_dir": out_path,
                "plots_dir": plots_dir,
                "metrics_path": metrics_path,
                "lr_log_path": lr_log_path,
                "lr_history_path": lr_log_path,
                "pca_val_path": pca_json_path,
                "pca_val": pca_val,
                "cfg": cfg,
                "config": cfg,
                "run_name": run_name,
            },
            fallback_args=(out_path,),
        )
        if isinstance(plot_res, dict):
            ov = plot_res.get("training_overview", plot_res.get("overview_png", plot_res.get("overview")))
            pv = plot_res.get("pca_vs_ae", plot_res.get("pca_png", plot_res.get("pca")))
            overview_png = Path(ov) if ov is not None else None
            pca_png = Path(pv) if pv is not None else None
        if overview_png is None and (plots_dir / "training_overview.png").exists():
            overview_png = plots_dir / "training_overview.png"
        if pca_png is None and (plots_dir / "pca_vs_ae.png").exists():
            pca_png = plots_dir / "pca_vs_ae.png"

    if tracker is not None:
        if pca_val is not None or overview_png is not None or pca_png is not None:
            tracker.log_pca_and_plots(pca_val, overview_png=overview_png, pca_png=pca_png)
        summary_data: dict[str, Any] = {"best_val_loss": float(best_val_loss)}
        if best_epoch >= 0:
            summary_data["best_epoch"] = int(best_epoch)
        tracker.summary(summary_data)

    return {
        "best_val_loss": float(best_val_loss),
        "pca_val": pca_val,
        "overview_png": overview_png,
        "pca_png": pca_png,
    }


def split_episodes(root: str | Path) -> dict[str, list[int]]:
    """Read train/val episode IDs from splits.json or episode_*.hdf5 filenames."""
    root_path = Path(root)
    if (root_path / "splits.json").exists():
        return {k: [int(e) for e in v] for k, v in json.loads((root_path / "splits.json").read_text()).items()}
    return {
        s: sorted(int(f.stem.split("_")[1]) for f in (root_path / s).glob("episode_*.hdf5"))
        for s in ("train", "val")
    }


def resolve_base_ckpt_path(base_ckpt_root: str | Path, base_ae_name: str) -> Path:
    """Locate frozen base AE checkpoint under base_ckpt_root."""
    direct = Path(base_ae_name)
    if direct.is_file():
        return direct
    root = Path(base_ckpt_root)
    candidates = [
        root / base_ae_name,
        root / base_ae_name / "run" / "checkpoints" / "latest.pth",
        root / base_ae_name / "run" / "checkpoints" / "best.pth",
        root / base_ae_name / "checkpoints" / "latest.pth",
        root / base_ae_name / "checkpoints" / "best.pth",
        root / base_ae_name / "latest.pth",
        root / base_ae_name / "best.pth",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Base checkpoint for {base_ae_name!r} not found under {root}; tried: {[str(c) for c in candidates]}"
    )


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
    parser = argparse.ArgumentParser(description="Train Stage-1 Feature AE from YAML config")
    parser.add_argument("--config", required=True, help="Path to experiment YAML config")
    parser.add_argument("--set", action="append", nargs="+", default=None, metavar="KEY=VAL", help="Config override key=value")
    parser.add_argument("--data-root", default=None, help="Dataset root (defaults to $DATA)")
    parser.add_argument("--features-root", default=None, help="Precomputed features root (defaults to $FEAT)")
    parser.add_argument("--base-ckpt-root", default=None, help="Base checkpoints root (defaults to $BASE_CKPT)")
    parser.add_argument("--exp-root", default=None, help="Experiment scratch root (defaults to $EXP_ROOT)")
    parser.add_argument("--stats-path", default=None, help="Override path to stats.npz")
    parser.add_argument("--out-dir", default=None, help="Override run output directory")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging")
    parser.add_argument("--skip-pca", action="store_true", help="Skip post-training PCA comparison")
    parser.add_argument("--skip-plots", action="store_true", help="Skip post-training matplotlib figures")
    args = parser.parse_args()

    global config_utils, pca_eval, wandb_utils
    if config_utils is None:
        import config_utils as _config_utils
        config_utils = _config_utils
    if pca_eval is None:
        import pca_eval as _pca_eval
        pca_eval = _pca_eval
    if wandb_utils is None:
        import wandb_utils as _wandb_utils
        wandb_utils = _wandb_utils

    from datasets.point_features import PointFeatures
    from models.build import make_vae
    from tasks import TASKS

    overrides = [x for g in (args.set or []) for x in (g if isinstance(g, list) else [g])]
    cfg = config_utils.load_config(args.config, overrides=overrides)

    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    task_node = cfg.get("task", {})
    task_name = task_node.get("name", "droid_cup_bowl") if isinstance(task_node, dict) else str(task_node)
    T_ = TASKS[task_name]
    dataset_name = (
        task_node.get("dataset", T_["datasets"][0])
        if isinstance(task_node, dict)
        else T_["datasets"][0]
    )

    feat_node = cfg.get("feature", cfg.get("features", {}))
    feature_model = str(feat_node.get("model", cfg.get("feature_model", "vino")))
    feature_zoom = int(feat_node.get("zoom", cfg.get("feature_zoom", 7)))
    feat_k = int(feat_node.get("k", _get_cfg(cfg, ("ae", "k"), ("model", "feat_k"), ("feat_k",), default=8)))
    feat_proj = int(feat_node.get("proj", _get_cfg(cfg, ("ae", "proj"), ("model", "feat_proj"), ("feat_proj",), default=64)))
    fixed_empty = _cfg_fixed_empty(cfg)
    centering = _cfg_target_centering(cfg)
    pca_ks = _cfg_pca_ks(cfg)

    data_root = args.data_root or os.environ.get("DATA") or _get_cfg(cfg, ("paths", "data_root"))
    features_root = args.features_root or os.environ.get("FEAT") or _get_cfg(cfg, ("paths", "features_root"))
    base_ckpt_root = args.base_ckpt_root or os.environ.get("BASE_CKPT") or _get_cfg(cfg, ("paths", "base_ckpt_root"))
    exp_root = args.exp_root or os.environ.get("EXP_ROOT") or _get_cfg(cfg, ("paths", "exp_root"))

    if not data_root:
        raise ValueError("Dataset root missing: pass --data-root or set DATA")
    if not features_root:
        raise ValueError("Features root missing: pass --features-root or set FEAT")
    if not base_ckpt_root:
        raise ValueError("Base checkpoint root missing: pass --base-ckpt-root or set BASE_CKPT")

    run_name = config_utils.build_run_name(cfg) if hasattr(config_utils, "build_run_name") else (
        f"ae__no_fusion__{task_name}__{feature_model}_zoom{feature_zoom}_k{feat_k}__seed{seed}"
    )

    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
    elif hasattr(config_utils, "relative_experiment_dir") and exp_root is not None:
        out_dir = Path(exp_root) / config_utils.relative_experiment_dir(cfg, run_name=run_name)
    elif exp_root is not None:
        fusion_node = cfg.get("fusion", {})
        fusion_name = fusion_node.get("mode", fusion_node.get("name", "no_fusion")) if isinstance(fusion_node, dict) else str(fusion_node)
        stage = str(cfg.get("stage", "ae"))
        out_dir = Path(exp_root) / "experiments" / task_name / fusion_name / stage / run_name
    else:
        raise ValueError("Output directory missing: pass --out-dir or --exp-root (or set EXP_ROOT)")

    if args.stats_path is not None:
        stats_path = Path(args.stats_path)
    elif hasattr(config_utils, "relative_stats_dir") and exp_root is not None:
        stats_path = Path(exp_root) / config_utils.relative_stats_dir(cfg) / "stats.npz"
    elif exp_root is not None:
        stats_path = Path(exp_root) / "stats" / task_name / f"{feature_model}_zoom{feature_zoom}" / "stats.npz"
    else:
        raise ValueError("Stats path missing: pass --stats-path or --exp-root (or set EXP_ROOT)")

    split_root = Path(data_root) / dataset_name
    if not split_root.exists():
        split_root = Path(data_root)
    splits = split_episodes(split_root)

    stats_npz = np.load(stats_path, allow_pickle=False)
    stats_model = _decode_scalar_str(stats_npz["feature_model"])
    stats_zoom = int(stats_npz["feature_zoom"])
    if stats_model != feature_model or stats_zoom != feature_zoom:
        raise ValueError(
            f"{stats_path} is for {stats_model} zoom {stats_zoom}, expected {feature_model} zoom {feature_zoom}"
        )
    if sorted(stats_npz["train_episodes"].tolist()) != sorted(splits["train"]):
        raise ValueError(f"{stats_path} train_episodes do not match {split_root} train split")
    if stats_npz["components"].shape[0] < max(pca_ks):
        raise ValueError(
            f"{stats_path} has {stats_npz['components'].shape[0]} PCA components, need >= {max(pca_ks)}"
        )

    lo = [T_["x_range"][0], T_["y_range"][0], T_["z_range"][0]]
    hi = [T_["x_range"][1], T_["y_range"][1], T_["z_range"][1]]
    pf = PointFeatures(features_root, feature_model, feature_zoom, lo, hi, T_["grid"])

    feat_cfg = {
        "dim": pf.dim,
        "k": feat_k,
        "proj": feat_proj,
        "model": feature_model,
        "zoom": feature_zoom,
        "fixed_empty": fixed_empty,
    }

    base_ae_name = str(
        _get_cfg(cfg, ("fusion", "base_ae"), ("ae", "base_ae"), ("base_ae",), default="ae_run_a")
    )
    if hasattr(config_utils, "resolve_base_ckpt_path"):
        init_from = Path(config_utils.resolve_base_ckpt_path(cfg, base_ckpt_root))
    else:
        init_from = resolve_base_ckpt_path(base_ckpt_root, base_ae_name)

    init_ck = torch.load(init_from, map_location="cpu", weights_only=False)
    model = make_vae(T_["grid"], T_["x_range"], T_["y_range"], T_["z_range"], feat=feat_cfg).to(device)
    missing, unexpected = model.load_state_dict(init_ck["model_state_dict"], strict=False)
    bad = [k for k in missing if not k.startswith(NEW + ("feat_mu",))]
    if bad or unexpected:
        raise RuntimeError(f"Base checkpoint {init_from} mismatch: missing={bad[:5]}, unexpected={unexpected[:5]}")

    if centering == "centered":
        model.feat_mu.copy_(torch.from_numpy(stats_npz["mu"]).to(device=device, dtype=model.feat_mu.dtype))
    elif centering == "raw":
        model.feat_mu.zero_()
    else:
        raise ValueError(f"Unsupported target centering={centering!r} (expected 'centered' or 'raw')")

    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith(NEW))
    frozen_snapshot = {
        k: v.detach().clone()
        for k, v in model.state_dict().items()
        if not k.startswith(NEW) and k != "feat_mu"
    }

    n_trainable = sum(p.numel() for p in _select_trainable_params(model))
    print(
        f"training {n_trainable:,} parameters; {len(frozen_snapshot)} tensors frozen; "
        f"D={pf.dim}, k={feat_k}, centering={centering}, latent_norm={_cfg_latent_norm(cfg)}",
        flush=True,
    )

    iters = int(_get_cfg(cfg, ("train", "iters"), ("train", "iters_per_epoch"), ("iters_per_epoch",), ("iters",), default=1000))
    batch_size = int(_get_cfg(cfg, ("train", "batch_size"), ("batch_size",), default=8))
    num_workers = int(_get_cfg(cfg, ("train", "num_workers"), ("num_workers",), default=8))
    pin_memory = bool(_get_cfg(cfg, ("pin_memory",), ("train", "pin_memory"), default=(device == "cuda"))) and (device == "cuda")
    val_stride = int(_get_cfg(cfg, ("val_stride",), ("val", "stride"), ("val", "val_stride"), ("train", "val_stride"), default=5))
    val_use_sor_filter = bool(_get_cfg(cfg, ("val_use_sor_filter",), ("val", "use_sor_filter"), default=True))

    train_ds = FeatureFrames(pf, splits["train"], stride=1)
    sampler = torch.utils.data.RandomSampler(train_ds, replacement=True, num_samples=iters * batch_size)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_feature_frames,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )

    val_cache = pca_eval.build_val_cache(
        pf=pf,
        val_data_dir=split_root / "val",
        val_episodes=splits["val"],
        val_stride=val_stride,
        bounds_min=lo,
        bounds_max=hi,
        grid_xyz=T_["grid"],
        use_sor_filter=val_use_sor_filter,
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    init_ck_meta = dict(init_ck)
    init_ck_meta["args"] = {
        **init_ck.get("args", {}),
        "grid": T_["grid"],
        "x_range": T_["x_range"],
        "y_range": T_["y_range"],
        "z_range": T_["z_range"],
        "feat": feat_cfg,
        "init_from": str(init_from),
        "beta_feat": _cfg_beta_feat(cfg),
        "frozen_base": True,
        "feature_stats": str(stats_path),
        "latent_norm": _cfg_latent_norm(cfg),
        "target_centering": centering,
    }

    tracker = wandb_utils.WandbTracker(
        cfg=cfg,
        run_name=run_name,
        out_dir=out_dir,
        resolved_config=cfg,
        enabled=not args.no_wandb,
    )
    try:
        if tracker.enabled and bool(cfg.get("wandb", {}).get("setup_workspace", False)):
            meta = wandb_utils._resolve_wandb_metadata(cfg)
            ws_name = cfg.get("wandb", {}).get("workspace_name", "AE Feature Fusion")
            wandb_utils.setup_workspace_view(meta["entity"], meta["project"], workspace_name=ws_name, stage=str(cfg.get("stage", "ae")), group=meta.get("group"))

        ginfo = config_utils.git_info(REPO_ROOT) if hasattr(config_utils, "git_info") else {"sha": _git_sha()}
        if hasattr(config_utils, "save_resolved_config"):
            from datetime import datetime, timezone

            provenance = {
                "run_name": run_name,
                "config_source": str(args.config),
                "git_sha": ginfo.get("sha"),
                "git_branch": ginfo.get("branch"),
                "git_dirty": ginfo.get("dirty"),
                "wandb_run_id": tracker.run_id,
                "wandb_url": tracker.run_url,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            config_utils.save_resolved_config(cfg, out_dir / "config.yaml", provenance=provenance)

        run_training(
            cfg=cfg,
            run_name=run_name,
            out_dir=out_dir,
            model=model,
            init_ck=init_ck_meta,
            train_loader=train_loader,
            val_cache=val_cache,
            stats_data=stats_npz,
            device=device,
            frozen_snapshot=frozen_snapshot,
            resume_path=args.resume,
            tracker=tracker,
            skip_pca=args.skip_pca,
            skip_plots=args.skip_plots,
        )
    finally:
        tracker.finish()


if __name__ == "__main__":
    main()
