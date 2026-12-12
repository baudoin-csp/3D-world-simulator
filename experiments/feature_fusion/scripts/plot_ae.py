"""Matplotlib reporting figures for Stage-1 Feature Autoencoder runs.

Generates:
1. ``plots/training_overview.png`` (2x3 overview of training/validation curves, LR, and run summary)
2. ``plots/pca_vs_ae.png`` (2x2 PCA k=1..128 vs. AE best.pth comparison across voxel splits)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(1, str(SCRIPTS_DIR))

SPLITS = ("all", "object", "gripper", "rest")
SPLIT_COLORS = {
    "all": "#1f77b4",
    "object": "#d62728",
    "gripper": "#2ca02c",
    "rest": "#7f7f7f",
}
SPLIT_LABELS = {
    "all": "all",
    "object": "object",
    "gripper": "gripper",
    "rest": "rest (arm U scene)",
}


def _get_first(row: dict[str, Any], *keys: str) -> float | None:
    for k in keys:
        if k in row and row[k] is not None:
            val = float(row[k])
            if not math.isnan(val):
                return val
    return None


def _extract_series(
    rows: Iterable[dict[str, Any]],
    x_keys: tuple[str, ...],
    y_keys: tuple[str, ...],
) -> tuple[list[float], list[float]]:
    xs: list[float] = []
    ys: list[float] = []
    for row in rows:
        x_val = _get_first(row, *x_keys)
        y_val = _get_first(row, *y_keys)
        if x_val is not None and y_val is not None:
            xs.append(x_val)
            ys.append(y_val)
    return xs, ys


def _find_best_epoch(metrics_rows: list[dict[str, Any]]) -> tuple[float | None, float | None, dict[str, Any] | None]:
    best_ep: float | None = None
    best_val: float | None = None
    best_row: dict[str, Any] | None = None
    for row in metrics_rows:
        ep = _get_first(row, "epoch")
        val = _get_first(row, "val/loss", "val_loss")
        if ep is not None and val is not None:
            if best_val is None or val < best_val:
                best_val = val
                best_ep = ep
                best_row = row
    return best_ep, best_val, best_row


def _mark_best_epoch(ax: Any, best_ep: float | None, xs: list[float], ys: list[float]) -> None:
    if best_ep is None:
        return
    ax.axvline(best_ep, color="0.45", linestyle=":", linewidth=1.1, alpha=0.85)
    for x, y in zip(xs, ys):
        if x == best_ep:
            ax.scatter([x], [y], color="black", marker="*", s=90, zorder=6)
            break


def _save_fig(fig: Any, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_training_overview(
    metrics_rows: list[dict[str, Any]],
    lr_rows: list[dict[str, Any]] | None,
    pca_val: dict[str, Any] | None,
    cfg: dict[str, Any] | None,
    out_path: str | Path,
) -> Path:
    """Create the 2x3 Stage-1 AE training overview figure and save to ``out_path``."""
    cfg = cfg or {}
    epoch_rows = [r for r in metrics_rows if "epoch" in r]
    if not epoch_rows:
        epoch_rows = list(metrics_rows)

    best_ep, best_val_loss, best_row = _find_best_epoch(epoch_rows)

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2), constrained_layout=True)

    # 1. loss
    ax = axes[0, 0]
    tx, ty = _extract_series(epoch_rows, ("epoch",), ("train/loss", "train_loss"))
    vx, vy = _extract_series(epoch_rows, ("epoch",), ("val/loss", "val_loss"))
    if tx:
        ax.plot(tx, ty, label="train/loss", color="#1f77b4", linestyle="--", linewidth=1.6)
    if vx:
        ax.plot(vx, vy, label="val/loss", color="#d62728", linewidth=2.0)
        _mark_best_epoch(ax, best_ep, vx, vy)
    ax.set_title("Loss (lower is better)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.grid(True, alpha=0.25)
    if tx or vx:
        ax.legend(fontsize=8.5, loc="best")

    # 2. cos_centred with object / gripper / rest splits
    ax = axes[0, 1]
    series_spec = [
        ("train/cos_centred", ("train/cos_centred", "train_cos_centred"), "#1f77b4", "--", 1.5),
        ("val/cos_centred", ("val/cos_centred", "val_cos_centred"), "#000000", "-", 2.1),
        ("val/cos_centred/object", ("val/cos_centred/object", "val_cos_centred_object"), SPLIT_COLORS["object"], "-", 1.6),
        ("val/cos_centred/gripper", ("val/cos_centred/gripper", "val_cos_centred_gripper"), SPLIT_COLORS["gripper"], "-", 1.6),
        ("val/cos_centred/rest", ("val/cos_centred/rest", "val_cos_centred_rest"), SPLIT_COLORS["rest"], "-.", 1.5),
    ]
    any_cos_c = False
    for label, keys, color, ls, lw in series_spec:
        sx, sy = _extract_series(epoch_rows, ("epoch",), keys)
        if sx:
            ax.plot(sx, sy, label=label, color=color, linestyle=ls, linewidth=lw)
            if label == "val/cos_centred":
                _mark_best_epoch(ax, best_ep, sx, sy)
            any_cos_c = True
    ax.set_title("Centred Cosine (higher is better)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cos_centred")
    ax.grid(True, alpha=0.25)
    if any_cos_c:
        ax.legend(fontsize=8.0, loc="best")

    # 3. squared_error
    ax = axes[0, 2]
    tx, ty = _extract_series(epoch_rows, ("epoch",), ("train/squared_error", "train_squared_error", "train_sq"))
    vx, vy = _extract_series(epoch_rows, ("epoch",), ("val/squared_error", "val_squared_error", "val_sq"))
    if tx:
        ax.plot(tx, ty, label="train/squared_error", color="#1f77b4", linestyle="--", linewidth=1.6)
    if vx:
        ax.plot(vx, vy, label="val/squared_error", color="#d62728", linewidth=2.0)
        _mark_best_epoch(ax, best_ep, vx, vy)
    ax.set_title("Squared Error (sum over D)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("squared_error")
    ax.grid(True, alpha=0.25)
    if tx or vx:
        ax.legend(fontsize=8.5, loc="best")

    # 4. cos with mean baseline
    ax = axes[1, 0]
    tx, ty = _extract_series(epoch_rows, ("epoch",), ("train/cos", "train_cos"))
    vx, vy = _extract_series(epoch_rows, ("epoch",), ("val/cos", "val_cos"))
    mx, my = _extract_series(
        epoch_rows,
        ("epoch",),
        ("val/cos_mean_baseline", "val_cos_mean_baseline", "val_mean_baseline_cos"),
    )
    if tx:
        ax.plot(tx, ty, label="train/cos", color="#1f77b4", linestyle="--", linewidth=1.6)
    if vx:
        ax.plot(vx, vy, label="val/cos", color="#d62728", linewidth=2.0)
        _mark_best_epoch(ax, best_ep, vx, vy)
    if mx:
        ax.plot(mx, my, label="val/cos_mean_baseline", color="0.4", linestyle=":", linewidth=1.6)
    ax.set_title("Raw Cosine vs. Mean Baseline")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cos")
    ax.grid(True, alpha=0.25)
    if tx or vx or mx:
        ax.legend(fontsize=8.5, loc="best")

    # 5. step/lr vs global_step
    ax = axes[1, 1]
    lr_source = lr_rows if lr_rows else [r for r in metrics_rows if "global_step" in r or "step/lr" in r]
    lx, ly = _extract_series(lr_source, ("global_step", "step"), ("step/lr", "lr"))
    x_label = "global_step"
    if not lx:
        lx, ly = _extract_series(epoch_rows, ("epoch",), ("lr", "step/lr"))
        x_label = "epoch"
    if lx:
        ax.plot(lx, ly, color="#9467bd", linewidth=1.8, label="step/lr")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        ax.legend(fontsize=8.5, loc="best")
    ax.set_title("Learning Rate Schedule")
    ax.set_xlabel(x_label)
    ax.set_ylabel("lr")
    ax.grid(True, alpha=0.25)

    # 6. Run summary panel
    ax = axes[1, 2]
    ax.axis("off")
    lines: list[str] = ["Run Summary", "-" * 32]
    for key in (
        "task",
        "fusion",
        "feature_model",
        "feature_zoom",
        "feat_k",
        "seed",
        "beta_feat",
        "target_centring",
        "latent_norm",
        "noise",
        "n_epochs",
        "batch_size",
        "lr",
        "min_lr",
    ):
        if key in cfg:
            lines.append(f"{key}: {cfg[key]}")

    if best_ep is not None and best_val_loss is not None:
        lines.append("")
        lines.append(f"Best epoch: {int(best_ep)}")
        lines.append(f"Best val/loss: {best_val_loss:.4f}")
        if best_row is not None:
            bc = _get_first(best_row, "val/cos_centred", "val_cos_centred")
            br = _get_first(best_row, "val/cos", "val_cos")
            if bc is not None:
                lines.append(f"Best val/cos_centred: {bc:.4f}")
            if br is not None:
                lines.append(f"Best val/cos: {br:.4f}")

    if pca_val:
        ae_k = pca_val.get("ae_k") or (pca_val.get("ae") or {}).get("k")
        ae_m = (pca_val.get("ae") or {}).get("metrics") or {}
        eff = pca_val.get("effective_linear_dim") or {}
        if ae_k is not None and "all" in ae_m:
            lines.append("")
            lines.append(f"PCA vs AE (k={ae_k}):")
            lines.append(
                f"  AE all cos_c={ae_m['all']['cos_centred']:.4f}, loss={ae_m['all']['loss']:.4f}"
            )
            if "object" in ae_m:
                lines.append(
                    f"  AE obj cos_c={ae_m['object']['cos_centred']:.4f}, grip={ae_m['gripper']['cos_centred']:.4f}"
                )
            if "all" in eff:
                lines.append(
                    f"  Eff. linear dim (all): cos_c={eff['all']['cos_centred']:.1f}, "
                    f"loss={eff['all']['loss']:.1f}"
                )

    ax.text(
        0.02,
        0.98,
        "\n".join(lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        family="monospace",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="0.97", edgecolor="0.82"),
    )

    title_parts = [
        str(cfg.get("task", "")),
        str(cfg.get("fusion", "")),
        f"{cfg['feature_model']}_zoom{cfg['feature_zoom']}" if "feature_model" in cfg and "feature_zoom" in cfg else "",
        f"k{cfg['feat_k']}" if "feat_k" in cfg else "",
        f"seed{cfg['seed']}" if "seed" in cfg else "",
    ]
    suptitle = " | ".join(p for p in title_parts if p) or "Stage-1 Feature AE Overview"
    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold")
    return _save_fig(fig, out_path)


def plot_pca_vs_ae(pca_val: dict[str, Any], out_path: str | Path) -> Path:
    """Create the 2x2 PCA k=1..128 vs. AE comparison figure and save to ``out_path``."""
    pca_map = pca_val["pca"]
    ks = sorted(int(k) for k in pca_map.keys())
    log_ks = [math.log2(k) for k in ks]

    ae_block = pca_val.get("ae") or {}
    ae_k = int(pca_val.get("ae_k") or ae_block.get("k") or 8)
    ae_metrics = ae_block.get("metrics") or ae_block
    log_ae_k = math.log2(ae_k)

    mean_baseline = pca_val.get("mean_baseline") or {}
    voxel_counts = pca_val.get("voxel_counts") or {}
    explained_vars = [float(pca_map[str(k)].get("explained_variance", float("nan"))) for k in ks]

    panels = [
        ("cos_centred", "Centred Cosine (higher is better)", "cos_centred"),
        ("loss", "Feature Loss (lower is better)", "loss"),
        ("squared_error", "Squared Error (lower is better)", "squared_error"),
        ("cos", "Raw Cosine (higher is better)", "cos"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), constrained_layout=True)
    xtick_ks = [k for k in (1, 2, 4, 8, 16, 32, 64, 128) if k in ks] or ks
    xtick_pos = [math.log2(k) for k in xtick_ks]
    xtick_lbl = [str(k) for k in xtick_ks]

    for idx, (metric, title, ylabel) in enumerate(panels):
        ax = axes[idx // 2, idx % 2]
        for split in SPLITS:
            color = SPLIT_COLORS[split]
            ys = [float(pca_map[str(k)]["metrics"][split][metric]) for k in ks]
            ax.plot(
                log_ks,
                ys,
                marker="o",
                markersize=4.5,
                linewidth=1.8,
                color=color,
                label=f"PCA ({SPLIT_LABELS[split]})",
            )
            if split in ae_metrics and metric in ae_metrics[split]:
                ae_y = float(ae_metrics[split][metric])
                ax.scatter(
                    [log_ae_k],
                    [ae_y],
                    marker="*",
                    s=170,
                    color=color,
                    edgecolors="black",
                    linewidths=0.7,
                    zorder=6,
                    label=f"AE k={ae_k} ({split})",
                )

        if metric == "cos_centred" and any(not math.isnan(v) for v in explained_vars):
            ax.plot(
                log_ks,
                explained_vars,
                linestyle="--",
                linewidth=1.3,
                color="0.45",
                label="PCA cum. explained var.",
            )

        if metric == "cos" and mean_baseline:
            if "all" in mean_baseline and not math.isnan(float(mean_baseline["all"])):
                mb_all = float(mean_baseline["all"])
                ax.axhline(
                    mb_all,
                    color="0.3",
                    linestyle=":",
                    linewidth=1.5,
                    label=f"Mean baseline all ({mb_all:.3f})",
                )

        ax.axvline(log_ae_k, color="0.65", linestyle=":", linewidth=1.0, alpha=0.8)
        ax.set_title(title)
        ax.set_xlabel("PCA components k (log2 scale)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(xtick_pos)
        ax.set_xticklabels(xtick_lbl)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.5, ncol=2, loc="best")

    title_extra = ""
    if "feature_model" in pca_val and "feature_zoom" in pca_val:
        title_extra = f" — {pca_val['feature_model']}_zoom{pca_val['feature_zoom']} (AE k={ae_k})"
    fig.suptitle(f"PCA Linear Compression vs. Feature Autoencoder{title_extra}", fontsize=13, fontweight="bold")

    footer_parts: list[str] = []
    if voxel_counts:
        footer_parts.append(
            "Validation voxels: "
            + ", ".join(f"{s}={int(voxel_counts.get(s, 0)):,}" for s in SPLITS)
        )
    eff = pca_val.get("effective_linear_dim") or {}
    if "all" in eff:
        footer_parts.append(
            f"Effective linear dim (all): cos_centred={eff['all']['cos_centred']:.1f}, "
            f"loss={eff['all']['loss']:.1f}"
        )
    if footer_parts:
        fig.text(0.5, -0.015, " | ".join(footer_parts), ha="center", va="top", fontsize=9, color="0.3")

    return _save_fig(fig, out_path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def generate_all_plots(run_dir: str | Path, cfg: dict[str, Any] | None = None) -> dict[str, Path]:
    """Generate all available Stage-1 AE plots inside ``<run_dir>/plots/``."""
    run_path = Path(run_dir)
    if cfg is None and (run_path / "config.yaml").exists():
        import yaml

        with open(run_path / "config.yaml", "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}

    metrics_rows = _read_jsonl(run_path / "metrics.jsonl")
    lr_rows: list[dict[str, Any]] = []
    for cand in ("lr_history.jsonl", "lr.jsonl", "steps.jsonl", "step_metrics.jsonl"):
        if (run_path / cand).exists():
            lr_rows = _read_jsonl(run_path / cand)
            break

    if not lr_rows and metrics_rows:
        step_only = [r for r in metrics_rows if ("step/lr" in r or "global_step" in r) and "epoch" not in r]
        if step_only:
            lr_rows = step_only
            metrics_rows = [r for r in metrics_rows if "epoch" in r]

    pca_val: dict[str, Any] | None = None
    pca_path = run_path / "pca_val.json"
    if pca_path.exists():
        pca_val = json.loads(pca_path.read_text(encoding="utf-8"))

    plots_dir = run_path / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    if metrics_rows or lr_rows:
        outputs["training_overview"] = plot_training_overview(
            metrics_rows,
            lr_rows,
            pca_val,
            cfg,
            plots_dir / "training_overview.png",
        )
    if pca_val is not None:
        outputs["pca_vs_ae"] = plot_pca_vs_ae(pca_val, plots_dir / "pca_vs_ae.png")

    return outputs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, help="Experiment run directory")
    p.add_argument("--config", default=None, help="Optional YAML config (defaults to <run-dir>/config.yaml)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg: dict[str, Any] | None = None
    if args.config:
        import config_utils

        cfg = config_utils.load_config(args.config)
    outputs = generate_all_plots(args.run_dir, cfg=cfg)
    for name, path in outputs.items():
        print(f"wrote {name}: {path}", flush=True)


if __name__ == "__main__":
    main()
