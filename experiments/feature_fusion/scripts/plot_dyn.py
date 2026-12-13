"""Matplotlib reporting figures for Stage-2 Feature Dynamics runs.

Generates:
1. ``plots/training_overview.png`` (3x3 overview of training loss/curriculum, overfitting, motion MSE,
   horizon decay, decoded semantic cosine, latent health, backbone drift, and run summary)
2. ``plots/horizon_profile.png`` (2x4 per-step h=1..H profile comparing pred, pred_renorm,
   oracle_geo, persist, and ae_recon across all, moving, object, static)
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

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(1, str(SCRIPTS_DIR))

HORIZON_SPLITS = ("all", "moving", "object", "static")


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
        val = _get_first(row, "latent_mse/feat_weighted", "val_feat_weighted")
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


def _plot_lines(ax: Any, rows: list[dict[str, Any]], specs: list[tuple[str, tuple[str, ...], str, str, float]], best_ep: float | None = None, mark_label: str | None = None) -> bool:
    any_plotted = False
    for label, keys, color, ls, lw in specs:
        sx, sy = _extract_series(rows, ("epoch",), keys)
        if sx:
            marker = "o" if len(sx) <= 35 else None
            ax.plot(sx, sy, label=label, color=color, linestyle=ls, linewidth=lw, marker=marker, markersize=3.0)
            if mark_label and label == mark_label:
                _mark_best_epoch(ax, best_ep, sx, sy)
            any_plotted = True
    return any_plotted


def plot_training_overview(
    metrics_rows: list[dict[str, Any]],
    horizon_val: dict[str, Any] | None,
    cfg: dict[str, Any] | None,
    out_path: str | Path,
) -> Path:
    """Create the 3x3 Stage-2 Feature Dynamics training overview figure."""
    cfg = cfg or {}
    epoch_rows = [r for r in metrics_rows if "epoch" in r] or list(metrics_rows)
    best_ep, best_val_w, best_row = _find_best_epoch(epoch_rows)
    if horizon_val and horizon_val.get("best_epoch") is not None:
        best_ep = float(horizon_val["best_epoch"])
    if horizon_val and horizon_val.get("best_val_weighted") is not None:
        best_val_w = float(horizon_val["best_val_weighted"])

    fig, axes = plt.subplots(3, 3, figsize=(18.5, 13.5), constrained_layout=True)

    # (0, 0): train/loss + opt/max_ar dual axis
    ax = axes[0, 0]
    tx, ty = _extract_series(epoch_rows, ("epoch",), ("train/loss", "train"))
    mx, my = _extract_series(epoch_rows, ("epoch",), ("opt/max_ar", "max_ar"))
    lines_h, labels_h = [], []
    if tx:
        (ln1,) = ax.plot(tx, ty, label="train/loss", color="#1f77b4", linewidth=2.0)
        lines_h.append(ln1)
        labels_h.append("train/loss")
    if best_ep is not None:
        ax.axvline(best_ep, color="0.45", linestyle=":", linewidth=1.1, alpha=0.85)
    ax.set_title("Training Loss & Curriculum (max_ar)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("train/loss (discounted weighted sum)")
    ax.grid(True, alpha=0.25)
    if mx:
        ax_r = ax.twinx()
        (ln2,) = ax_r.step(mx, my, where="post", label="opt/max_ar", color="#ff7f0e", linestyle="--", linewidth=1.6)
        ax_r.set_ylabel("max_ar (feedback steps)")
        ax_r.set_ylim(0, max(my) + 1.5)
        lines_h.append(ln2)
        labels_h.append("opt/max_ar")
    if lines_h:
        ax.legend(lines_h, labels_h, fontsize=8.0, loc="best")

    # (0, 1): Overfitting check on feat_weighted
    ax = axes[0, 1]
    ok = _plot_lines(
        ax,
        epoch_rows,
        [
            ("latent_mse/feat_weighted (val)", ("latent_mse/feat_weighted",), "#d62728", "-", 2.1),
            ("train_eval/feat_weighted", ("train_eval/feat_weighted",), "#1f77b4", "--", 1.8),
        ],
        best_ep=best_ep,
        mark_label="latent_mse/feat_weighted (val)",
    )
    ax.set_title("Overfitting Check: Object-Weighted MSE (ckpt criterion)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("feat_weighted MSE")
    ax.grid(True, alpha=0.25)
    if ok:
        ax.legend(fontsize=8.0, loc="best")

    # (0, 2): Motion forecasting vs persistence
    ax = axes[0, 2]
    ok = _plot_lines(
        ax,
        epoch_rows,
        [
            ("latent_mse/moving", ("latent_mse/moving",), "#d62728", "-", 2.0),
            ("latent_mse/persist_moving", ("latent_mse/persist_moving",), "#d62728", ":", 1.5),
            ("train_eval/feat_moving", ("train_eval/feat_moving",), "#ff9896", "--", 1.5),
            ("latent_mse/object", ("latent_mse/object",), "#1f77b4", "-", 2.0),
            ("latent_mse/persist_object", ("latent_mse/persist_object",), "#1f77b4", ":", 1.5),
            ("train_eval/feat_object", ("train_eval/feat_object",), "#aec7e8", "--", 1.5),
        ],
        best_ep=best_ep,
        mark_label="latent_mse/moving",
    )
    ax.set_title("Motion MSE vs. Persistence Baseline")
    ax.set_xlabel("epoch")
    ax.set_ylabel("latent MSE")
    ax.grid(True, alpha=0.25)
    if ok:
        ax.legend(fontsize=7.5, loc="best")

    # (1, 0): Horizon decay
    ax = axes[1, 0]
    ok = _plot_lines(
        ax,
        epoch_rows,
        [
            ("horizon/h1_moving", ("horizon/h1_moving",), "#2ca02c", "-", 1.7),
            ("horizon/h6_moving", ("horizon/h6_moving",), "#ff7f0e", "-", 1.7),
            ("horizon/h11_moving", ("horizon/h11_moving",), "#d62728", "-", 2.0),
            ("horizon/h1_object", ("horizon/h1_object",), "#2ca02c", "--", 1.4),
            ("horizon/h6_object", ("horizon/h6_object",), "#ff7f0e", "--", 1.4),
            ("horizon/h11_object", ("horizon/h11_object",), "#d62728", "--", 1.6),
        ],
        best_ep=best_ep,
        mark_label="horizon/h11_moving",
    )
    ax.set_title("Autoregressive Horizon Decay (h1, h6, h11)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("latent MSE")
    ax.grid(True, alpha=0.25)
    if ok:
        ax.legend(fontsize=7.5, loc="best", ncol=2)

    # (1, 1): Decoded 768-D semantic quality
    ax = axes[1, 1]
    ok = _plot_lines(
        ax,
        epoch_rows,
        [
            ("decoded/cos_centred_moving", ("decoded/cos_centred_moving",), "#1f77b4", "-", 2.0),
            ("decoded/cos_centred_renorm_moving", ("decoded/cos_centred_renorm_moving",), "#9467bd", "-.", 1.6),
            ("train_eval/cos_centred_moving", ("train_eval/cos_centred_moving",), "#17becf", "--", 1.6),
            ("decoded/persist_cos_centred_moving", ("decoded/persist_cos_centred_moving",), "0.35", ":", 1.6),
            ("decoded/ae_recon_cos_centred_moving", ("decoded/ae_recon_cos_centred_moving",), "#2ca02c", ":", 1.8),
        ],
        best_ep=best_ep,
        mark_label="decoded/cos_centred_moving",
    )
    ax.set_title("Decoded 768-D Centred Cosine (Moving)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cos_centred")
    ax.grid(True, alpha=0.25)
    if ok:
        ax.legend(fontsize=7.5, loc="best")

    # (1, 2): Latent direction cosine
    ax = axes[1, 2]
    ok = _plot_lines(
        ax,
        epoch_rows,
        [
            ("latent_health/cos_all", ("latent_health/cos_all",), "#000000", "-", 1.8),
            ("latent_health/cos_moving", ("latent_health/cos_moving",), "#d62728", "-", 1.8),
            ("latent_health/cos_object", ("latent_health/cos_object",), "#1f77b4", "-", 1.8),
            ("latent_health/cos_static", ("latent_health/cos_static",), "#7f7f7f", "--", 1.5),
        ],
        best_ep=best_ep,
        mark_label="latent_health/cos_moving",
    )
    ax.set_title("Latent Direction Cosine (Unit-Free)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cos(z_hat, z)")
    ax.grid(True, alpha=0.25)
    if ok:
        ax.legend(fontsize=8.0, loc="best")

    # (2, 0): Latent norm drift
    ax = axes[2, 0]
    ok = _plot_lines(
        ax,
        epoch_rows,
        [
            ("latent_health/norm_h1_moving", ("latent_health/norm_h1_moving",), "#2ca02c", "-", 1.7),
            ("latent_health/norm_h11_moving", ("latent_health/norm_h11_moving",), "#d62728", "-", 2.0),
            ("latent_health/norm_h11_occupied", ("latent_health/norm_h11_occupied",), "#1f77b4", "--", 1.6),
            ("latent_health/norm_h11_empty", ("latent_health/norm_h11_empty",), "#7f7f7f", "-.", 1.5),
        ],
        best_ep=best_ep,
        mark_label="latent_health/norm_h11_moving",
    )
    ax.axhline(1.0, color="0.3", linestyle=":", linewidth=1.2, label="unit target (1.0)")
    ax.set_title("Latent Norm Drift (Ideal = 1.0)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("||z_hat||_2")
    ax.grid(True, alpha=0.25)
    if ok:
        ax.legend(fontsize=7.8, loc="best")

    # (2, 1): Backbone drift & decoded L2
    ax = axes[2, 1]
    dx, dy = _extract_series(epoch_rows, ("epoch",), ("opt/backbone_drift",))
    lines2, labels2 = [], []
    if dx:
        (ln_d,) = ax.plot(dx, dy, label="opt/backbone_drift", color="#8c564b", linewidth=2.0)
        lines2.append(ln_d)
        labels2.append("opt/backbone_drift")
    if best_ep is not None:
        ax.axvline(best_ep, color="0.45", linestyle=":", linewidth=1.1, alpha=0.85)
    ax.set_title("Backbone Weight Drift & Decoded L2")
    ax.set_xlabel("epoch")
    ax.set_ylabel("relative backbone drift")
    ax.grid(True, alpha=0.25)
    l2_x, l2_y = _extract_series(epoch_rows, ("epoch",), ("decoded/dec_l2_moving",))
    if l2_x:
        ax_r2 = ax.twinx()
        (ln_l2,) = ax_r2.plot(l2_x, l2_y, label="decoded/dec_l2_moving", color="#e377c2", linestyle="--", marker="o", markersize=3.0, linewidth=1.6)
        ax_r2.set_ylabel("decoded L2 (moving)")
        lines2.append(ln_l2)
        labels2.append("decoded/dec_l2_moving")
    if lines2:
        ax.legend(lines2, labels2, fontsize=8.0, loc="best")

    # (2, 2): Run summary card
    ax = axes[2, 2]
    ax.axis("off")
    lines: list[str] = ["Stage-2 Dynamics Run Summary", "-" * 34]
    for key in (
        "task",
        "fusion",
        "feature_model",
        "feature_zoom",
        "feat_k",
        "seed",
        "parent_ae_run",
        "future_geo",
        "init_mode",
        "object_alpha",
        "ar_schedule_name",
        "max_hist_noise",
        "rollout_renorm",
        "discount",
        "lr_schedule",
        "n_epochs",
    ):
        if key in cfg and cfg[key] is not None:
            lines.append(f"{key}: {cfg[key]}")

    if best_ep is not None and best_val_w is not None:
        lines.append("")
        lines.append(f"Best epoch: {int(best_ep)}")
        lines.append(f"Best feat_weighted: {best_val_w:.6f}")
        if best_row is not None:
            mov = _get_first(best_row, "latent_mse/moving")
            pmov = _get_first(best_row, "latent_mse/persist_moving")
            if mov is not None and pmov is not None:
                lines.append(f"Val moving MSE: {mov:.6f} (persist {pmov:.6f})")

    if horizon_val:
        variants = horizon_val.get("variants", {})
        lines.append("")
        lines.append("Best.pth Horizon Mean (cos_c_moving):")
        for vname in ("pred", "pred_renorm", "oracle_geo", "persist", "ae_recon"):
            vm = variants.get(vname, {}).get("mean", {})
            cval = vm.get("cos_centred/moving")
            mval = vm.get("latent_mse/moving")
            if cval is not None and not math.isnan(float(cval)):
                mse_str = f", mse={float(mval):.5f}" if mval is not None and not math.isnan(float(mval)) else ""
                lines.append(f"  {vname:11s}: cos_c={float(cval):.4f}{mse_str}")

    ax.text(
        0.02,
        0.98,
        "\n".join(lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        family="monospace",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="0.97", edgecolor="0.82"),
    )

    title_parts = [
        str(cfg.get("task", "")),
        str(cfg.get("fusion", "")),
        f"{cfg['feature_model']}_zoom{cfg['feature_zoom']}" if "feature_model" in cfg and "feature_zoom" in cfg else "",
        f"k{cfg['feat_k']}" if "feat_k" in cfg else "",
        f"seed{cfg['seed']}" if "seed" in cfg else "",
    ]
    suptitle = " | ".join(p for p in title_parts if p) or "Stage-2 Feature Dynamics Overview"
    fig.suptitle(suptitle, fontsize=13.0, fontweight="bold")
    return _save_fig(fig, out_path)


def plot_horizon_profile(horizon_val: dict[str, Any], out_path: str | Path) -> Path:
    """Create the 2x4 per-step horizon profile figure (h=1..H) from ``horizon_val.json``."""
    variants = horizon_val.get("variants", {})
    fps = float(horizon_val.get("fps", 15.0))
    pred_steps = variants.get("pred", {}).get("per_step", {})
    hs = sorted(int(h) for h in pred_steps.keys())
    if not hs:
        raise ValueError("horizon_val.json has no per_step entries for variant 'pred'")

    fig, axes = plt.subplots(2, 4, figsize=(18.5, 9.0), constrained_layout=True)

    mse_specs = [
        ("pred", "pred", "#1f77b4", "-", "o"),
        ("oracle_geo", "oracle_geo", "#ff7f0e", "--", "s"),
        ("persist", "persist (floor)", "0.35", ":", "^"),
    ]
    cos_specs = [
        ("pred", "pred", "#1f77b4", "-", "o"),
        ("pred_renorm", "pred_renorm", "#9467bd", "-.", "d"),
        ("oracle_geo", "oracle_geo", "#ff7f0e", "--", "s"),
        ("persist", "persist (floor)", "0.35", ":", "^"),
        ("ae_recon", "ae_recon (ceiling)", "#2ca02c", ":", "*"),
    ]

    xtick_labels = [f"{h}\n({h / fps:.2f}s)" if h in (1, 3, 6, 9, hs[-1]) else str(h) for h in hs]

    for col, split in enumerate(HORIZON_SPLITS):
        ax_top = axes[0, col]
        for vkey, vlabel, color, ls, marker in mse_specs:
            psteps = variants.get(vkey, {}).get("per_step", {})
            xs, ys = [], []
            for h in hs:
                val = psteps.get(str(h), psteps.get(h, {})).get(f"latent_mse/{split}")
                if val is not None and not math.isnan(float(val)):
                    xs.append(h)
                    ys.append(float(val))
            if xs:
                ax_top.plot(xs, ys, label=vlabel, color=color, linestyle=ls, marker=marker, markersize=4.5, linewidth=1.8)
        ax_top.set_title(f"Latent MSE — /{split}")
        ax_top.set_ylabel("latent MSE" if col == 0 else "")
        ax_top.set_xticks(hs)
        ax_top.set_xticklabels([str(h) for h in hs], fontsize=8)
        ax_top.grid(True, alpha=0.25)
        ax_top.legend(fontsize=7.8, loc="best")

        ax_bot = axes[1, col]
        for vkey, vlabel, color, ls, marker in cos_specs:
            psteps = variants.get(vkey, {}).get("per_step", {})
            xs, ys = [], []
            for h in hs:
                val = psteps.get(str(h), psteps.get(h, {})).get(f"cos_centred/{split}")
                if val is not None and not math.isnan(float(val)):
                    xs.append(h)
                    ys.append(float(val))
            if xs:
                ax_bot.plot(xs, ys, label=vlabel, color=color, linestyle=ls, marker=marker, markersize=4.5, linewidth=1.8)
        ax_bot.set_title(f"Decoded cos_centred — /{split}")
        ax_bot.set_xlabel("rollout step h (time s)")
        ax_bot.set_ylabel("cos_centred" if col == 0 else "")
        ax_bot.set_xticks(hs)
        ax_bot.set_xticklabels(xtick_labels, fontsize=7.5)
        ax_bot.grid(True, alpha=0.25)
        ax_bot.legend(fontsize=7.5, loc="best")

    best_ep = horizon_val.get("best_epoch")
    ep_txt = f" (best epoch {best_ep})" if best_ep is not None else ""
    fig.suptitle(f"Stage-2 Feature Dynamics Horizon Profile{ep_txt}", fontsize=13.5, fontweight="bold")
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
    """Generate all available Stage-2 Dynamics plots under ``<run_dir>/plots/``."""
    run_path = Path(run_dir)
    if cfg is None and (run_path / "config.yaml").exists():
        import yaml

        with open(run_path / "config.yaml", "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}

    metrics_rows = _read_jsonl(run_path / "metrics.jsonl")
    horizon_val: dict[str, Any] | None = None
    hval_path = run_path / "horizon_val.json"
    if hval_path.exists():
        horizon_val = json.loads(hval_path.read_text(encoding="utf-8"))

    plots_dir = run_path / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    if metrics_rows:
        outputs["training_overview"] = plot_training_overview(
            metrics_rows,
            horizon_val,
            cfg,
            plots_dir / "training_overview.png",
        )
    if horizon_val is not None:
        outputs["horizon_profile"] = plot_horizon_profile(
            horizon_val,
            plots_dir / "horizon_profile.png",
        )
    return outputs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, help="Stage-2 experiment run directory")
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
