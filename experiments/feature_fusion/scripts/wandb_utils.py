"""Weights & Biases tracking and Workspace View helper for Stage-1 Feature AE & Stage-2 Dynamics."""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import uuid
import warnings
from pathlib import Path
from typing import Any

try:
    from . import config_utils
except ImportError:
    try:
        import config_utils
    except ImportError:
        config_utils = None

SPLITS = ("all", "object", "gripper", "rest")
PCA_TABLE_COLUMNS = [
    "method",
    "k",
    "log2_k",
    "split",
    "voxel_count",
    "loss",
    "cos_centred",
    "squared_error",
    "cos",
    "explained_variance",
    "mean_baseline_cos",
]

DYN_WANDB_EPOCH_KEYS: tuple[str, ...] = (
    "train/loss",
    "train_eval/feat_weighted",
    "train_eval/feat_moving",
    "train_eval/feat_object",
    "train_eval/cos_centred_moving",
    "latent_mse/feat_weighted",
    "latent_mse/feat",
    "latent_mse/all",
    "latent_mse/moving",
    "latent_mse/static",
    "latent_mse/object",
    "latent_mse/newly_occupied",
    "latent_mse/vacated",
    "latent_mse/empty_static",
    "latent_mse/persist_moving",
    "latent_mse/persist_object",
    "horizon/h1_moving",
    "horizon/h6_moving",
    "horizon/h11_moving",
    "horizon/h1_object",
    "horizon/h6_object",
    "horizon/h11_object",
    "latent_health/cos_all",
    "latent_health/cos_moving",
    "latent_health/cos_static",
    "latent_health/cos_object",
    "latent_health/norm_h1_moving",
    "latent_health/norm_h11_moving",
    "latent_health/norm_h11_occupied",
    "latent_health/norm_h11_empty",
    "decoded/cos_centred",
    "decoded/cos_centred_moving",
    "decoded/cos_centred_static",
    "decoded/cos_centred_object",
    "decoded/cos_centred_newly_occupied",
    "decoded/cos_centred_h11_moving",
    "decoded/cos_centred_renorm_moving",
    "decoded/cos_centred_renorm_object",
    "decoded/cos_moving",
    "decoded/persist_cos_centred_moving",
    "decoded/ae_recon_cos_centred_moving",
    "decoded/persist_cos_moving",
    "decoded/ae_recon_cos_moving",
    "decoded/cos_mean_baseline",
    "decoded/dec_l2_all",
    "decoded/dec_l2_moving",
    "decoded/dec_l2_object",
    "opt/backbone_drift",
    "opt/max_ar",
    # flat baseline reference lines (constant across epochs)
    "latent_mse/persist_feat_weighted",
    "horizon/persist_h1_moving",
    "horizon/persist_h6_moving",
    "horizon/persist_h11_moving",
    "horizon/persist_h1_object",
    "horizon/persist_h6_object",
    "horizon/persist_h11_object",
    "latent_health/persist_cos_moving",
    "latent_health/persist_cos_object",
    "decoded/persist_cos_centred_object",
    "decoded/ae_recon_cos_centred_object",
    "decoded/persist_dec_l2_moving",
    "decoded/persist_dec_l2_object",
    "decoded/ae_recon_dec_l2_moving",
    "decoded/ae_recon_dec_l2_object",
)

HORIZON_TABLE_COLUMNS = [
    "h",
    "horizon_s",
    "variant",
    "split",
    "latent_mse",
    "latent_cos",
    "cos_centred",
    "cos",
    "dec_l2",
]

FINAL_RESULTS_KEY = "final/results"
FINAL_RESULTS_COLUMNS = ["metric", "variant", "value"]


def dyn_final_comparisons() -> list[tuple[str, str, list[tuple[str, str]]]]:
    """End-of-training comparisons shown as bar charts: (name, title, [(variant, summary key)]).

    The values come from the flat ``best/*`` / ``baseline/*`` summary scalars. Each comparison
    is logged as ``final/<name>`` (a bar chart whose table is ``final/<name>_table``).
    """
    comparisons: list[tuple[str, str, list[tuple[str, str]]]] = []
    for region in ("moving", "object"):
        comparisons.append(
            (
                f"latent_mse_{region}",
                f"Latent MSE ({region}), lower is better",
                [
                    ("persist", f"baseline/persist_latent_mse_{region}"),
                    ("pred", f"best/pred/latent_mse/{region}"),
                    ("pred_renorm", f"best/pred_renorm/latent_mse/{region}"),
                    ("oracle_geo", f"best/oracle_geo/latent_mse/{region}"),
                ],
            )
        )
    for region in ("moving", "object"):
        comparisons.append(
            (
                f"cos_centred_{region}",
                f"Decoded centred cosine ({region}), higher is better",
                [
                    ("persist", f"baseline/persist_cos_centred_{region}"),
                    ("pred", f"best/pred/cos_centred/{region}"),
                    ("pred_renorm", f"best/pred_renorm/cos_centred/{region}"),
                    ("oracle_geo", f"best/oracle_geo/cos_centred/{region}"),
                    ("ae_recon", f"baseline/ae_recon_cos_centred_{region}"),
                ],
            )
        )
    for key in ("feat_weighted", "feat"):
        comparisons.append(
            (
                key,
                f"Feature loss {key}, lower is better",
                [(variant, f"best/{variant}/{key}") for variant in ("pred", "pred_renorm", "oracle_geo")],
            )
        )
    return comparisons


def _get_or_create_run_id(out_dir: str | Path) -> str:
    """Persist one 8-char UUID run ID per output directory for seamless resume."""
    id_file = Path(out_dir) / "wandb_run_id.txt"
    if id_file.exists():
        existing = id_file.read_text().strip()
        if existing:
            return existing
    run_id = uuid.uuid4().hex[:8]
    id_file.parent.mkdir(parents=True, exist_ok=True)
    id_file.write_text(run_id)
    return run_id


def _fallback_wandb_metadata(cfg: dict[str, Any]) -> dict[str, Any]:
    """Derive W&B metadata from cfg when config_utils is unavailable."""
    wandb_cfg = cfg.get("wandb", {}) if isinstance(cfg, dict) else {}
    task = cfg.get("task", {})
    task_name = task.get("name", "droid_cup_bowl") if isinstance(task, dict) else str(task)
    fusion = cfg.get("fusion", {})
    fusion_name = fusion.get("mode", fusion.get("name", "no_fusion")) if isinstance(fusion, dict) else str(fusion)
    stage = cfg.get("stage", "ae")
    feat = cfg.get("feature", cfg.get("features", {}))
    feat_model = feat.get("model", cfg.get("feature_model", "vino")) if isinstance(feat, dict) else "vino"
    feat_zoom = feat.get("zoom", cfg.get("feature_zoom", 7)) if isinstance(feat, dict) else 7
    feat_k = feat.get("k", cfg.get("ae", {}).get("k", cfg.get("feat_k", 8))) if isinstance(feat, dict) else 8
    seed = cfg.get("seed", 42)
    return {
        "entity": wandb_cfg.get("entity", os.environ.get("WANDB_ENTITY", "bcoispeau-ethz")),
        "project": wandb_cfg.get("project", os.environ.get("WANDB_PROJECT", "feature-3dws")),
        "group": wandb_cfg.get("group", f"{task_name}/{fusion_name}/{stage}"),
        "job_type": wandb_cfg.get("job_type", f"train_{stage}"),
        "tags": wandb_cfg.get(
            "tags",
            [task_name, fusion_name, stage, str(feat_model), f"zoom{feat_zoom}", f"k{feat_k}", f"seed{seed}"],
        ),
    }


def _resolve_wandb_metadata(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build W&B metadata via config_utils.build_wandb_metadata with safe fallbacks."""
    if config_utils is not None and hasattr(config_utils, "build_wandb_metadata"):
        meta = dict(config_utils.build_wandb_metadata(cfg))
    else:
        meta = _fallback_wandb_metadata(cfg)
    wandb_cfg = cfg.get("wandb", {}) if isinstance(cfg, dict) else {}
    if not meta.get("entity"):
        meta["entity"] = wandb_cfg.get("entity", os.environ.get("WANDB_ENTITY", "bcoispeau-ethz"))
    if not meta.get("project"):
        meta["project"] = wandb_cfg.get("project", os.environ.get("WANDB_PROJECT", "feature-3dws"))
    return meta


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if math.isnan(f) else f


def _extract_split_map(node: Any) -> dict[str, dict[str, Any]]:
    """Normalize split container ({'metrics': ...}, {'splits': ...}, or {'all': ...}) to {split: metrics}."""
    if not isinstance(node, dict):
        return {}
    if isinstance(node.get("metrics"), dict):
        src = node["metrics"]
    elif isinstance(node.get("splits"), dict):
        src = node["splits"]
    else:
        src = node
    out: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        if isinstance(src.get(split), dict):
            out[split] = src[split]
    return out


def _extract_pca_and_ae(pca_val: dict[str, Any]) -> tuple[dict[int, dict[str, dict[str, Any]]], int, dict[str, dict[str, Any]], dict[str, int], dict[str, float]]:
    """Parse pca_val report from pca_eval into structured dicts."""
    raw_counts = pca_val.get("voxel_counts") or pca_val.get("split_voxel_counts") or {}
    voxel_counts = {s: int(raw_counts[s]) for s in SPLITS if s in raw_counts and raw_counts[s] is not None}

    raw_mb = (
        pca_val.get("mean_baseline")
        or pca_val.get("mean_baseline_cos")
        or pca_val.get("cos_mean_baseline")
        or {}
    )
    mean_baseline: dict[str, float] = {}
    if isinstance(raw_mb, dict):
        for s in SPLITS:
            if s in raw_mb and raw_mb[s] is not None:
                mean_baseline[s] = float(raw_mb[s])
    elif raw_mb is not None:
        mean_baseline["all"] = float(raw_mb)

    ae_node = pca_val.get("ae", {})
    ae_k = int(pca_val.get("ae_k") or (ae_node.get("k") if isinstance(ae_node, dict) and ae_node.get("k") is not None else 8))
    ae_splits = _extract_split_map(ae_node)

    pca_by_k: dict[int, dict[str, dict[str, Any]]] = {}
    pca_node = pca_val.get("pca", {})
    if isinstance(pca_node, dict):
        src = pca_node.get("by_k", pca_node) if isinstance(pca_node.get("by_k"), dict) else pca_node
        for k_raw, entry in src.items():
            try:
                k_int = int(str(k_raw).lstrip("k"))
            except ValueError:
                continue
            splits_map = _extract_split_map(entry)
            if isinstance(entry, dict) and "explained_variance" in entry:
                for sm in splits_map.values():
                    sm.setdefault("explained_variance", entry["explained_variance"])
            if splits_map:
                pca_by_k[k_int] = splits_map
    elif isinstance(pca_node, list):
        for row in pca_node:
            if not isinstance(row, dict) or "k" not in row or "split" not in row:
                continue
            k_int = int(row["k"])
            pca_by_k.setdefault(k_int, {})[str(row["split"])] = row

    return pca_by_k, ae_k, ae_splits, voxel_counts, mean_baseline


def _metric_suffix(split: str) -> str:
    return "" if split == "all" else f"/{split}"


class WandbTracker:
    """Native W&B metric logger with strict metric schemas and graceful no-op fallback."""

    def __init__(
        self,
        cfg: dict[str, Any],
        run_name: str,
        out_dir: str | Path,
        resolved_config: dict[str, Any] | None = None,
        enabled: bool = True,
    ) -> None:
        self.run: Any = None
        self.run_id: str | None = None
        self.run_url: str | None = None
        self.enabled: bool = False
        self._wandb: Any = None

        wandb_cfg = cfg.get("wandb", {}) if isinstance(cfg, dict) else {}
        cfg_enabled = bool(wandb_cfg.get("enabled", True))
        if not enabled or not cfg_enabled or os.environ.get("WANDB_MODE") == "disabled":
            return

        try:
            import wandb
        except ImportError:
            print("[wandb] package not installed: logging locally only", flush=True)
            return

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        run_id = _get_or_create_run_id(out_path)
        meta = _resolve_wandb_metadata(cfg)
        init_cfg = resolved_config if resolved_config is not None else cfg

        self.run = wandb.init(
            entity=meta.get("entity"),
            project=meta.get("project"),
            name=run_name,
            group=meta.get("group"),
            tags=meta.get("tags"),
            job_type=meta.get("job_type"),
            config=init_cfg,
            dir=str(out_path),
            resume="allow",
            id=run_id,
        )
        self._wandb = wandb
        self.enabled = True
        run_id_attr = getattr(self.run, "id", None)
        self.run_id = run_id_attr if isinstance(run_id_attr, str) and run_id_attr else run_id
        run_url_attr = getattr(self.run, "url", None)
        self.run_url = run_url_attr if isinstance(run_url_attr, str) else None

        wandb.define_metric("epoch")
        wandb.define_metric("global_step")
        wandb.define_metric("pca_log2_k")
        wandb.define_metric("train/*", step_metric="epoch")
        wandb.define_metric("val/*", step_metric="epoch")
        wandb.define_metric("train_eval/*", step_metric="epoch")
        wandb.define_metric("latent_mse/*", step_metric="epoch")
        wandb.define_metric("horizon/*", step_metric="epoch")
        wandb.define_metric("latent_health/*", step_metric="epoch")
        wandb.define_metric("decoded/*", step_metric="epoch")
        wandb.define_metric("opt/*", step_metric="epoch")
        wandb.define_metric("step/*", step_metric="global_step")
        wandb.define_metric("pca_vs_ae/*", step_metric="pca_log2_k")

    def log_lr(self, global_step: int, lr: float) -> None:
        if self.run is None:
            return
        self.run.log({"global_step": int(global_step), "step/lr": float(lr)})

    def log_epoch(self, epoch: int, train_metrics: dict[str, Any], val_metrics: dict[str, Any]) -> None:
        if self.run is None:
            return
        payload: dict[str, Any] = {
            "epoch": int(epoch),
            "train/loss": float(train_metrics["loss"]),
            "train/cos_centred": float(train_metrics["cos_centred"]),
            "train/squared_error": float(train_metrics["squared_error"]),
            "train/cos": float(train_metrics["cos"]),
            "val/loss": float(val_metrics["loss"]),
            "val/cos_centred": float(val_metrics["cos_centred"]),
            "val/squared_error": float(val_metrics["squared_error"]),
            "val/cos": float(val_metrics["cos"]),
        }
        optional_val_map = {
            "val/cos_centred/object": val_metrics.get("cos_centred_object", val_metrics.get("cos_centred/object")),
            "val/cos_centred/gripper": val_metrics.get("cos_centred_gripper", val_metrics.get("cos_centred/gripper")),
            "val/cos_centred/rest": val_metrics.get("cos_centred_rest", val_metrics.get("cos_centred/rest")),
            "val/cos_mean_baseline": val_metrics.get("cos_mean_baseline", val_metrics.get("mean_baseline_cos")),
        }
        for key, val in optional_val_map.items():
            fval = _opt_float(val)
            if fval is not None:
                payload[key] = fval
        self.run.log(payload)

    def log_pca_and_plots(
        self,
        pca_val: dict[str, Any] | None,
        overview_png: str | Path | None = None,
        pca_png: str | Path | None = None,
    ) -> None:
        if self.run is None:
            return

        ae_k = 8
        if pca_val:
            pca_by_k, ae_k, ae_splits, voxel_counts, mean_baseline = _extract_pca_and_ae(pca_val)
            rows: list[list[Any]] = []
            ae_logged = False

            for k in sorted(pca_by_k):
                log2_k = float(math.log2(k))
                point_payload: dict[str, Any] = {"pca_log2_k": log2_k}
                splits_map = pca_by_k[k]
                for split in SPLITS:
                    if split not in splits_map:
                        continue
                    m = splits_map[split]
                    vc = m.get("voxel_count", voxel_counts.get(split))
                    loss = _opt_float(m.get("loss"))
                    cos_c = _opt_float(m.get("cos_centred"))
                    sq = _opt_float(m.get("squared_error"))
                    cos_v = _opt_float(m.get("cos"))
                    exp_var = _opt_float(m.get("explained_variance", m.get("cum_explained_variance")))
                    mb_cos = _opt_float(m.get("mean_baseline_cos", m.get("cos_mean_baseline", mean_baseline.get(split))))
                    rows.append(["pca", int(k), log2_k, split, vc, loss, cos_c, sq, cos_v, exp_var, mb_cos])

                    suf = _metric_suffix(split)
                    if loss is not None:
                        point_payload[f"pca_vs_ae/pca/loss{suf}"] = loss
                    if cos_c is not None:
                        point_payload[f"pca_vs_ae/pca/cos_centred{suf}"] = cos_c
                    if sq is not None:
                        point_payload[f"pca_vs_ae/pca/squared_error{suf}"] = sq
                    if cos_v is not None:
                        point_payload[f"pca_vs_ae/pca/cos{suf}"] = cos_v
                    if exp_var is not None and split == "all":
                        point_payload["pca_vs_ae/pca/explained_variance"] = exp_var

                if k == ae_k and ae_splits:
                    self._populate_ae_point(point_payload, ae_splits)
                    ae_logged = True

                self.run.log(point_payload)

            if ae_splits:
                ae_log2_k = float(math.log2(ae_k))
                for split in SPLITS:
                    if split not in ae_splits:
                        continue
                    m = ae_splits[split]
                    vc = m.get("voxel_count", voxel_counts.get(split))
                    loss = _opt_float(m.get("loss"))
                    cos_c = _opt_float(m.get("cos_centred"))
                    sq = _opt_float(m.get("squared_error"))
                    cos_v = _opt_float(m.get("cos"))
                    mb_cos = _opt_float(m.get("mean_baseline_cos", m.get("cos_mean_baseline", mean_baseline.get(split))))
                    rows.append(["ae", int(ae_k), ae_log2_k, split, vc, loss, cos_c, sq, cos_v, None, mb_cos])

                if not ae_logged:
                    ae_payload: dict[str, Any] = {"pca_log2_k": ae_log2_k}
                    self._populate_ae_point(ae_payload, ae_splits)
                    self.run.log(ae_payload)

            if rows:
                table = self._wandb.Table(columns=PCA_TABLE_COLUMNS, data=rows)
                self.run.log({"pca_log2_k": float(math.log2(ae_k)), "pca_vs_ae/table": table})

            summary_updates: dict[str, Any] = {"ae_k": int(ae_k)}
            for split in SPLITS:
                if split in ae_splits:
                    suf = _metric_suffix(split)
                    for mkey in ("loss", "cos_centred", "squared_error", "cos"):
                        val = _opt_float(ae_splits[split].get(mkey))
                        if val is not None:
                            summary_updates[f"ae/{mkey}{suf}"] = val
            if ae_k in pca_by_k and "all" in pca_by_k[ae_k]:
                for mkey in ("loss", "cos_centred", "squared_error", "cos"):
                    val = _opt_float(pca_by_k[ae_k]["all"].get(mkey))
                    if val is not None:
                        summary_updates[f"pca_k{ae_k}/{mkey}"] = val
            self.run.summary.update(summary_updates)

        plot_payload: dict[str, Any] = {}
        if overview_png is not None and Path(overview_png).exists():
            plot_payload["plots/training_overview"] = self._wandb.Image(str(overview_png))
        if pca_png is not None and Path(pca_png).exists():
            plot_payload["plots/pca_vs_ae"] = self._wandb.Image(str(pca_png))
        if plot_payload:
            self.run.log(plot_payload)

    @staticmethod
    def _populate_ae_point(payload: dict[str, Any], ae_splits: dict[str, dict[str, Any]]) -> None:
        for split in SPLITS:
            if split not in ae_splits:
                continue
            m = ae_splits[split]
            suf = _metric_suffix(split)
            for mkey in ("loss", "cos_centred", "squared_error", "cos"):
                val = _opt_float(m.get(mkey))
                if val is not None:
                    payload[f"pca_vs_ae/ae/{mkey}{suf}"] = val

    def summary(self, metrics_dict: dict[str, Any]) -> None:
        if self.run is not None and metrics_dict:
            self.run.summary.update(metrics_dict)

    def log_dyn_epoch(self, epoch: int, epoch_payload: dict[str, Any]) -> None:
        """Log curated Stage-2 topic-prefixed scalar curves against ``epoch``."""
        if self.run is None:
            return
        payload: dict[str, Any] = {"epoch": int(epoch)}
        for key in DYN_WANDB_EPOCH_KEYS:
            if key in epoch_payload:
                fval = _opt_float(epoch_payload[key])
                if fval is not None:
                    payload[key] = fval
        self.run.log(payload)

    def log_dyn_final(
        self,
        horizon_val: dict[str, Any] | None = None,
        horizon_png: str | Path | None = None,
        overview_png: str | Path | None = None,
        video_paths: list[str | Path] | None = None,
        summary_metrics: dict[str, Any] | None = None,
    ) -> None:
        """Log Stage-2 final horizon table, figures, qualitative PCA videos, and summary metrics."""
        if self.run is None:
            return

        payload: dict[str, Any] = {}
        if horizon_val:
            variants_node = horizon_val.get("variants", {})
            rows: list[list[Any]] = []
            fps = float(horizon_val.get("fps", 15.0))
            for variant_name in ("pred", "pred_renorm", "persist", "ae_recon", "oracle_geo"):
                v_node = variants_node.get(variant_name, {})
                per_step = v_node.get("per_step", {})
                for h_key in sorted(per_step.keys(), key=lambda x: int(x)):
                    h_int = int(h_key)
                    step_m = per_step[h_key]
                    for split in ("all", "moving", "object", "static"):
                        rows.append(
                            [
                                h_int,
                                float(h_int) / fps,
                                variant_name,
                                split,
                                _opt_float(step_m.get(f"latent_mse/{split}")),
                                _opt_float(step_m.get(f"latent_cos/{split}")),
                                _opt_float(step_m.get(f"cos_centred/{split}")),
                                _opt_float(step_m.get(f"cos/{split}")),
                                _opt_float(step_m.get(f"dec_l2/{split}")),
                            ]
                        )
            if rows:
                payload["horizon/table"] = self._wandb.Table(columns=HORIZON_TABLE_COLUMNS, data=rows)

        if horizon_png is not None and Path(horizon_png).exists():
            payload["plots/horizon_profile"] = self._wandb.Image(str(horizon_png))
        if overview_png is not None and Path(overview_png).exists():
            payload["plots/training_overview"] = self._wandb.Image(str(overview_png))
        if video_paths:
            videos = [
                self._wandb.Video(str(p), caption=Path(p).stem, format="mp4")
                for p in video_paths
                if Path(p).is_file()
            ]
            if videos:
                payload["eval/videos"] = videos

        if summary_metrics:
            payload.update(self._final_results_payload(summary_metrics))

        if payload:
            self.run.log(payload)
        if summary_metrics:
            # baseline/* are constants of the dataset, not of the run: they are drawn as
            # reference lines and kept in `final/results` / horizon_val.json instead.
            self.summary({k: v for k, v in summary_metrics.items() if not k.startswith("baseline/")})

    def _final_results_payload(self, summary_metrics: dict[str, Any]) -> dict[str, Any]:
        """Bar charts + one long-format table for the end-of-training comparisons.

        The summary scalars carry no history, so W&B cannot draw them as line plots;
        logging them as tables gives each comparison a chart that renders in any workspace.
        """
        payload: dict[str, Any] = {}
        all_rows: list[list[Any]] = []
        for name, title, entries in dyn_final_comparisons():
            rows = [
                [variant, float(summary_metrics[key])]
                for variant, key in entries
                if _opt_float(summary_metrics.get(key)) is not None
            ]
            if not rows:
                continue
            table = self._wandb.Table(columns=["variant", "value"], data=rows)
            payload[f"final/{name}"] = self._wandb.plot.bar(table, "variant", "value", title=title)
            all_rows.extend([name, variant, value] for variant, value in rows)
        if all_rows:
            payload[FINAL_RESULTS_KEY] = self._wandb.Table(columns=FINAL_RESULTS_COLUMNS, data=all_rows)
        return payload

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()


def _build_runset_settings(ws: Any, stage: str, group: str | None = None) -> Any | None:
    """Build defensive RunsetSettings filtering runs by group or stage."""
    if not hasattr(ws, "RunsetSettings"):
        return None
    try:
        if group:
            expr = f"Group == '{group}'"
        else:
            expr = f"Config('stage') == '{stage}'"
        return ws.RunsetSettings(filters=expr)
    except Exception:
        try:
            if group and hasattr(ws, "Filters") and hasattr(ws, "Metric"):
                return ws.RunsetSettings(filters=ws.Metric("Group") == group)
            if hasattr(ws, "Config"):
                return ws.RunsetSettings(filters=ws.Config("stage") == stage)
        except Exception:
            return None
    return None


def _system_panels(wr: Any) -> list[Any]:
    """Explicit built-in W&B hardware metric panels (kept collapsed in System logs)."""
    return [
        wr.LinePlot(title="GPU Utilization (%)", x="Step", y=["system.gpu.0.gpu"]),
        wr.LinePlot(title="GPU Memory Allocated (%)", x="Step", y=["system.gpu.0.memoryAllocated"]),
        wr.LinePlot(title="CPU Utilization (%)", x="Step", y=["system.cpu"]),
        wr.LinePlot(title="System Memory (%)", x="Step", y=["system.memory"]),
    ]


def _media_panel(wr: Any, title: str, media_keys: list[str]) -> Any | None:
    """Create a MediaBrowser panel defensively across wandb_workspaces versions."""
    if not hasattr(wr, "MediaBrowser"):
        return None
    for kwargs in (
        {"title": title, "media_keys": media_keys},
        {"media_keys": media_keys},
        {},
    ):
        try:
            return wr.MediaBrowser(**kwargs)
        except Exception:
            continue
    return None


_LINE_PLOT_VIEW_TYPE = "Run History Line Plot"


def _color_multi_metric_line_plots(node: Any) -> None:
    """Turn on "Color metrics" for every line plot that shows more than one metric.

    wandb_workspaces does not expose the panel flag (`colorEachMetricDifferently`),
    so it is written into the serialized view spec instead.
    """
    if isinstance(node, dict):
        config = node.get("config")
        if node.get("viewType") == _LINE_PLOT_VIEW_TYPE and isinstance(config, dict):
            if len(config.get("metrics") or []) > 1:
                config["colorEachMetricDifferently"] = True
        for value in node.values():
            _color_multi_metric_line_plots(value)
    elif isinstance(node, list):
        for value in node:
            _color_multi_metric_line_plots(value)


@contextlib.contextmanager
def _inject_line_plot_colors(ws: Any):
    """While saving, post-process the view spec JSON that wandb_workspaces uploads."""
    import wandb_workspaces.workspaces.internal as ws_internal

    spec_cls = ws_internal.WorkspaceViewspec
    original = spec_cls.model_dump_json

    def model_dump_json(self, *args, **kwargs):
        spec = json.loads(original(self, *args, **kwargs))
        _color_multi_metric_line_plots(spec)
        return json.dumps(spec)

    spec_cls.model_dump_json = model_dump_json
    try:
        yield
    finally:
        spec_cls.model_dump_json = original


_ALL_VIEWS_QUERY = """
query ProjectViews($entityName: String, $name: String, $viewType: String) {
    project(name: $name, entityName: $entityName) {
        allViews(viewType: $viewType) {
            edges { node { id name displayName updatedAt } }
        }
    }
}
"""


def _reuse_existing_view(workspace: Any, entity: str, project: str, workspace_name: str) -> None:
    """Point `workspace` at the latest saved view with the same display name.

    A fresh `ws.Workspace(...)` has no internal name, so `save()` would create a new view
    on every training run. Reusing the existing view's name/id makes `save()` update it.
    """
    try:
        import wandb
        from wandb_workspaces.workspaces._api import execute_graphql

        res = execute_graphql(
            wandb.Api(),
            _ALL_VIEWS_QUERY,
            {"entityName": entity, "name": project, "viewType": "project-view"},
        )
        edges = ((res or {}).get("project") or {}).get("allViews", {}).get("edges", [])
        matches = [
            e["node"]
            for e in edges
            if e["node"].get("displayName") == workspace_name
            and not str(e["node"].get("name", "")).startswith("nw-nwuser")
        ]
        if not matches:
            return
        latest = max(matches, key=lambda n: n.get("updatedAt") or "")
        workspace._internal_name = latest["name"]
        workspace._internal_id = latest["id"]
        workspace._internal_updated_at = latest.get("updatedAt")
    except Exception as exc:
        warnings.warn(f"Could not look up existing W&B view '{workspace_name}': {exc}", RuntimeWarning)


def _save_workspace(
    ws: Any,
    entity: str,
    project: str,
    workspace_name: str,
    sections: list[Any],
    runset_settings: Any | None = None,
) -> Any:
    kwargs: dict[str, Any] = {
        "entity": entity,
        "project": project,
        "name": workspace_name,
        "sections": sections,
    }
    if runset_settings is not None:
        kwargs["runset_settings"] = runset_settings
    try:
        workspace = ws.Workspace(**kwargs)
    except TypeError:
        kwargs.pop("runset_settings", None)
        workspace = ws.Workspace(**kwargs)
    _reuse_existing_view(workspace, entity, project, workspace_name)
    with _inject_line_plot_colors(ws):
        workspace.save()
    return workspace


def setup_workspace_view(
    entity: str,
    project: str,
    workspace_name: str = "AE Feature Fusion",
    stage: str = "ae",
    group: str | None = None,
) -> Any:
    """Create or update the W&B Workspace View with the exact 4-section layout."""
    try:
        import wandb_workspaces.reports.v2 as wr
        import wandb_workspaces.workspaces as ws

        combined_panels = [
            wr.LinePlot(title="loss", x="epoch", y=["train/loss", "val/loss"]),
            wr.LinePlot(
                title="cos_centred",
                x="epoch",
                y=[
                    "train/cos_centred",
                    "val/cos_centred",
                    "val/cos_centred/object",
                    "val/cos_centred/gripper",
                    "val/cos_centred/rest",
                ],
            ),
            wr.LinePlot(title="squared_error", x="epoch", y=["train/squared_error", "val/squared_error"]),
            wr.LinePlot(title="cos", x="epoch", y=["train/cos", "val/cos", "val/cos_mean_baseline"]),
            wr.LinePlot(title="lr", x="global_step", y=["step/lr"]),
        ]
        overview_media = _media_panel(wr, "Training Overview Plot", ["plots/training_overview"])
        if overview_media is not None:
            combined_panels.append(overview_media)

        individual_panels = [
            wr.LinePlot(title="train/loss", x="epoch", y=["train/loss"]),
            wr.LinePlot(title="train/cos_centred", x="epoch", y=["train/cos_centred"]),
            wr.LinePlot(title="train/squared_error", x="epoch", y=["train/squared_error"]),
            wr.LinePlot(title="train/cos", x="epoch", y=["train/cos"]),
            wr.LinePlot(title="val/loss", x="epoch", y=["val/loss"]),
            wr.LinePlot(
                title="val/cos_centred",
                x="epoch",
                y=[
                    "val/cos_centred",
                    "val/cos_centred/object",
                    "val/cos_centred/gripper",
                    "val/cos_centred/rest",
                ],
            ),
            wr.LinePlot(title="val/squared_error", x="epoch", y=["val/squared_error"]),
            wr.LinePlot(title="val/cos", x="epoch", y=["val/cos", "val/cos_mean_baseline"]),
        ]

        pca_panels = [
            wr.LinePlot(
                title="pca_vs_ae/loss",
                x="pca_log2_k",
                y=[
                    "pca_vs_ae/pca/loss",
                    "pca_vs_ae/pca/loss/object",
                    "pca_vs_ae/pca/loss/gripper",
                    "pca_vs_ae/pca/loss/rest",
                    "pca_vs_ae/ae/loss",
                    "pca_vs_ae/ae/loss/object",
                    "pca_vs_ae/ae/loss/gripper",
                    "pca_vs_ae/ae/loss/rest",
                ],
            ),
            wr.LinePlot(
                title="pca_vs_ae/cos_centred",
                x="pca_log2_k",
                y=[
                    "pca_vs_ae/pca/cos_centred",
                    "pca_vs_ae/pca/cos_centred/object",
                    "pca_vs_ae/pca/cos_centred/gripper",
                    "pca_vs_ae/pca/cos_centred/rest",
                    "pca_vs_ae/ae/cos_centred",
                    "pca_vs_ae/ae/cos_centred/object",
                    "pca_vs_ae/ae/cos_centred/gripper",
                    "pca_vs_ae/ae/cos_centred/rest",
                ],
            ),
            wr.LinePlot(
                title="pca_vs_ae/squared_error",
                x="pca_log2_k",
                y=[
                    "pca_vs_ae/pca/squared_error",
                    "pca_vs_ae/pca/squared_error/object",
                    "pca_vs_ae/pca/squared_error/gripper",
                    "pca_vs_ae/pca/squared_error/rest",
                    "pca_vs_ae/ae/squared_error",
                    "pca_vs_ae/ae/squared_error/object",
                    "pca_vs_ae/ae/squared_error/gripper",
                    "pca_vs_ae/ae/squared_error/rest",
                ],
            ),
            wr.LinePlot(
                title="pca_vs_ae/cos",
                x="pca_log2_k",
                y=[
                    "pca_vs_ae/pca/cos",
                    "pca_vs_ae/pca/cos/object",
                    "pca_vs_ae/pca/cos/gripper",
                    "pca_vs_ae/pca/cos/rest",
                    "pca_vs_ae/ae/cos",
                    "pca_vs_ae/ae/cos/object",
                    "pca_vs_ae/ae/cos/gripper",
                    "pca_vs_ae/ae/cos/rest",
                ],
            ),
            wr.LinePlot(
                title="pca_vs_ae/explained_variance",
                x="pca_log2_k",
                y=["pca_vs_ae/pca/explained_variance"],
            ),
        ]
        pca_media = _media_panel(wr, "PCA vs AE Figure", ["plots/pca_vs_ae"])
        if pca_media is not None:
            pca_panels.append(pca_media)

        sections = [
            ws.Section(name="Combined plots", panels=combined_panels, is_open=True),
            ws.Section(name="Individual plots", panels=individual_panels, is_open=True),
            ws.Section(name="PCA comparison (pca_vs_ae)", panels=pca_panels, is_open=True),
            ws.Section(name="System logs", panels=_system_panels(wr), is_open=False),
        ]

        runset_settings = _build_runset_settings(ws, stage=stage, group=group)
        return _save_workspace(
            ws,
            entity=entity,
            project=project,
            workspace_name=workspace_name,
            sections=sections,
            runset_settings=runset_settings,
        )
    except Exception as exc:
        warnings.warn(f"Failed to set up W&B workspace view '{workspace_name}': {exc}", RuntimeWarning)
        return None


def setup_dyn_workspace_view(
    entity: str,
    project: str,
    workspace_name: str = "Dynamics Feature Fusion",
    group: str | None = None,
) -> Any:
    """Create or update the Stage-2 Dynamics W&B Workspace View with focused 4-section layout."""
    try:
        import wandb_workspaces.reports.v2 as wr
        import wandb_workspaces.workspaces as ws

        overview_panels = [
            wr.LinePlot(title="train_loss", x="epoch", y=["train/loss"]),
            wr.LinePlot(
                title="overfitting_weighted_mse",
                x="epoch",
                y=["train_eval/feat_weighted", "latent_mse/feat_weighted", "latent_mse/persist_feat_weighted"],
            ),
            wr.LinePlot(
                title="latent_mse_vs_persist",
                x="epoch",
                y=[
                    "latent_mse/moving",
                    "latent_mse/persist_moving",
                    "latent_mse/object",
                    "latent_mse/persist_object",
                ],
            ),
            wr.LinePlot(
                title="horizon_decay_moving",
                x="epoch",
                y=[
                    "horizon/h1_moving",
                    "horizon/h6_moving",
                    "horizon/h11_moving",
                    "horizon/persist_h1_moving",
                    "horizon/persist_h6_moving",
                    "horizon/persist_h11_moving",
                ],
            ),
            wr.LinePlot(
                title="horizon_decay_object",
                x="epoch",
                y=[
                    "horizon/h1_object",
                    "horizon/h6_object",
                    "horizon/h11_object",
                    "horizon/persist_h1_object",
                    "horizon/persist_h6_object",
                    "horizon/persist_h11_object",
                ],
            ),
            wr.LinePlot(
                title="decoded_cos_centred_vs_baselines",
                x="epoch",
                y=[
                    "decoded/cos_centred_moving",
                    "train_eval/cos_centred_moving",
                    "decoded/persist_cos_centred_moving",
                    "decoded/ae_recon_cos_centred_moving",
                ],
            ),
            wr.LinePlot(
                title="latent_direction",
                x="epoch",
                y=[
                    "latent_health/cos_all",
                    "latent_health/cos_moving",
                    "latent_health/cos_static",
                    "latent_health/cos_object",
                    "latent_health/persist_cos_moving",
                    "latent_health/persist_cos_object",
                ],
            ),
            wr.LinePlot(
                title="latent_norm_mean",
                x="epoch",
                y=[
                    "latent_health/norm_h1_moving",
                    "latent_health/norm_h11_moving",
                    "latent_health/norm_h11_occupied",
                    "latent_health/norm_h11_empty",
                ],
            ),
        ]

        horizon_panels: list[Any] = []
        for title, keys in (
            ("Horizon Profile Figure", ["plots/horizon_profile"]),
            ("Training Overview Figure", ["plots/training_overview"]),
            ("Qualitative PCA RGB Rollout Videos", ["eval/videos"]),
        ):
            panel = _media_panel(wr, title, keys)
            if panel is not None:
                horizon_panels.append(panel)

        diagnostic_panels = [
            wr.LinePlot(
                title="latent_mse_regions",
                x="epoch",
                y=[
                    "latent_mse/feat_weighted",
                    "latent_mse/feat",
                    "latent_mse/all",
                    "latent_mse/moving",
                    "latent_mse/static",
                    "latent_mse/object",
                    "latent_mse/newly_occupied",
                    "latent_mse/vacated",
                    "latent_mse/empty_static",
                ],
            ),
            wr.LinePlot(
                title="overfitting_motion",
                x="epoch",
                y=[
                    "train_eval/feat_moving",
                    "latent_mse/moving",
                    "train_eval/feat_object",
                    "latent_mse/object",
                    "latent_mse/persist_moving",
                    "latent_mse/persist_object",
                ],
            ),
            wr.LinePlot(
                title="decoded_cos_centred_regions",
                x="epoch",
                y=[
                    "decoded/cos_centred",
                    "decoded/cos_centred_moving",
                    "decoded/cos_centred_static",
                    "decoded/cos_centred_object",
                    "decoded/cos_centred_newly_occupied",
                    "decoded/cos_centred_h11_moving",
                ],
            ),
            wr.LinePlot(
                title="decoded_raw_vs_renorm",
                x="epoch",
                y=[
                    "decoded/cos_centred_moving",
                    "decoded/cos_centred_renorm_moving",
                    "decoded/cos_centred_object",
                    "decoded/cos_centred_renorm_object",
                    "decoded/persist_cos_centred_moving",
                    "decoded/ae_recon_cos_centred_moving",
                    "decoded/persist_cos_centred_object",
                    "decoded/ae_recon_cos_centred_object",
                ],
            ),
            wr.LinePlot(
                title="decoded_cos_raw",
                x="epoch",
                y=[
                    "decoded/cos_moving",
                    "decoded/persist_cos_moving",
                    "decoded/ae_recon_cos_moving",
                    "decoded/cos_mean_baseline",
                ],
            ),
            wr.LinePlot(
                title="decoded_l2",
                x="epoch",
                y=[
                    "decoded/dec_l2_all",
                    "decoded/dec_l2_moving",
                    "decoded/dec_l2_object",
                    "decoded/persist_dec_l2_moving",
                    "decoded/persist_dec_l2_object",
                    "decoded/ae_recon_dec_l2_moving",
                    "decoded/ae_recon_dec_l2_object",
                ],
            ),
            wr.LinePlot(title="backbone_drift", x="epoch", y=["opt/backbone_drift"]),
            wr.LinePlot(title="curriculum", x="epoch", y=["opt/max_ar"]),
            wr.LinePlot(title="lr", x="global_step", y=["step/lr"]),
        ]

        # End-of-training comparisons are logged as bar charts (`final/<name>`) and one
        # long-format table (`final/results`) by WandbTracker.log_dyn_final.
        final_panels: list[Any] = [
            wr.CustomChart(
                query={"summaryTable": {"tableKey": f"final/{name}_table"}},
                chart_name="wandb/bar/v0",
                chart_fields={"label": "variant", "value": "value"},
                chart_strings={"title": title},
            )
            for name, title, _ in dyn_final_comparisons()
        ]
        if hasattr(wr, "WeavePanelSummaryTable"):
            final_panels.append(wr.WeavePanelSummaryTable(table_name=FINAL_RESULTS_KEY))

        sections = [
            ws.Section(name="Overview", panels=overview_panels, is_open=True),
            ws.Section(name="Final results (best vs baselines)", panels=final_panels, is_open=True),
            ws.Section(name="Horizon Profile & Qualitative PCA Rollout Videos", panels=horizon_panels, is_open=True),
            ws.Section(name="Detailed Diagnostics", panels=diagnostic_panels, is_open=False),
            ws.Section(name="System logs", panels=_system_panels(wr), is_open=False),
        ]

        runset_settings = _build_runset_settings(ws, stage="dyn", group=group)
        return _save_workspace(
            ws,
            entity=entity,
            project=project,
            workspace_name=workspace_name,
            sections=sections,
            runset_settings=runset_settings,
        )
    except Exception as exc:
        warnings.warn(f"Failed to set up W&B workspace view '{workspace_name}': {exc}", RuntimeWarning)
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="W&B workspace view setup utility")
    parser.add_argument("--setup-workspace", action="store_true", help="Create/update the W&B workspace view")
    parser.add_argument("--stage", choices=("ae", "dyn"), default="ae", help="Workspace layout stage")
    parser.add_argument("--entity", default=os.environ.get("WANDB_ENTITY", "bcoispeau-ethz"))
    parser.add_argument("--project", default=os.environ.get("WANDB_PROJECT", "feature-3dws"))
    parser.add_argument("--workspace-name", default=None)
    parser.add_argument("--group", default=None, help="Optional W&B group filter")
    args = parser.parse_args()

    if args.setup_workspace:
        if args.stage == "dyn":
            ws_name = args.workspace_name or "Dynamics Feature Fusion"
            ws_obj = setup_dyn_workspace_view(args.entity, args.project, workspace_name=ws_name, group=args.group)
        else:
            ws_name = args.workspace_name or "AE Feature Fusion"
            ws_obj = setup_workspace_view(args.entity, args.project, workspace_name=ws_name, stage="ae", group=args.group)
        if ws_obj is None:
            print("[wandb_utils] workspace setup skipped or failed (see warning)", flush=True)
        else:
            print(f"[wandb_utils] workspace '{ws_name}' saved for {args.entity}/{args.project}", flush=True)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
