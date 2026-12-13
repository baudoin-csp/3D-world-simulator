"""Structured Hugging Face Hub uploader for feature stats, Stage-1 AE, and Stage-2 Dynamics runs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

try:
    from . import config_utils
except ImportError:
    try:
        import config_utils
    except ImportError:
        config_utils = None

DEFAULT_REPO_ID = "research-cvg/droid-3dws-checkpoints"
DEFAULT_REPO_TYPE = "model"

STATS_REQUIRED_FILES = ("stats.npz", "stats.json")
AE_REQUIRED_FILES = (
    "config.yaml",
    "metrics.jsonl",
    "pca_val.json",
    "checkpoints/best.pth",
    "checkpoints/latest.pth",
    "plots/training_overview.png",
    "plots/pca_vs_ae.png",
)
DYN_REQUIRED_FILES = (
    "config.yaml",
    "metrics.jsonl",
    "horizon_val.json",
    "checkpoints/best.pth",
    "checkpoints/latest.pth",
)


def _flatten_overrides(raw_sets: Any) -> list[str]:
    if not raw_sets:
        return []
    out: list[str] = []
    for item in raw_sets:
        if isinstance(item, list):
            out.extend(item)
        else:
            out.append(str(item))
    return out


def _extract_axis_names(cfg: dict[str, Any]) -> tuple[str, str, str, str, int]:
    task = cfg.get("task", {})
    task_name = task.get("name", "droid_cup_bowl") if isinstance(task, dict) else str(task or "droid_cup_bowl")
    fusion = cfg.get("fusion", {})
    fusion_name = fusion.get("mode", fusion.get("name", "no_fusion")) if isinstance(fusion, dict) else str(fusion or "no_fusion")
    stage = str(cfg.get("stage", "ae"))
    feat = cfg.get("feature", cfg.get("features", {}))
    feat_model = str(feat.get("model", cfg.get("feature_model", "vino")) if isinstance(feat, dict) else "vino")
    feat_zoom = int(feat.get("zoom", cfg.get("feature_zoom", 7)) if isinstance(feat, dict) else 7)
    return task_name, fusion_name, stage, feat_model, feat_zoom


def _resolve_paths_from_cfg(
    mode: str,
    cfg: dict[str, Any],
    exp_root: str | Path | None = None,
    run_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
) -> tuple[Path, str]:
    task_name, fusion_name, stage, feat_model, feat_zoom = _extract_axis_names(cfg)
    root = exp_root or os.environ.get("EXP_ROOT") or cfg.get("paths", {}).get("exp_root")

    if mode == "stats":
        if config_utils is not None and hasattr(config_utils, "hf_stats_prefix"):
            remote_prefix = config_utils.hf_stats_prefix(cfg)
        else:
            remote_prefix = f"stats/{task_name}/{feat_model}_zoom{feat_zoom}"

        if stats_dir is not None:
            local_dir = Path(stats_dir)
        elif config_utils is not None and hasattr(config_utils, "resolve_stats_dir") and root is not None:
            local_dir = Path(config_utils.resolve_stats_dir(cfg, exp_root=root))
        elif root is not None:
            local_dir = Path(root) / remote_prefix
        else:
            raise ValueError("Provide --stats-dir or --exp-root (or EXP_ROOT) for mode='stats'")
        return local_dir, str(remote_prefix).strip("/")

    if mode in ("ae", "dyn"):
        if config_utils is not None and hasattr(config_utils, "build_run_name"):
            run_name = config_utils.build_run_name(cfg)
        else:
            feat = cfg.get("feature", cfg.get("features", {}))
            feat_k = int(feat.get("k", cfg.get("ae", {}).get("k", cfg.get("feat_k", 8))) if isinstance(feat, dict) else 8)
            seed = int(cfg.get("seed", 42))
            run_name = f"{stage}__{fusion_name}__{task_name}__{feat_model}_zoom{feat_zoom}_k{feat_k}__seed{seed}"

        if config_utils is not None and hasattr(config_utils, "hf_run_prefix"):
            remote_prefix = config_utils.hf_run_prefix(cfg, run_name=run_name)
        else:
            remote_prefix = f"experiments/{task_name}/{fusion_name}/{stage}/{run_name}"

        if run_dir is not None:
            local_dir = Path(run_dir)
        elif config_utils is not None and hasattr(config_utils, "resolve_run_dir") and root is not None:
            local_dir = Path(config_utils.resolve_run_dir(cfg, exp_root=root, run_name=run_name))
        elif root is not None:
            local_dir = Path(root) / remote_prefix
        else:
            raise ValueError(f"Provide --run-dir or --exp-root (or EXP_ROOT) for mode={mode!r}")
        return local_dir, str(remote_prefix).strip("/")

    raise ValueError(f"Unsupported upload mode: {mode!r} (expected 'stats', 'ae', or 'dyn')")


def collect_upload_plan(
    mode: str,
    local_dir: str | Path,
    remote_prefix: str,
) -> list[tuple[Path, str]]:
    """Build and validate a strict list of (local_path, remote_path) tuples for upload."""
    local_root = Path(local_dir)
    if not local_root.is_dir():
        raise FileNotFoundError(f"Local upload directory does not exist: {local_root}")

    if mode == "stats":
        rel_paths = list(STATS_REQUIRED_FILES)
    elif mode == "ae":
        rel_paths = list(AE_REQUIRED_FILES)
        plots_dir = local_root / "plots"
        if plots_dir.is_dir():
            for p in sorted(plots_dir.glob("*.png")):
                if p.is_file() and not p.name.endswith(".tmp"):
                    rel = f"plots/{p.name}"
                    if rel not in rel_paths:
                        rel_paths.append(rel)
    elif mode == "dyn":
        rel_paths = list(DYN_REQUIRED_FILES)
        plots_dir = local_root / "plots"
        if plots_dir.is_dir():
            for p in sorted(plots_dir.glob("*.png")):
                if p.is_file() and not p.name.endswith(".tmp"):
                    rel = f"plots/{p.name}"
                    if rel not in rel_paths:
                        rel_paths.append(rel)
        videos_dir = local_root / "eval" / "videos"
        if videos_dir.is_dir():
            for p in sorted(videos_dir.glob("*.mp4")):
                if p.is_file() and not p.name.endswith(".tmp"):
                    rel = f"eval/videos/{p.name}"
                    if rel not in rel_paths:
                        rel_paths.append(rel)
    else:
        raise ValueError(f"Unsupported upload mode: {mode!r} (expected 'stats', 'ae', or 'dyn')")

    prefix = str(remote_prefix).strip("/")
    plan: list[tuple[Path, str]] = []
    for rel in rel_paths:
        local_path = local_root / rel
        if not local_path.is_file():
            raise FileNotFoundError(f"Required upload file missing: {local_path}")
        if local_path.stat().st_size <= 0:
            raise ValueError(f"Required upload file is empty: {local_path}")
        remote_path = f"{prefix}/{rel}" if prefix else rel
        plan.append((local_path, remote_path))

    return plan


def upload_plan(
    plan: list[tuple[Path, str]],
    repo_id: str,
    repo_type: str = DEFAULT_REPO_TYPE,
    commit_message: str | None = None,
    dry_run: bool = False,
) -> Any:
    """Execute or dry-run an additive CommitOperationAdd upload to Hugging Face Hub."""
    if repo_type != "model":
        raise ValueError(f"Invalid HF repo_type={repo_type!r}: must be 'model', never 'dataset'")
    if not plan:
        raise ValueError("Upload plan is empty")

    msg = commit_message or "Upload feature fusion artifacts"

    if dry_run:
        print(f"[dry-run] repo_id={repo_id} repo_type={repo_type} commit_message={msg!r}")
        for local_path, remote_path in plan:
            print(f"  {local_path} -> {remote_path}")
        return None

    from huggingface_hub import CommitOperationAdd, HfApi

    operations = [
        CommitOperationAdd(path_in_repo=str(remote_path), path_or_fileobj=str(local_path))
        for local_path, remote_path in plan
    ]
    api = HfApi()
    return api.create_commit(
        repo_id=repo_id,
        repo_type=repo_type,
        operations=operations,
        commit_message=msg,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload feature stats, AE, or Dyn run artifacts to Hugging Face Hub")
    parser.add_argument("--mode", required=True, choices=("stats", "ae", "dyn"))
    parser.add_argument("--config", default=None, help="Path to run YAML config")
    parser.add_argument("--set", action="append", nargs="+", default=None, metavar="KEY=VAL", help="Config override key=value")
    parser.add_argument("--exp-root", default=None, help="Experiment scratch root (defaults to $EXP_ROOT)")
    parser.add_argument("--run-dir", default=None, help="Explicit run directory (overrides config path)")
    parser.add_argument("--stats-dir", default=None, help="Explicit stats directory (overrides config path)")
    parser.add_argument("--dry-run", action="store_true", help="Print planned uploads without calling HfApi")
    parser.add_argument("--commit-message", default=None, help="Custom Hugging Face commit message")
    args = parser.parse_args()

    overrides = config_utils._flatten_overrides(args.set) if (config_utils is not None and hasattr(config_utils, "_flatten_overrides")) else _flatten_overrides(args.set)
    if args.config is not None:
        if config_utils is None:
            raise ImportError("config_utils is required when --config is passed")
        cfg = config_utils.load_config(args.config, overrides=overrides)
    else:
        cfg = {"hf": {"repo_id": DEFAULT_REPO_ID, "repo_type": DEFAULT_REPO_TYPE}}

    hf_cfg = cfg.get("hf", {})
    repo_id = hf_cfg.get("repo_id", DEFAULT_REPO_ID)
    repo_type = hf_cfg.get("repo_type", DEFAULT_REPO_TYPE)
    if repo_type != "model":
        raise ValueError(f"Invalid hf.repo_type={repo_type!r}: must be 'model', never 'dataset'")

    local_dir, remote_prefix = _resolve_paths_from_cfg(
        args.mode,
        cfg,
        exp_root=args.exp_root,
        run_dir=args.run_dir,
        stats_dir=args.stats_dir,
    )
    plan = collect_upload_plan(args.mode, local_dir, remote_prefix)
    msg = args.commit_message or f"Upload {args.mode}: {remote_prefix}"
    upload_plan(plan, repo_id=repo_id, repo_type=repo_type, commit_message=msg, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
