"""Configuration loading, `extends:` inheritance, naming, provenance, and CLI query utilities."""
from __future__ import annotations

import argparse
import copy
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS_ROOT = Path(__file__).resolve().parents[1]

QUERY_CHOICES = (
    "run_name",
    "rel_exp_dir",
    "rel_stats_dir",
    "parent_ae_run",
    "rel_parent_ae_dir",
    "dataset",
    "hf_repo",
    "hf_repo_type",
    "wandb_group",
    "base_ae_relpath",
    "base_dyn_relpath",
)

STAGE_2_DEFAULTS: dict[str, Any] = {
    "future_geo": "pred",
    "init_mode": "init_expand",
    "object_alpha": 20.0,
    "ar_schedule_name": "ar10",
    "max_hist_noise": 0.4,
    "rollout_renorm": "off",
    "discount": 0.95,
    "lr_schedule": "const",
    "n_epochs": 150,
    "base_dyn": "dyn_100pct",
    "base_dyn_checkpoint": "latest.pth",
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a deep copy of ``base``."""
    merged: dict[str, Any] = copy.deepcopy(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _resolve_config_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.exists():
        return candidate.resolve()
    for root in (REPO_ROOT, EXPERIMENTS_ROOT):
        rooted = root / candidate
        if rooted.exists():
            return rooted.resolve()
    return candidate.resolve()


def load_yaml_with_extends(path: str | Path, _seen: set[Path] | None = None) -> dict[str, Any]:
    """Load a YAML file, resolving recursive ``extends:`` chains relative to each file's directory."""
    resolved = _resolve_config_path(path)
    seen = set() if _seen is None else set(_seen)
    if resolved in seen:
        raise ValueError(f"Cyclic extends detected while loading {resolved}")
    seen.add(resolved)

    with open(resolved, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {resolved} must contain a YAML mapping at top level")

    extends = data.pop("extends", None)
    if not extends:
        return data

    if isinstance(extends, (str, Path)):
        parents: list[str | Path] = [extends]
    elif isinstance(extends, list):
        parents = extends
    else:
        raise ValueError(f"'extends' in {resolved} must be a path string or list of paths")

    merged: dict[str, Any] = {}
    for parent in parents:
        parent_path = Path(parent)
        if not parent_path.is_absolute():
            parent_path = resolved.parent / parent_path
        merged = deep_merge(merged, load_yaml_with_extends(parent_path, _seen=seen))
    return deep_merge(merged, data)


def apply_overrides(cfg: dict[str, Any], overrides: Iterable[str] | None) -> dict[str, Any]:
    """Apply ``a.b=val`` overrides (parsed with ``yaml.safe_load``) onto a deep copy of ``cfg``."""
    out = copy.deepcopy(cfg)
    if not overrides:
        return out
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must have form key=value, got: {item!r}")
        key_path, raw_val = item.split("=", 1)
        keys = [k.strip() for k in key_path.split(".") if k.strip()]
        if not keys:
            raise ValueError(f"Empty key in override: {item!r}")
        parsed_val = yaml.safe_load(raw_val)
        cursor: dict[str, Any] = out
        for part in keys[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[keys[-1]] = parsed_val
    return out


def load_stage_defaults(stage: str = "ae") -> dict[str, Any]:
    """Load the base defaults YAML for ``stage`` (falling back to Stage-2 defaults if YAML is absent)."""
    defaults_path = EXPERIMENTS_ROOT / "configs" / "defaults" / f"{stage}.yaml"
    if not defaults_path.exists() and stage == "dyn":
        return copy.deepcopy(STAGE_2_DEFAULTS)
    return load_yaml_with_extends(defaults_path)


def load_config(config_path: str | Path, overrides: Iterable[str] | None = None) -> dict[str, Any]:
    """Load a run config (resolving ``extends:``) and apply optional CLI overrides."""
    cfg = load_yaml_with_extends(config_path)
    return apply_overrides(cfg, overrides)


def _ablation_tokens_ae(cfg: dict[str, Any], defaults: dict[str, Any]) -> list[str]:
    tokens: list[str] = []

    fixed_empty = cfg.get("fixed_empty", defaults.get("fixed_empty", True))
    if fixed_empty is False:
        tokens.append("learned_empty")

    beta_val = cfg.get("beta_feat")
    beta_def = defaults.get("beta_feat")
    if beta_val is not None and beta_def is not None and float(beta_val) != float(beta_def):
        tokens.append(f"beta{float(beta_val):g}")

    centring_val = cfg.get("target_centring")
    centring_def = defaults.get("target_centring")
    if centring_val is not None and centring_def is not None and str(centring_val) != str(centring_def):
        tokens.append(str(centring_val))

    norm_val = cfg.get("latent_norm")
    norm_def = defaults.get("latent_norm")
    if norm_val is not None and norm_def is not None and str(norm_val) != str(norm_def):
        tokens.append(str(norm_val))

    noise_val = cfg.get("noise")
    noise_def = defaults.get("noise")
    if noise_val is not None and noise_def is not None and float(noise_val) != float(noise_def):
        tokens.append(f"noise{float(noise_val):.2f}")

    epochs_val = cfg.get("n_epochs")
    epochs_def = defaults.get("n_epochs")
    if epochs_val is not None and epochs_def is not None and int(epochs_val) != int(epochs_def):
        tokens.append(f"ep{int(epochs_val)}")

    base_ae_val = cfg.get("base_ae")
    base_ae_def = defaults.get("base_ae")
    if base_ae_val is not None and base_ae_def is not None and str(base_ae_val) != str(base_ae_def):
        tokens.append(f"base_{base_ae_val}")

    base_ckpt_val = cfg.get("base_ae_checkpoint")
    base_ckpt_def = defaults.get("base_ae_checkpoint")
    if base_ckpt_val is not None and base_ckpt_def is not None and str(base_ckpt_val) != str(base_ckpt_def):
        tokens.append(f"baseckpt_{Path(str(base_ckpt_val)).stem}")

    return tokens


def _ablation_tokens_dyn(cfg: dict[str, Any], defaults: dict[str, Any]) -> list[str]:
    tokens: list[str] = []

    parent_ae_tag = cfg.get("parent_ae_tag")
    if parent_ae_tag:
        tokens.append(str(parent_ae_tag))

    future_geo = cfg.get("future_geo")
    future_geo_def = defaults.get("future_geo", "pred")
    if future_geo is not None and str(future_geo) != str(future_geo_def):
        tokens.append(f"geo_{future_geo}")

    init_mode = cfg.get("init_mode")
    init_mode_def = defaults.get("init_mode", "init_expand")
    if init_mode is not None and str(init_mode) != str(init_mode_def):
        tokens.append(str(init_mode))

    alpha_val = cfg.get("object_alpha")
    alpha_def = defaults.get("object_alpha", 20.0)
    if alpha_val is not None and float(alpha_val) != float(alpha_def):
        tokens.append(f"alpha{float(alpha_val):g}")

    ar_name = cfg.get("ar_schedule_name")
    ar_name_def = defaults.get("ar_schedule_name", "ar10")
    if ar_name is not None and str(ar_name) != str(ar_name_def):
        tokens.append(str(ar_name))

    hist_noise = cfg.get("max_hist_noise")
    hist_noise_def = defaults.get("max_hist_noise", 0.4)
    if hist_noise is not None and float(hist_noise) != float(hist_noise_def):
        tokens.append(f"histnoise{float(hist_noise):.2f}")

    renorm = cfg.get("rollout_renorm")
    renorm_def = defaults.get("rollout_renorm", "off")
    if renorm is not None and str(renorm) != str(renorm_def):
        tokens.append(f"renorm_{renorm}")

    gamma = cfg.get("discount")
    gamma_def = defaults.get("discount", 0.95)
    if gamma is not None and float(gamma) != float(gamma_def):
        tokens.append(f"gamma{float(gamma):g}")

    lr_sched = cfg.get("lr_schedule")
    lr_sched_def = defaults.get("lr_schedule", "const")
    if lr_sched is not None and str(lr_sched) != str(lr_sched_def):
        tokens.append(f"lr_{lr_sched}")

    epochs_val = cfg.get("n_epochs")
    epochs_def = defaults.get("n_epochs", 150)
    if epochs_val is not None and int(epochs_val) != int(epochs_def):
        tokens.append(f"ep{int(epochs_val)}")

    base_dyn_val = cfg.get("base_dyn")
    base_dyn_def = defaults.get("base_dyn", "dyn_100pct")
    if base_dyn_val is not None and str(base_dyn_val) != str(base_dyn_def):
        tokens.append(f"basedyn_{base_dyn_val}")

    base_dyn_ckpt = cfg.get("base_dyn_checkpoint")
    base_dyn_ckpt_def = defaults.get("base_dyn_checkpoint", "latest.pth")
    if base_dyn_ckpt is not None and str(base_dyn_ckpt) != str(base_dyn_ckpt_def):
        tokens.append(f"basedynckpt_{Path(str(base_dyn_ckpt)).stem}")

    return tokens


def ablation_tokens(cfg: dict[str, Any], defaults: dict[str, Any] | None = None) -> list[str]:
    """Return ordered ablation tokens for any stage axis differing from defaults."""
    stage = str(cfg.get("stage", "ae"))
    if defaults is None:
        defaults = load_stage_defaults(stage)
    if stage == "dyn":
        return _ablation_tokens_dyn(cfg, defaults)
    return _ablation_tokens_ae(cfg, defaults)


def build_run_name(cfg: dict[str, Any], defaults: dict[str, Any] | None = None) -> str:
    """Build deterministic run name from core axes, varied ablation axes, and seed."""
    tokens = ablation_tokens(cfg, defaults=defaults)
    parts = [
        str(cfg["stage"]),
        str(cfg["fusion"]),
        str(cfg["task"]),
        f"{cfg['feature_model']}_zoom{cfg['feature_zoom']}_k{cfg['feat_k']}",
        *tokens,
        f"seed{cfg['seed']}",
    ]
    return "__".join(parts)


def build_wandb_metadata(
    cfg: dict[str, Any],
    run_name: str | None = None,
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build W&B metadata dict (entity, project, name, group, job_type, tags)."""
    if defaults is None:
        defaults = load_stage_defaults(str(cfg.get("stage", "ae")))
    resolved_name = run_name or build_run_name(cfg, defaults=defaults)
    ablations = ablation_tokens(cfg, defaults=defaults)
    wandb_cfg = cfg.get("wandb", {})
    tags = [
        str(cfg["task"]),
        str(cfg["fusion"]),
        str(cfg["stage"]),
        str(cfg["feature_model"]),
        f"zoom{cfg['feature_zoom']}",
        f"k{cfg['feat_k']}",
        *(ablations if ablations else ["baseline"]),
        f"seed{cfg['seed']}",
    ]
    return {
        "entity": wandb_cfg["entity"],
        "project": wandb_cfg["project"],
        "name": resolved_name,
        "group": f"{cfg['task']}/{cfg['fusion']}/{cfg['stage']}",
        "job_type": wandb_cfg["job_type"],
        "tags": tags,
    }


def relative_stats_dir(cfg: dict[str, Any]) -> Path:
    """Return relative directory for feature stats under EXP_ROOT / HF repo."""
    return Path("stats") / str(cfg["task"]) / f"{cfg['feature_model']}_zoom{cfg['feature_zoom']}"


def relative_experiment_dir(cfg: dict[str, Any], run_name: str | None = None) -> Path:
    """Return relative directory for an experiment run under EXP_ROOT / HF repo."""
    resolved_name = run_name or build_run_name(cfg)
    return Path("experiments") / str(cfg["task"]) / str(cfg["fusion"]) / str(cfg["stage"]) / resolved_name


def _resolve_base_ae_relpath(cfg: dict[str, Any]) -> str:
    base_ae = str(cfg.get("base_ae", "ae_run_a"))
    ckpt = str(cfg.get("base_ae_checkpoint", "best.pth"))
    rel = cfg.get("base_ae_relpath")
    if rel:
        rel_str = str(rel)
        if "{base_ae}" in rel_str or "{base_ae_checkpoint}" in rel_str:
            return rel_str.format(base_ae=base_ae, base_ae_checkpoint=ckpt)
        if rel_str != "ae_run_a/run/checkpoints/best.pth" or (base_ae == "ae_run_a" and ckpt == "best.pth"):
            return rel_str
    return f"{base_ae}/run/checkpoints/{ckpt}"


def resolve_base_ckpt_path(cfg: dict[str, Any], base_ckpt_root: str | Path) -> Path:
    """Resolve the frozen base AE checkpoint path under ``base_ckpt_root``."""
    root = Path(base_ckpt_root)
    rel = Path(_resolve_base_ae_relpath(cfg))
    direct = root / rel
    if direct.exists():
        return direct
    under_base = root / "base" / rel
    if under_base.exists():
        return under_base
    return direct


def resolve_parent_ae_run_name(cfg: dict[str, Any]) -> str:
    """Resolve parent Stage-1 AE run name from explicit config or matched core axes."""
    explicit = cfg.get("parent_ae_run")
    if explicit:
        return str(explicit)
    parent_seed = cfg.get("parent_ae_seed", 42)
    return "__".join(
        [
            "ae",
            str(cfg["fusion"]),
            str(cfg["task"]),
            f"{cfg['feature_model']}_zoom{cfg['feature_zoom']}_k{cfg['feat_k']}",
            f"seed{parent_seed}",
        ]
    )


def relative_parent_ae_dir(cfg: dict[str, Any]) -> Path:
    """Return relative directory for the parent Stage-1 AE run under EXP_ROOT / HF repo."""
    return Path("experiments") / str(cfg["task"]) / str(cfg["fusion"]) / "ae" / resolve_parent_ae_run_name(cfg)


def resolve_parent_ae_ckpt_path(
    cfg: dict[str, Any],
    exp_root: str | Path | None = None,
    base_ckpt_root: str | Path | None = None,
) -> Path:
    """Resolve the frozen parent Stage-1 AE checkpoint path."""
    ckpt_name = str(cfg.get("parent_ae_checkpoint", "best.pth"))
    direct = Path(ckpt_name)
    if direct.is_file():
        return direct
    rel = relative_parent_ae_dir(cfg) / "checkpoints" / ckpt_name
    candidates: list[Path] = []
    if exp_root is not None:
        candidates.append(Path(exp_root) / rel)
    if base_ckpt_root is not None:
        candidates.append(Path(base_ckpt_root) / rel)
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0] if candidates else rel


def _resolve_base_dyn_relpath(cfg: dict[str, Any]) -> str:
    base_dyn = str(cfg.get("base_dyn", "dyn_100pct"))
    ckpt = str(cfg.get("base_dyn_checkpoint", "latest.pth"))
    rel = cfg.get("base_dyn_relpath")
    if rel:
        rel_str = str(rel)
        if "{base_dyn}" in rel_str or "{base_dyn_checkpoint}" in rel_str:
            return rel_str.format(base_dyn=base_dyn, base_dyn_checkpoint=ckpt)
        if rel_str != "dyn_100pct/run/checkpoints/latest.pth" or (base_dyn == "dyn_100pct" and ckpt == "latest.pth"):
            return rel_str
    return f"{base_dyn}/run/checkpoints/{ckpt}"


def resolve_base_dyn_ckpt_path(cfg: dict[str, Any], base_ckpt_root: str | Path) -> Path:
    """Resolve the frozen base dynamics checkpoint path under ``base_ckpt_root``."""
    base_dyn = str(cfg.get("base_dyn", "dyn_100pct"))
    ckpt = str(cfg.get("base_dyn_checkpoint", "latest.pth"))
    root = Path(base_ckpt_root)
    rel = Path(_resolve_base_dyn_relpath(cfg))
    candidates = [
        root / rel,
        root / "base" / rel,
        root / base_dyn / "checkpoints" / ckpt,
        root / "base" / base_dyn / "checkpoints" / ckpt,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def git_info(repo_root: str | Path = REPO_ROOT) -> dict[str, Any]:
    """Return current git SHA, branch, and dirty flag for provenance tracking."""
    root = Path(repo_root)

    def _run_git(*args: str) -> str:
        res = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        return res.stdout.strip() if res.returncode == 0 else ""

    sha = _run_git("rev-parse", "HEAD") or "unknown"
    branch = _run_git("rev-parse", "--abbrev-ref", "HEAD") or "unknown"
    status = _run_git("status", "--porcelain")
    return {
        "sha": sha,
        "branch": branch,
        "dirty": bool(status),
    }


def save_resolved_config(
    cfg: dict[str, Any],
    path: str | Path,
    provenance: dict[str, Any] | None = None,
) -> Path:
    """Atomically write the resolved config (and optional provenance) to ``path``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = copy.deepcopy(cfg)
    if provenance is not None:
        payload["provenance"] = copy.deepcopy(provenance)

    tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    with open(tmp_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, out_path)
    return out_path


def _query_value(cfg: dict[str, Any], query: str) -> str:
    if query == "run_name":
        return build_run_name(cfg)
    if query == "rel_exp_dir":
        return str(relative_experiment_dir(cfg))
    if query == "rel_stats_dir":
        return str(relative_stats_dir(cfg))
    if query == "parent_ae_run":
        return resolve_parent_ae_run_name(cfg)
    if query == "rel_parent_ae_dir":
        return str(relative_parent_ae_dir(cfg))
    if query == "dataset":
        return str(cfg["dataset"])
    if query == "hf_repo":
        return str(cfg["hf"]["repo_id"])
    if query == "hf_repo_type":
        return str(cfg["hf"]["repo_type"])
    if query == "wandb_group":
        return str(build_wandb_metadata(cfg)["group"])
    if query == "base_ae_relpath":
        return _resolve_base_ae_relpath(cfg)
    if query == "base_dyn_relpath":
        return _resolve_base_dyn_relpath(cfg)
    raise ValueError(f"Unsupported query: {query}")


def _flatten_overrides(raw_sets: list[list[str]] | None) -> list[str]:
    if not raw_sets:
        return []
    return [item for group in raw_sets for item in group]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resolve and query feature_fusion YAML configs.")
    parser.add_argument("--config", required=True, help="Path to run YAML config.")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        nargs="+",
        default=None,
        metavar="KEY=VAL",
        help="Override config values (supports dotted keys, e.g. --set noise=0.10 seed=43).",
    )
    parser.add_argument(
        "--query",
        choices=QUERY_CHOICES,
        default=None,
        help="Print a single derived field instead of the full resolved YAML.",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config, overrides=_flatten_overrides(args.overrides))
    if args.query:
        print(_query_value(cfg, args.query))
    else:
        sys.stdout.write(yaml.safe_dump(cfg, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
