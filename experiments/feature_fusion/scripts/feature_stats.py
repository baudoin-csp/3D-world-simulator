"""Train-only feature statistics, PCA basis, and alignment checks for Stage-1 AE.

Computes the training mean ``mu`` and top-``n_components`` PCA basis strictly from
training episodes (no validation leakage), evaluates validation baselines/oracles,
runs integrity/neighbour/alignment checks, and writes ``stats.npz`` + ``stats.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(1, str(SCRIPTS_DIR))

DEFAULT_KS = (1, 2, 4, 8, 16, 32, 64, 128)


def split_episodes(root: str | Path) -> dict[str, list[int]]:
    """Return ``{split: [episode ids]}`` from ``splits.json`` or ``train/`` and ``val/`` filenames."""
    root_path = Path(root)
    if (root_path / "splits.json").exists():
        return {k: [int(e) for e in v] for k, v in json.loads((root_path / "splits.json").read_text()).items()}
    return {
        s: sorted(int(f.stem.split("_")[1]) for f in (root_path / s).glob("episode_*.hdf5"))
        for s in ("train", "val")
    }


def frames_of(T: int, n: int) -> np.ndarray:
    """Select ``n`` evenly spaced frame indices over ``[0, T - 1]`` (or all frames if ``n <= 0``)."""
    return np.arange(T) if n <= 0 or n >= T else np.unique(np.linspace(0, T - 1, n).round().astype(int))


def unit(x: np.ndarray) -> np.ndarray:
    """L2-normalize vectors along the last dimension."""
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def train_moments(pf: Any, eps: Iterable[int], n_frames: int) -> tuple[np.ndarray, np.ndarray, int, dict[str, float]]:
    """Mean and covariance of unit-normalised per-cell features over training cells (float64, one pass)."""
    D = pf.dim
    eps_list = list(eps)
    s1 = np.zeros(D, dtype=np.float64)
    s2 = np.zeros((D, D), dtype=np.float64)
    n = 0
    counts: list[np.ndarray] = []
    cells: list[int] = []
    for i, ep in enumerate(eps_list):
        T, _ = pf.episode_info(ep)
        for t in frames_of(T, n_frames):
            _, feat, cnt = pf.frame(ep, int(t))
            u = unit(feat.astype(np.float64))
            s1 += u.sum(0)
            s2 += u.T @ u
            n += len(u)
            counts.append(cnt)
            cells.append(len(u))
        if i % 20 == 0:
            print(f"  train episode {ep} ({i + 1}/{len(eps_list)}): {n} cells so far", flush=True)
    mu = s1 / n
    cov = s2 / n - np.outer(mu, mu)
    counts_all = np.concatenate(counts)
    return (
        mu,
        cov,
        n,
        {
            "cells_per_frame": float(np.mean(cells)),
            "points_per_cell_median": float(np.median(counts_all)),
            "points_per_cell_p10": float(np.percentile(counts_all, 10)),
            "points_per_cell_p90": float(np.percentile(counts_all, 90)),
        },
    )


def integrity(pf: Any, eps: Iterable[int]) -> list[dict[str, Any]]:
    """Verify offsets, counts, and per-frame patch indices across point and feature files."""
    bad: list[dict[str, Any]] = []
    for ep in eps:
        P, F = pf._files(ep)
        T = int(F.attrs["num_frames"])
        fo, po = P["frame_offset"][:], F["patch_offset"][:]
        pp = F["point_patch"][:]
        errs: list[str] = []
        if len(fo) != T + 1 or len(po) != T + 1:
            errs.append(f"offsets {len(fo)}/{len(po)} for {T} frames")
        if fo[-1] != P["xyz"].shape[0] or pp.shape[0] != P["xyz"].shape[0]:
            errs.append(f"points {P['xyz'].shape[0]}, frame_offset end {fo[-1]}, point_patch {pp.shape[0]}")
        if po[-1] != F["feat"].shape[0]:
            errs.append(f"patches {F['feat'].shape[0]}, patch_offset end {po[-1]}")
        if not errs:
            empty = 0
            over: list[int] = []
            for t in range(T):
                seg = pp[fo[t] : fo[t + 1]]
                if not len(seg):
                    empty += 1
                elif seg.min() < 0 or seg.max() >= po[t + 1] - po[t]:
                    over.append(t)
            if over:
                errs.append(f"point_patch out of range in frames {over[:5]}")
            if empty:
                errs.append(f"{empty} frames without points")
        if errs:
            bad.append({"episode": int(ep), "errors": errs})
    return bad


def neighbour_check(
    pf: Any,
    eps: Iterable[int],
    n_frames: int,
    n_points: int = 4000,
    seed: int = 0,
) -> dict[str, float]:
    """Compare cosine similarity of nearest cross-patch neighbours against random same-frame point pairs."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    near: list[np.ndarray] = []
    rand: list[np.ndarray] = []
    same: list[float] = []
    dist: list[np.ndarray] = []
    for ep in eps:
        T, _ = pf.episode_info(ep)
        P, F = pf._files(ep)
        for t in frames_of(T, n_frames):
            t_int = int(t)
            a, b = P["frame_offset"][t_int], P["frame_offset"][t_int + 1]
            pa, pb = F["patch_offset"][t_int], F["patch_offset"][t_int + 1]
            xyz, pp = P["xyz"][a:b], F["point_patch"][a:b]
            u = unit(F["feat"][pa:pb].astype(np.float32))
            s_ = rng.choice(len(xyz), min(n_points, len(xyz)), replace=False)
            d, nb = cKDTree(xyz).query(xyz[s_], k=32)
            other = pp[nb] != pp[s_][:, None]
            same.append(float((~other[:, 1]).mean()))
            ok = other.any(1)
            j = other.argmax(1)
            rows = np.where(ok)[0]
            near.append((u[pp[s_[rows]]] * u[pp[nb[rows, j[rows]]]]).sum(1))
            dist.append(d[rows, j[rows]])
            r = rng.choice(len(xyz), len(s_), replace=True)
            rand.append((u[pp[s_]] * u[pp[r]]).sum(1))
    near_arr, rand_arr, dist_arr = np.concatenate(near), np.concatenate(rand), np.concatenate(dist)
    return {
        "neighbour_other_patch_cos": float(near_arr.mean()),
        "random_pair_cos": float(rand_arr.mean()),
        "neighbour_other_patch_dist_cm": float(100 * np.median(dist_arr)),
        "nearest_point_same_patch": float(np.mean(same)),
    }


def val_metrics(
    pf: Any,
    eps: Iterable[int],
    n_frames: int,
    mu: np.ndarray,
    V: np.ndarray,
    ks: Iterable[int] = DEFAULT_KS,
) -> dict[str, Any]:
    """Mean-baseline, linear-oracle, and point-level ceiling cosines on validation cells."""
    from datasets.point_features import point_level_cos

    mu_hat = unit(mu)
    ks_valid = [int(k) for k in ks if int(k) <= V.shape[1]]
    acc: dict[str, float] = {"mean_baseline_cos": 0.0, "g_sq": 0.0}
    ceil: dict[str, list[float]] = {
        "ceiling_point_cos": [],
        "ceiling_point_cos_centred": [],
        "mean_baseline_point_cos": [],
    }
    for k in ks_valid:
        acc[f"oracle_k{k}_cos"] = 0.0
        acc[f"oracle_k{k}_gcos"] = 0.0
        acc[f"oracle_k{k}_sq"] = 0.0
    n = 0
    for ep in eps:
        T, _ = pf.episode_info(ep)
        for t in frames_of(T, n_frames):
            t_int = int(t)
            _, pair_cell, pair_vec, pair_w = pf.frame_pairs(ep, t_int)
            _, feat, _ = pf.frame(ep, t_int)
            tgt = unit(feat.astype(np.float64))
            g = tgt - mu
            ceil["ceiling_point_cos"].append(point_level_cos(tgt, pair_cell, pair_vec, pair_w))
            ceil["ceiling_point_cos_centred"].append(
                point_level_cos(tgt, pair_cell, pair_vec, pair_w, offset=mu.astype(np.float32))
            )
            ceil["mean_baseline_point_cos"].append(
                point_level_cos(np.broadcast_to(mu_hat, tgt.shape), pair_cell, pair_vec, pair_w)
            )
            acc["mean_baseline_cos"] += float((tgt @ mu_hat).sum())
            acc["g_sq"] += float((g**2).sum())
            proj = g @ V  # (M, n_components)
            for k in ks_valid:
                gh = proj[:, :k] @ V[:, :k].T
                acc[f"oracle_k{k}_cos"] += float((unit(gh + mu) * tgt).sum())
                acc[f"oracle_k{k}_gcos"] += float((unit(gh) * unit(g)).sum())
                acc[f"oracle_k{k}_sq"] += float(((gh - g) ** 2).sum())
            n += len(g)
    out: dict[str, Any] = {k: v / max(n, 1) for k, v in acc.items()}
    out.update({k: float(np.mean(v)) for k, v in ceil.items()}, val_cells=n)
    return out


def check_alignment(
    pf: Any,
    data_root: str | Path,
    dataset: str,
    task: str,
    eps: Iterable[int],
    frames_per_ep: int,
    shift: int,
    n_cmp: int,
) -> dict[str, Any]:
    """Verify frame counts, DROID names, occupied-cell IoU, and Chamfer distance across frame offsets."""
    from scipy.spatial import cKDTree

    import h5video
    from datasets.aloha_packed import AlohaPackedPCDataset
    from datasets.point_features import cell_index
    from tasks import TASKS

    T_ = TASKS[task]
    lo = [T_["x_range"][0], T_["y_range"][0], T_["z_range"][0]]
    hi = [T_["x_range"][1], T_["y_range"][1], T_["z_range"][1]]
    grid = T_["grid"]
    root = Path(data_root) / dataset
    ds = AlohaPackedPCDataset([str(root / "train"), str(root / "val")], n_points=None, point_bounds=[lo, hi])
    where = {(ds.ep_meta[ei]["ep_id"], t): i for i, (ei, t) in enumerate(ds.index)}
    rng = np.random.default_rng(0)
    rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []
    attrs_shown = False
    for ep in eps:
        ei = next(j for j, m in enumerate(ds.ep_meta) if m["ep_id"] == ep)
        with h5video.File(ds.files[ei], "r") as f:
            T3 = int(f.attrs["num_frames"])
            names = {k: str(f.attrs[k]) for k in f.attrs if any(s in k.lower() for s in ("droid", "uuid", "source", "name"))}
            if not attrs_shown:
                print(f"  3DWS episode attributes: {sorted(f.attrs.keys())}", flush=True)
                attrs_shown = True
        Tf, droid = pf.episode_info(ep)
        rows.append(
            {
                "episode": int(ep),
                "frames_3dws": T3,
                "frames_feat": Tf,
                "droid_feat": droid,
                "names_3dws": names,
                "droid_match": any(droid and droid in v for v in names.values()) if names else None,
            }
        )
        for t in frames_of(min(T3, Tf), frames_per_ep):
            t_int = int(t)
            p3 = ds[where[(ep, t_int)]]["xyz"].numpy()
            c3 = set(np.unique(cell_index(p3, lo, hi, grid)).tolist())
            s3 = p3[rng.choice(len(p3), min(n_cmp, len(p3)), replace=False)]
            tree3 = cKDTree(s3)
            rec: dict[str, Any] = {"episode": int(ep), "t": t_int}
            for d in range(-shift, shift + 1):
                if not 0 <= t_int + d < Tf:
                    continue
                pf_xyz, _ = pf.points(ep, t_int + d)
                cf = set(np.unique(cell_index(pf_xyz, lo, hi, grid)).tolist())
                sf = pf_xyz[rng.choice(len(pf_xyz), min(n_cmp, len(pf_xyz)), replace=False)]
                chamfer = 0.5 * (tree3.query(sf)[0].mean() + cKDTree(sf).query(s3)[0].mean())
                rec[f"iou_{d}"] = len(c3 & cf) / max(len(c3 | cf), 1)
                rec[f"chamfer_cm_{d}"] = 100.0 * float(chamfer)
                if d == 0:
                    rec["cov_3dws_cells_with_feat"] = len(c3 & cf) / max(len(c3), 1)
                    rec["cov_feat_cells_in_3dws"] = len(c3 & cf) / max(len(cf), 1)
            frame_rows.append(rec)
        print(f"  alignment episode {ep}: frames 3dws {T3} / feat {Tf}", flush=True)
    keys = sorted({k for r in frame_rows for k in r if k not in ("episode", "t")})
    summary: dict[str, Any] = {k: float(np.nanmean([r.get(k, np.nan) for r in frame_rows])) for k in keys}
    best = max(range(-shift, shift + 1), key=lambda d: summary.get(f"iou_{d}", -1))
    summary["best_offset_by_iou"] = best
    summary["best_offset_by_chamfer"] = min(range(-shift, shift + 1), key=lambda d: summary.get(f"chamfer_cm_{d}", 1e9))
    summary["episodes_frame_count_mismatch"] = [r["episode"] for r in rows if r["frames_3dws"] != r["frames_feat"]]
    summary["episodes_droid_mismatch"] = [r["episode"] for r in rows if r["droid_match"] is False]
    return {"summary": summary, "episodes": rows, "frames": frame_rows}


def compute_pca_from_cov(
    cov: np.ndarray,
    n_components: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute descending eigenvalues, top-k PCA components (k, D), and explained variance ratios."""
    cov_f64 = np.asarray(cov, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cov_f64)
    eigvals = eigvals[::-1].clip(min=0.0)
    eigvecs = eigvecs[:, ::-1]
    k = min(int(n_components), eigvecs.shape[1])
    components = eigvecs[:, :k].T.astype(np.float32)
    total_var = float(eigvals.sum())
    if total_var > 0.0:
        explained_ratio = (eigvals / total_var).astype(np.float32)
    else:
        explained_ratio = np.zeros_like(eigvals, dtype=np.float32)
    return eigvals.astype(np.float32), components, explained_ratio


def check_stats_failures(report: dict[str, Any]) -> list[str]:
    """Return human-readable failure reasons for integrity or alignment checks."""
    failures: list[str] = []
    integrity_errors = report.get("integrity_errors") or []
    if integrity_errors:
        failures.append(f"integrity_errors non-empty ({len(integrity_errors)} episode(s))")

    alignment = report.get("alignment")
    if isinstance(alignment, dict):
        summary = alignment.get("summary") or {}
        mismatch = summary.get("episodes_frame_count_mismatch") or []
        if mismatch:
            failures.append(f"episodes_frame_count_mismatch non-empty ({len(mismatch)} episode(s))")
        best_offset = summary.get("best_offset_by_iou")
        if best_offset is not None and int(best_offset) != 0:
            failures.append(f"best_offset_by_iou={best_offset} (expected 0)")
    return failures


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _atomic_save_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp_path, **arrays)
    os.replace(tmp_path, path)


def _resolve_root(cli_value: str | None, *env_keys: str, label: str) -> Path:
    if cli_value:
        return Path(cli_value)
    for key in env_keys:
        val = os.environ.get(key)
        if val:
            return Path(val)
    raise SystemExit(f"Missing {label}: pass CLI flag or set one of {env_keys}")


def run_feature_stats(
    cfg: dict[str, Any],
    data_root: Path,
    features_root: Path,
    out_npz: Path,
    *,
    allow_check_warnings: bool = False,
) -> dict[str, Any]:
    """Compute and save feature stats (.npz + .json) from a resolved experiment config."""
    import config_utils
    from datasets.point_features import PointFeatures
    from tasks import TASKS

    task = str(cfg["task"])
    feature_model = str(cfg["feature_model"])
    feature_zoom = int(cfg["feature_zoom"])
    task_meta = TASKS[task]
    dataset = str(cfg.get("dataset") or task_meta["datasets"][0])
    lo = [task_meta["x_range"][0], task_meta["y_range"][0], task_meta["z_range"][0]]
    hi = [task_meta["x_range"][1], task_meta["y_range"][1], task_meta["z_range"][1]]
    grid = tuple(int(v) for v in cfg.get("grid", task_meta["grid"]))

    stats_cfg = cfg.get("stats", {})
    frames_per_episode = int(stats_cfg.get("frames_per_episode", 12))
    n_components = int(stats_cfg.get("n_components", 128))
    pca_ks = [int(k) for k in cfg.get("pca_ks", list(DEFAULT_KS))]
    do_alignment = bool(stats_cfg.get("check_alignment", True))
    align_episodes = int(stats_cfg.get("align_episodes", 0))
    align_frames = int(stats_cfg.get("align_frames", 4))
    align_shift = int(stats_cfg.get("align_shift", 3))
    align_points = int(stats_cfg.get("align_points", 20000))

    pf = PointFeatures(features_root, feature_model, feature_zoom, lo, hi, grid, cache_frames=1)
    splits = split_episodes(data_root / dataset)
    train_eps = [int(e) for e in splits["train"]]
    val_eps = [int(e) for e in splits["val"]]
    print(
        f"{feature_model} zoom {feature_zoom} ({task}): D = {pf.dim}; "
        f"train {len(train_eps)}, val {len(val_eps)} episodes",
        flush=True,
    )

    t0 = time.time()
    bad = integrity(pf, train_eps + val_eps)
    print(f"  integrity: {len(bad)} episodes with errors" + (f": {bad[:3]}" if bad else ""), flush=True)

    nb = neighbour_check(pf, val_eps, 2)
    print(f"  neighbours: {json.dumps(nb)}", flush=True)

    mu, cov, n_train, cell_stats = train_moments(pf, train_eps, frames_per_episode)
    eigvals, components, explained_ratio = compute_pca_from_cov(cov, n_components)
    cum_explained = np.cumsum(explained_ratio.astype(np.float64))
    explained = {f"k{k}": float(cum_explained[k - 1]) for k in pca_ks if 1 <= k <= len(cum_explained)}

    report: dict[str, Any] = {
        "task": task,
        "dataset": dataset,
        "feature_model": feature_model,
        "feature_zoom": feature_zoom,
        "dim": int(pf.dim),
        "train_cells": int(n_train),
        "frames_per_episode": frames_per_episode,
        "n_components": int(components.shape[0]),
        "pca_ks": pca_ks,
        "norm_mu": float(np.linalg.norm(mu)),
        "explained": explained,
        **cell_stats,
        "integrity_errors": bad,
        "neighbours": nb,
    }
    print(
        f"  mu: |mu| = {report['norm_mu']:.3f}; explained variance "
        + ", ".join(f"{k} {v:.3f}" for k, v in explained.items()),
        flush=True,
    )

    report["val"] = val_metrics(pf, val_eps, frames_per_episode, mu, components.T, ks=pca_ks)

    v = report["val"]
    print(
        f"  val: ceiling (point level) {v['ceiling_point_cos']:.3f}, "
        f"centred {v['ceiling_point_cos_centred']:.3f}",
        flush=True,
    )
    print(
        f"  val: mean baseline cos {v['mean_baseline_cos']:.3f}; linear oracle cos "
        + ", ".join(f"k{k} {v[f'oracle_k{k}_cos']:.3f}" for k in pca_ks if f"oracle_k{k}_cos" in v),
        flush=True,
    )

    _atomic_save_npz(
        out_npz,
        mu=mu.astype(np.float32),
        eigvals=eigvals.astype(np.float32),
        components=components.astype(np.float32),
        explained_variance_ratio=explained_ratio.astype(np.float32),
        feature_model=np.asarray(feature_model),
        feature_zoom=np.asarray(feature_zoom, dtype=np.int64),
        task=np.asarray(task),
        train_episodes=np.asarray(train_eps, dtype=np.int64),
        frames_per_episode=np.asarray(frames_per_episode, dtype=np.int64),
        train_cells=np.asarray(n_train, dtype=np.int64),
    )

    if do_alignment:
        eps = train_eps + val_eps
        if align_episodes > 0:
            rng = np.random.default_rng(0)
            eps = sorted(rng.choice(eps, min(align_episodes, len(eps)), replace=False).tolist())
        report["alignment"] = check_alignment(
            pf,
            str(data_root),
            dataset,
            task,
            eps,
            align_frames,
            align_shift,
            align_points,
        )
        s = report["alignment"]["summary"]
        print(
            "  alignment: " + json.dumps({k: s[k] for k in s if not k.startswith(("iou_", "chamfer"))}),
            flush=True,
        )
        print(
            "  IoU by offset: "
            + ", ".join(f"{d:+d} {s[f'iou_{d}']:.3f}" for d in range(-align_shift, align_shift + 1)),
            flush=True,
        )
        print(
            "  Chamfer (cm) by offset: "
            + ", ".join(f"{d:+d} {s[f'chamfer_cm_{d}']:.2f}" for d in range(-align_shift, align_shift + 1)),
            flush=True,
        )

    report["git"] = config_utils.git_info(REPO_ROOT)
    report["seconds"] = float(time.time() - t0)

    out_json = out_npz.with_suffix(".json")
    _atomic_write_json(out_json, report)
    print(f"wrote {out_npz} and {out_json}", flush=True)

    failures = check_stats_failures(report)
    if failures and not allow_check_warnings:
        raise SystemExit("Feature stats checks failed: " + "; ".join(failures))
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="YAML run or axis config (supports extends:)")
    p.add_argument("--set", action="append", nargs="+", default=None, metavar="KEY=VAL", help="Config override in key=value form")
    p.add_argument("--data-root", default=None, help="Dataset root (falls back to $DATA / $DATA_ROOT)")
    p.add_argument("--features-root", default=None, help="Features root (falls back to $FEAT / $FEATURES_ROOT)")
    p.add_argument("--exp-root", default=None, help="Experiment output root (falls back to $EXP_ROOT / $SCRATCH)")
    p.add_argument("--out", default=None, help="Explicit output stats.npz path (overrides exp-root layout)")
    p.add_argument(
        "--allow-check-warnings",
        action="store_true",
        help="Do not exit non-zero when integrity/alignment checks report errors",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import config_utils

    args = parse_args(argv)
    overrides = [x for g in (args.set or []) for x in (g if isinstance(g, list) else [g])]
    cfg = config_utils.load_config(args.config, overrides)
    data_root = _resolve_root(args.data_root, "DATA_ROOT", "DATA", label="--data-root")
    features_root = _resolve_root(args.features_root, "FEATURES_ROOT", "FEAT", label="--features-root")
    if args.out:
        out_npz = Path(args.out)
    else:
        exp_root = _resolve_root(args.exp_root, "EXP_ROOT", "SCRATCH", label="--exp-root")
        out_npz = exp_root / config_utils.relative_stats_dir(cfg) / "stats.npz"
    run_feature_stats(
        cfg,
        data_root=data_root,
        features_root=features_root,
        out_npz=out_npz,
        allow_check_warnings=args.allow_check_warnings,
    )


if __name__ == "__main__":
    main()
