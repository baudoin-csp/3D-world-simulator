"""Feature statistics and checks to run once per feature set, before any training.

1. The mean target mu: the mean over training cells of the unit-normalised per-cell feature. The feature loss works on
   g = normalise(F) - mu, so mu must come from training episodes only. Saved with --out (npz key "mu"); pass that file to
   train_vae.py --feature-stats.
2. Reference numbers for feature fidelity, on validation cells:
   - the mean baseline: cos(normalise(mu), t), what a model that ignores its input scores;
   - the linear oracle at k channels: project g on the top-k principal components of the training cells, add mu back and
     normalise. It scores what k linear numbers per cell can hold, with no context; the AE should approach or beat it
     at the same k.
   - the spectrum: variance of g explained by the top 1, 2, 4, ... components;
   - the ceiling of one vector per cell: the mean over points of the cosine between a point's own feature and its
     cell's mean (raw and centred). No per-cell prediction can beat it at the point level.
3. Checks that the feature files are consistent (offsets, counts, patch indices) and that features follow the points:
   nearby points from different patches must be far more similar than random pairs.
4. With --check-alignment: does the feature dataset line up with the 3DWS episodes the AE trains on?
   - number of frames and DROID episode name per episode;
   - for a few frames, the occupied-cell IoU and the Chamfer distance between the two point clouds at frame offsets
     -S..S. The best offset must be 0, else the features would be paired with the wrong frames;
   - coverage: the share of 3DWS-occupied cells that have a feature, and the reverse.

CPU only, run it as a job, not on a login node:

    python scripts/feature_stats.py --features-root $SCRATCH/droid-cup-in-bowl-point-features --feature-model vino \\
        --feature-zoom 7 --data-root $SCRATCH/data_e17 --out $SCRATCH/feature_stats/vino7.npz --check-alignment
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets.point_features import PointFeatures, cell_index, point_level_cos  # noqa: E402
from tasks import TASKS  # noqa: E402

KS = (1, 2, 4, 8, 16, 32, 64, 128)


def split_episodes(root):
    """{split: [episode ids]} from splits.json, else from the file names in train/ and val/."""
    root = Path(root)
    if (root / "splits.json").exists():
        return {k: [int(e) for e in v] for k, v in json.loads((root / "splits.json").read_text()).items()}
    return {s: sorted(int(f.stem.split("_")[1]) for f in (root / s).glob("episode_*.hdf5")) for s in ("train", "val")}


def frames_of(T, n):
    return np.arange(T) if n <= 0 or n >= T else np.unique(np.linspace(0, T - 1, n).round().astype(int))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def train_moments(pf, eps, n_frames):
    """Mean and second moment of the unit-normalised cell features over training cells (float64, one pass)."""
    D = pf.dim
    s1, s2, n, counts, cells = np.zeros(D), np.zeros((D, D)), 0, [], []
    for i, ep in enumerate(eps):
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
            print(f"  train episode {ep} ({i + 1}/{len(eps)}): {n} cells so far", flush=True)
    mu = s1 / n
    cov = s2 / n - np.outer(mu, mu)
    counts = np.concatenate(counts)
    return mu, cov, n, dict(cells_per_frame=float(np.mean(cells)), points_per_cell_median=float(np.median(counts)),
                            points_per_cell_p10=float(np.percentile(counts, 10)), points_per_cell_p90=float(np.percentile(counts, 90)))


def integrity(pf, eps):
    """Offsets and counts of the points and feature files agree, and every point's patch exists in its frame."""
    bad = []
    for ep in eps:
        P, F = pf._files(ep)
        T = int(F.attrs["num_frames"])
        fo, po = P["frame_offset"][:], F["patch_offset"][:]
        pp = F["point_patch"][:]
        errs = []
        if len(fo) != T + 1 or len(po) != T + 1:
            errs.append(f"offsets {len(fo)}/{len(po)} for {T} frames")
        if fo[-1] != P["xyz"].shape[0] or pp.shape[0] != P["xyz"].shape[0]:
            errs.append(f"points {P['xyz'].shape[0]}, frame_offset end {fo[-1]}, point_patch {pp.shape[0]}")
        if po[-1] != F["feat"].shape[0]:
            errs.append(f"patches {F['feat'].shape[0]}, patch_offset end {po[-1]}")
        if not errs:
            empty, over = 0, []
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
            bad.append(dict(episode=ep, errors=errs))
    return bad


def neighbour_check(pf, eps, n_frames, n_points=4000, seed=0):
    """Cosine of patch vectors between each sampled point and its nearest point from another patch, against random
    pairs of points of the same frame. If features and points were misaligned the two would be close."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    near, rand, same, dist = [], [], [], []
    for ep in eps:
        T, _ = pf.episode_info(ep)
        P, F = pf._files(ep)
        for t in frames_of(T, n_frames):
            t = int(t)
            a, b = P["frame_offset"][t], P["frame_offset"][t + 1]
            pa, pb = F["patch_offset"][t], F["patch_offset"][t + 1]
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
    near, rand, dist = np.concatenate(near), np.concatenate(rand), np.concatenate(dist)
    return dict(neighbour_other_patch_cos=float(near.mean()), random_pair_cos=float(rand.mean()),
                neighbour_other_patch_dist_cm=float(100 * np.median(dist)), nearest_point_same_patch=float(np.mean(same)))


def val_metrics(pf, eps, n_frames, mu, V):
    """Mean-baseline, linear-oracle and ceiling cosines on validation cells."""
    mu_hat = unit(mu)
    ks = [k for k in KS if k <= V.shape[1]]
    acc = {"mean_baseline_cos": 0.0, "g_sq": 0.0}
    ceil = {"ceiling_point_cos": [], "ceiling_point_cos_centred": [], "mean_baseline_point_cos": []}
    for k in ks:
        acc[f"oracle_k{k}_cos"] = acc[f"oracle_k{k}_gcos"] = acc[f"oracle_k{k}_sq"] = 0.0
    n = 0
    for ep in eps:
        T, _ = pf.episode_info(ep)
        for t in frames_of(T, n_frames):
            cells, pair_cell, pair_vec, pair_w = pf.frame_pairs(ep, int(t))
            _, feat, _ = pf.frame(ep, int(t))
            tgt = unit(feat.astype(np.float64))
            g = tgt - mu
            ceil["ceiling_point_cos"].append(point_level_cos(tgt, pair_cell, pair_vec, pair_w))
            ceil["ceiling_point_cos_centred"].append(point_level_cos(tgt, pair_cell, pair_vec, pair_w, offset=mu.astype(np.float32)))
            ceil["mean_baseline_point_cos"].append(point_level_cos(np.broadcast_to(mu_hat, tgt.shape), pair_cell, pair_vec, pair_w))
            acc["mean_baseline_cos"] += float((tgt @ mu_hat).sum())
            acc["g_sq"] += float((g**2).sum())
            proj = g @ V  # (M, n_components)
            for k in ks:
                gh = proj[:, :k] @ V[:, :k].T
                acc[f"oracle_k{k}_cos"] += float((unit(gh + mu) * tgt).sum())
                acc[f"oracle_k{k}_gcos"] += float((unit(gh) * unit(g)).sum())
                acc[f"oracle_k{k}_sq"] += float(((gh - g) ** 2).sum())
            n += len(g)
    out = {k: v / max(n, 1) for k, v in acc.items()}
    out.update({k: float(np.mean(v)) for k, v in ceil.items()}, val_cells=n)
    return out


def check_alignment(pf, data_root, dataset, task, eps, frames_per_ep, shift, n_cmp):
    """Frame counts, DROID names, cell IoU and Chamfer distance between the 3DWS and the feature point clouds."""
    from scipy.spatial import cKDTree

    from datasets.aloha_packed import AlohaPackedPCDataset
    import h5video

    T_ = TASKS[task]
    lo = [T_["x_range"][0], T_["y_range"][0], T_["z_range"][0]]
    hi = [T_["x_range"][1], T_["y_range"][1], T_["z_range"][1]]
    grid = T_["grid"]
    root = Path(data_root) / dataset
    ds = AlohaPackedPCDataset([str(root / "train"), str(root / "val")], n_points=None, point_bounds=[lo, hi])
    where = {}
    for i, (ei, t) in enumerate(ds.index):
        where[(ds.ep_meta[ei]["ep_id"], t)] = i
    rng = np.random.default_rng(0)
    rows, frame_rows = [], []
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
        rows.append(dict(episode=ep, frames_3dws=T3, frames_feat=Tf, droid_feat=droid, names_3dws=names,
                         droid_match=any(droid and droid in v for v in names.values()) if names else None))
        for t in frames_of(min(T3, Tf), frames_per_ep):
            t = int(t)
            p3 = ds[where[(ep, t)]]["xyz"].numpy()
            c3 = set(np.unique(cell_index(p3, lo, hi, grid)).tolist())
            s3 = p3[rng.choice(len(p3), min(n_cmp, len(p3)), replace=False)]
            tree3 = cKDTree(s3)
            rec = dict(episode=ep, t=t)
            for d in range(-shift, shift + 1):
                if not 0 <= t + d < Tf:
                    continue
                pf_xyz, _ = pf.points(ep, t + d)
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
    summary = {k: float(np.nanmean([r.get(k, np.nan) for r in frame_rows])) for k in keys}
    best = max(range(-shift, shift + 1), key=lambda d: summary.get(f"iou_{d}", -1))
    summary["best_offset_by_iou"] = best
    summary["best_offset_by_chamfer"] = min(range(-shift, shift + 1), key=lambda d: summary.get(f"chamfer_cm_{d}", 1e9))
    summary["episodes_frame_count_mismatch"] = [r["episode"] for r in rows if r["frames_3dws"] != r["frames_feat"]]
    summary["episodes_droid_mismatch"] = [r["episode"] for r in rows if r["droid_match"] is False]
    return dict(summary=summary, episodes=rows, frames=frame_rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features-root", required=True)
    p.add_argument("--feature-model", default="vino", choices=["vino", "utonia"])
    p.add_argument("--feature-zoom", type=int, default=7)
    p.add_argument("--task", default="droid_cup_bowl")
    p.add_argument("--data-root", required=True, help="folder holding <dataset>/{train,val} (consolidated)")
    p.add_argument("--dataset", default=None, help="default: the task's dataset")
    p.add_argument("--out", required=True, help="npz with mu, eigvals, components; a .json report is written beside it")
    p.add_argument("--frames-per-episode", type=int, default=12, help="frames sampled per episode, 0 = all")
    p.add_argument("--n-components", type=int, default=128)
    p.add_argument("--check-alignment", action="store_true")
    p.add_argument("--align-episodes", type=int, default=0, help="episodes checked for alignment, 0 = all")
    p.add_argument("--align-frames", type=int, default=4, help="frames per episode for the IoU / Chamfer check")
    p.add_argument("--align-shift", type=int, default=3)
    p.add_argument("--align-points", type=int, default=20000)
    a = p.parse_args()
    T_ = TASKS[a.task]
    dataset = a.dataset or T_["datasets"][0]
    lo = [T_["x_range"][0], T_["y_range"][0], T_["z_range"][0]]
    hi = [T_["x_range"][1], T_["y_range"][1], T_["z_range"][1]]
    pf = PointFeatures(a.features_root, a.feature_model, a.feature_zoom, lo, hi, T_["grid"], cache_frames=1)
    splits = split_episodes(Path(a.data_root) / dataset)
    print(f"{a.feature_model} zoom {a.feature_zoom}: D = {pf.dim}; train {len(splits['train'])}, val {len(splits['val'])} episodes", flush=True)
    t0 = time.time()
    bad = integrity(pf, splits["train"] + splits["val"])
    print(f"  integrity: {len(bad)} episodes with errors" + (f": {bad[:3]}" if bad else ""), flush=True)
    nb = neighbour_check(pf, splits["val"], 2)
    print(f"  neighbours: {json.dumps(nb)}", flush=True)
    mu, cov, n_train, cell_stats = train_moments(pf, splits["train"], a.frames_per_episode)
    ev, V = np.linalg.eigh(cov)
    ev, V = ev[::-1].clip(min=0), V[:, ::-1]
    V = V[:, : a.n_components]
    frac = np.cumsum(ev) / ev.sum()
    report = dict(feature_model=a.feature_model, feature_zoom=a.feature_zoom, dim=pf.dim, train_cells=n_train,
                  frames_per_episode=a.frames_per_episode, norm_mu=float(np.linalg.norm(mu)),
                  explained={f"k{k}": float(frac[k - 1]) for k in KS if k <= len(frac)}, **cell_stats)
    print(f"  mu: |mu| = {report['norm_mu']:.3f}; explained variance " + ", ".join(f"{k} {v:.3f}" for k, v in report["explained"].items()), flush=True)
    report["integrity_errors"], report["neighbours"] = bad, nb
    report["val"] = val_metrics(pf, splits["val"], a.frames_per_episode, mu, V)
    v = report["val"]
    print(f"  val: ceiling (point level) {v['ceiling_point_cos']:.3f}, centred {v['ceiling_point_cos_centred']:.3f}", flush=True)
    print(f"  val: mean baseline cos {v['mean_baseline_cos']:.3f}; linear oracle cos " +
          ", ".join(f"k{k} {v[f'oracle_k{k}_cos']:.3f}" for k in KS if f"oracle_k{k}_cos" in v), flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, mu=mu.astype(np.float32), eigvals=ev.astype(np.float32), components=V.T.astype(np.float32),
             feature_model=a.feature_model, feature_zoom=a.feature_zoom, train_episodes=np.asarray(splits["train"]))
    if a.check_alignment:
        eps = splits["train"] + splits["val"]
        if a.align_episodes:
            eps = sorted(np.random.default_rng(0).choice(eps, min(a.align_episodes, len(eps)), replace=False).tolist())
        report["alignment"] = check_alignment(pf, a.data_root, dataset, a.task, eps, a.align_frames, a.align_shift, a.align_points)
        s = report["alignment"]["summary"]
        print("  alignment: " + json.dumps({k: s[k] for k in s if not k.startswith(("iou_", "chamfer"))}), flush=True)
        print("  IoU by offset: " + ", ".join(f"{d:+d} {s[f'iou_{d}']:.3f}" for d in range(-a.align_shift, a.align_shift + 1)), flush=True)
        print("  Chamfer (cm) by offset: " + ", ".join(f"{d:+d} {s[f'chamfer_cm_{d}']:.2f}" for d in range(-a.align_shift, a.align_shift + 1)), flush=True)
    report["seconds"] = time.time() - t0
    out.with_suffix(".json").write_text(json.dumps(report, indent=1))
    print(f"wrote {out} and {out.with_suffix('.json')}", flush=True)


if __name__ == "__main__":
    main()
