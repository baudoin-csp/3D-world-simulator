"""Evaluate autoencoders on one fixed list of validation frames (questions 1 to 4 and 6 of AGENT_INSTRUCTIONS.md).

Every run named with --run is scored on the same frames, with the same random point subsets:

1. Does the branch cost anything? (all runs) Occupancy precision, recall and F1 of a free decode (no ground-truth mask)
   at the latent and the finest level; colour L1 at occupied voxels; object and robot class IoU; occupancy F1 around
   the object and around the gripper; rendering PSNR per camera (whole valid image, object pixels, gripper pixels);
   Chamfer distance of the decoded points (all, object). Plus every loss term of the training step.
2. How much of the features survives? (feature runs) Per-cell cosine of the reconstruction, raw and centred, against
   the mean baseline and the linear (PCA) oracle at the same k (from --feature-stats, computed on the same cells), and
   point-level cosines against the one-vector-per-cell ceiling. Broken down by cell class (object, gripper, arm, scene)
   and by points per cell.
3. Do the reconstructed features keep their meaning? A linear probe classifies cells (scene, arm, gripper, object) from
   the true features, the reconstructed features, the geometry and colour latent, and the feature latent. Trained on
   cells of training episodes, scored on the fixed validation frames.
4. Is the feature latent stable? On consecutive frame pairs: 1 - cos between frames of the feature latent, the
   reconstructed (centred) feature and the true (centred) feature, at cells occupied in both frames.

Results: <out>/<run>.json (summary and per-frame rows), <out>/summary.json and <out>/summary.md (one table, runs as
columns), and one W&B run (job type "eval").

    python scripts/eval_feature_ae.py --task droid_cup_bowl --data-root $DATA --features-root $FEAT \\
        --feature-stats $STATS/vino7.npz --out eval/ae \\
        --run reference=$CK/ae_run_a/run/checkpoints/latest.pth \\
        --run control=runs/control/checkpoints/best.pth \\
        --run vino7_k8=runs/vino7_k8/checkpoints/best.pth
"""
import argparse
import json
import sys
import time
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets.aloha_packed import AlohaPackedPCDataset  # noqa: E402
from datasets.frames import Frames  # noqa: E402
from datasets.point_features import PointFeatures, WithFeatureCells, cell_index, point_level_cos  # noqa: E402
from models.background_bank import BackgroundGaussians  # noqa: E402
from models.big_head import BigHeadRoundShim  # noqa: E402
from models.build import load_vae  # noqa: E402
from models.class_seeds import CLOTH  # noqa: E402
from tasks import TASKS  # noqa: E402
from train_vae import N_POINTS, step  # noqa: E402
import wandb_run  # noqa: E402

CLASSES = ("scene", "arm", "gripper", "object")
COUNT_BINS = ((1, 1), (2, 4), (5, 16), (17, 64), (65, 10**9))
KS = (1, 2, 4, 8, 16, 32, 64)


# ----------------------------------------------------------------------------------------------------------------- setup
def load_run(path, device, full, lpips_fn, bbox_min, bbox_extent):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = load_vae(ck, device)  # strict
    head = BigHeadRoundShim(feat_dim=64, K=16, shape="aniso").to(device)
    head.load_state_dict(ck["seed_head_state_dict"])
    bank = BackgroundGaussians(np.zeros((1, 3), np.float32), np.full((1, 3), 0.5, np.float32), np.full(1, 0.01, np.float32)).to(device)
    bank.load_resized(ck["bg_bank_state_dict"])
    bank.max_scale = 0.2
    model.eval(), head.eval(), bank.eval()
    features = {}
    model.decoder.up_finest.register_forward_hook(lambda m_, i, o: features.__setitem__("feat_2", o))
    m = argparse.Namespace(
        model=model, head=head, bank=bank, lpips=lpips_fn, features=features, device=device,
        pos_mean=np.asarray(ck["pos_mean"], np.float32), pos_std=np.asarray(ck["pos_std"], np.float32),
        tactile=False, full=full, obj_alpha=9.0 if full else 0.0,
        bbox_min=torch.as_tensor(bbox_min, device=device), bbox_extent=torch.as_tensor(bbox_extent, device=device),
        lambda_feat=1.0, beta_feat=float(ck["args"].get("beta_feat", 1.0)), feat_ramp_epochs=1, feat_max_cells=0,
        last_terms={}, stash=None,
    )
    return m, ck


def fixed_frames(ds, per_ep):
    """Per episode: per_ep frames evenly spaced over [0, T-2], each followed by the next frame (the temporal pairs)."""
    T_of = {}
    for ei, t in ds.index:
        T_of[ds.ep_meta[ei]["ep_id"]] = max(T_of.get(ds.ep_meta[ei]["ep_id"], 0), t + 1)
    out = []
    for ep in sorted(T_of):
        T = T_of[ep]
        for t in np.unique(np.linspace(0, T - 2, per_ep).round().astype(int)):
            out += [(ep, int(t)), (ep, int(t) + 1)]
    return out


def index_of(ds):
    return {(ds.ep_meta[ei]["ep_id"], t): i for i, (ei, t) in enumerate(ds.index)}


# ------------------------------------------------------------------------------------------------------------- metrics
def flat(g):
    return g.reshape(-1)


def prf(pred, gt):
    tp = float((pred & gt).sum())
    p, r = tp / max(float(pred.sum()), 1.0), tp / max(float(gt.sum()), 1.0)
    return p, r, 2 * p * r / max(p + r, 1e-8)


def iou(pred, gt):
    return float((pred & gt).sum()) / max(float((pred | gt).sum()), 1.0)


def dilate(g, r):
    g = g.float().reshape(1, 1, *g.shape[-3:])
    return F.max_pool3d(g, 2 * r + 1, 1, r)[0, 0] > 0.5


def chamfer_cm(a, b, n=40000, gen=None):
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    a = a[torch.randperm(len(a), generator=gen, device="cpu")[:n].to(a.device)] if len(a) > n else a
    b = b[torch.randperm(len(b), generator=gen, device="cpu")[:n].to(b.device)] if len(b) > n else b

    def nn(x, y):
        return torch.cat([torch.cdist(c, y).min(1).values for c in x.split(1024)])

    return 100.0 * 0.5 * float(nn(a.float(), b.float()).mean() + nn(b.float(), a.float()).mean())


def psnr(r, gt, mask):
    if r.shape != gt.shape:
        r = r.permute(1, 2, 0)
    if int(mask.sum()) < 100:
        return float("nan")
    mse = ((r.clamp(0, 1) - gt) ** 2)[mask].mean()
    return float(-10.0 * torch.log10(mse.clamp(min=1e-10)))


def recon_metrics(m, s, grid_zyx):
    """Question 1 for one frame, from the stash of the training step."""
    model, out, res = m.model, s["out"], {}
    L = len(model.grid_shapes) - 1
    free = model.decode(s["z"], occ_mask_0=None, use_gt_mask=False)
    for lv in (0, L):
        gt = flat(s["occ_targets"][lv] > 0.5)
        pred = flat(free[f"scene_occ_{lv}"] > 0)
        res[f"occ_p_l{lv}"], res[f"occ_r_l{lv}"], res[f"occ_f1_l{lv}"] = prf(pred, gt)
    occ_f = s["occ_targets"][L] > 0.5
    mask = flat(occ_f)
    rgb_p, rgb_t = out["rgb_2"].reshape(3, -1)[:, mask], s["rgb_target"].reshape(3, -1)[:, mask]
    res["rgb_l1_8bit"] = float((rgb_p.clamp(-1, 1) - rgb_t).abs().mean() * 127.5)
    obj_gt = flat(s["object_grids"][L].bool())
    res["object_iou"] = iou(flat(out[f"signal_{L}"] > 0), obj_gt)
    rob_gt = flat(s["robot_core"][L].bool())
    res["robot_iou"] = iou(flat(out[f"tac_occ_{L}"] > 0), rob_gt)
    pred_f = flat(free[f"scene_occ_{L}"] > 0)
    gt_f = flat(occ_f)
    if obj_gt.any():
        reg = flat(dilate(s["object_grids"][L].bool(), 2))
        res["object_region_occ_f1"] = prf(pred_f & reg, gt_f & reg)[2]
    if s["labels"] is not None:
        grip = s["labels"]["gripper"][L].bool()
        if grip.any():
            reg = flat(dilate(grip, 2))
            res["gripper_region_occ_f1"] = prf(pred_f & reg, gt_f & reg)[2]
    if "rends" in s:
        for r, cam in zip(s["rends"], s["rcams"]):
            c = cam["cid"]
            res[f"psnr_cam{c}"] = psnr(r, cam["rgb"], cam["valid"])
            if cam.get("obj") is not None:
                res[f"psnr_obj_cam{c}"] = psnr(r, cam["rgb"], cam["valid"] & cam["obj"].bool())
            if cam.get("gripper") is not None:
                res[f"psnr_gripper_cam{c}"] = psnr(r, cam["rgb"], cam["valid"] & cam["gripper"].bool())
        gen = torch.Generator().manual_seed(0)
        xyz = s["r2"]["xyz"]
        gt_xyz = s["xyz_world"][0]
        res["chamfer_cm"] = chamfer_cm(xyz.reshape(-1, 3), gt_xyz, gen=gen)
        if xyz.shape[0] == s["seed_cls"].shape[0]:
            res["chamfer_object_cm"] = chamfer_cm(xyz[s["seed_cls"] == CLOTH].reshape(-1, 3), gt_xyz[s["obj"][0].bool()], gen=gen)
    return res


def cell_classes(s, cell_idx, bounds, grid_xyz, device):
    """Class of each latent cell (scene 0, arm 1, gripper 2, object 3), priority object > gripper > arm > scene."""
    n = int(np.prod(grid_xyz))
    cls = torch.zeros(n, dtype=torch.long, device=device)
    if s["labels"] is not None:
        cls[flat(s["labels"]["robot"][0].bool())] = 1
        cls[flat(s["labels"]["gripper"][0].bool())] = 2
    obj = s["obj"][0].bool()
    if obj.any():
        oc = cell_index(s["xyz_world"][0][obj].detach().cpu().numpy(), bounds[0], bounds[1], grid_xyz)
        cls[torch.from_numpy(np.unique(oc)).to(device)] = 3
    return cls[cell_idx]


def unit(x):
    return F.normalize(x.float(), dim=-1, eps=1e-6)


class Acc:
    """Sums of per-cell values by group, for cell-weighted means."""

    def __init__(self):
        self.s, self.n = {}, {}

    def add(self, key, v):
        self.s[key] = self.s.get(key, 0.0) + float(v.sum())
        self.n[key] = self.n.get(key, 0) + int(v.numel())

    def means(self):
        return {k: self.s[k] / max(self.n[k], 1) for k in self.s} | {f"n_{k}": self.n[k] for k in self.n}


def feature_metrics(m, s, cells, counts, cls, pairs, V, acc, frame_res):
    """Question 2 for one frame: adds per-cell cosines to acc and point-level scores to frame_res."""
    model = m.model
    idx, feat = cells
    mu = model.feat_mu.float()
    t = unit(feat)
    g = t - mu
    g_hat = model.decode_features(s["z"], torch.zeros_like(idx), idx).float()
    t_hat = unit(g_hat + mu)
    k = model.latent_feat
    per = {
        "cos": (t_hat * t).sum(-1),
        "cos_centred": (unit(g_hat) * unit(g)).sum(-1),
        "mean_baseline_cos": (unit(mu)[None] * t).sum(-1),
    }
    if V is not None:
        proj = g @ V.T  # (M, n_components)
        for kk in sorted(set(KS) | {k}):
            if kk <= V.shape[0]:
                gh = proj[:, :kk] @ V[:kk]
                per[f"oracle_k{kk}_cos"] = (unit(gh + mu) * t).sum(-1)
                per[f"oracle_k{kk}_cos_centred"] = (unit(gh) * unit(g)).sum(-1)
    bins = torch.as_tensor(counts, device=idx.device)
    for name, v in per.items():
        acc.add(name, v)
        for ci, cname in enumerate(CLASSES):
            sel = cls == ci
            if sel.any():
                acc.add(f"{name}/{cname}", v[sel])
        if name in ("cos", "cos_centred"):
            for lo, hi in COUNT_BINS:
                sel = (bins >= lo) & (bins <= hi)
                if sel.any():
                    acc.add(f"{name}/points_{lo}-{hi if hi < 10**9 else 'inf'}", v[sel])
    cell_idx, pair_cell, pair_vec, pair_w = pairs
    assert len(cell_idx) == len(idx), "feature cells and point pairs disagree"
    mu_np, th = mu.cpu().numpy(), t_hat.cpu().numpy()
    frame_res["point_cos"] = point_level_cos(th, pair_cell, pair_vec, pair_w)
    frame_res["point_cos_centred"] = point_level_cos(th, pair_cell, pair_vec, pair_w, offset=mu_np)
    tn = t.cpu().numpy()
    frame_res["point_ceiling_cos"] = point_level_cos(tn, pair_cell, pair_vec, pair_w)
    frame_res["point_ceiling_cos_centred"] = point_level_cos(tn, pair_cell, pair_vec, pair_w, offset=mu_np)
    return dict(idx=idx, t=t, g=g, g_hat=g_hat, t_hat=t_hat)


def latent_at(z, idx):
    return z[0].flatten(1)[:, idx].T.float()  # (M, C)


def temporal(prev, cur, z_prev, z_cur, base, acc):
    """Question 4: changes between consecutive frames at cells occupied in both."""
    common, ip, ic = np.intersect1d(prev["idx"].cpu().numpy(), cur["idx"].cpu().numpy(), return_indices=True)
    if not len(common):
        return
    ip, ic, cidx = (torch.from_numpy(a).to(cur["idx"].device) for a in (ip, ic, common))
    zp, zc = latent_at(z_prev, cidx), latent_at(z_cur, cidx)
    acc.add("change_latent_feat", 1 - (unit(zp[:, base:]) * unit(zc[:, base:])).sum(-1))
    acc.add("change_latent_geo", 1 - (unit(zp[:, : base - 4]) * unit(zc[:, : base - 4])).sum(-1))
    acc.add("change_latent_col", 1 - (unit(zp[:, base - 4 : base]) * unit(zc[:, base - 4 : base])).sum(-1))
    acc.add("change_true_centred", 1 - (unit(prev["g"][ip]) * unit(cur["g"][ic])).sum(-1))
    acc.add("change_recon_centred", 1 - (unit(prev["g_hat"][ip]) * unit(cur["g_hat"][ic])).sum(-1))
    acc.add("change_true", 1 - (prev["t"][ip] * cur["t"][ic]).sum(-1))
    acc.add("change_recon", 1 - (prev["t_hat"][ip] * cur["t_hat"][ic]).sum(-1))


# --------------------------------------------------------------------------------------------------------------- probe
def probe_rows(m, s, idx, cls, true_t, cur, rng, max_scene):
    """Cells kept for the probe: every non-scene cell and up to max_scene scene cells. true_t: the true cell features
    (unit length); cur: the reconstruction of a feature model, or None."""
    keep = torch.nonzero(cls > 0)[:, 0]
    sc = torch.nonzero(cls == 0)[:, 0]
    if len(sc) > max_scene:
        sc = sc[torch.from_numpy(rng.choice(len(sc), max_scene, replace=False)).to(sc.device)]
    keep = torch.cat([keep, sc])
    z = latent_at(s["z"], idx[keep])
    base = m.model.base_latent_channels if hasattr(m.model, "base_latent_channels") else z.shape[1]
    rows = dict(y=cls[keep].cpu(), latent_geo_col=z[:, :base].cpu(), true=true_t[keep].half().cpu())
    if cur is not None:
        rows.update(recon=cur["t_hat"][keep].half().cpu(), latent_feat=z[:, base:].cpu())
    return rows


def train_probe(tr, te, device, steps=600, seed=0):
    torch.manual_seed(seed)
    Xtr, ytr, Xte, yte = tr[0].float().to(device), tr[1].to(device), te[0].float().to(device), te[1].to(device)
    classes = sorted(set(ytr.tolist()) & set(yte.tolist()))
    remap = torch.full((len(CLASSES),), -1, dtype=torch.long, device=device)
    remap[torch.tensor(classes, device=device)] = torch.arange(len(classes), device=device)
    keep_tr, keep_te = remap[ytr] >= 0, remap[yte] >= 0
    Xtr, ytr, Xte, yte = Xtr[keep_tr], remap[ytr[keep_tr]], Xte[keep_te], remap[yte[keep_te]]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    w = 1.0 / torch.bincount(ytr, minlength=len(classes)).float().clamp(min=1)
    lin = torch.nn.Linear(Xtr.shape[1], len(classes)).to(device)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(steps):
        b = torch.randint(0, len(Xtr), (min(16384, len(Xtr)),), device=device)
        loss = F.cross_entropy(lin(Xtr[b]), ytr[b], weight=w / w.sum() * len(classes))
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = lin(Xte).argmax(1)
    res = {}
    recalls = []
    for j, c in enumerate(classes):
        tp = float(((pred == j) & (yte == j)).sum())
        p, r = tp / max(float((pred == j).sum()), 1), tp / max(float((yte == j).sum()), 1)
        recalls.append(r)
        res[f"f1_{CLASSES[c]}"] = 2 * p * r / max(p + r, 1e-8)
    res["balanced_acc"] = float(np.mean(recalls))
    return res


def stack(rows, key):
    return torch.cat([r[key] for r in rows]), torch.cat([r["y"] for r in rows])


# ---------------------------------------------------------------------------------------------------------------- main
def evaluate(name, path, a, ctx):
    device, T_, bounds = ctx["device"], ctx["task"], ctx["bounds"]
    grid_xyz = tuple(T_["grid"])
    m, ck = load_run(path, device, a.recipe == "full", ctx["lpips"], *ctx["val_ds"].world_bounds())
    has_feat = bool(getattr(m.model, "latent_feat", 0))
    base = getattr(m.model, "base_latent_channels", m.model.latent_channels)
    print(f"[{name}] {path}: epoch {ck.get('epoch')}, feature channels {getattr(m.model, 'latent_feat', 0)}", flush=True)
    for ds in (ctx["val_ds"], ctx["train_ds"]):
        if ds is not None:
            ds.pos_mean, ds.pos_std = m.pos_mean, m.pos_std
    V = ctx["components"].to(device) if (has_feat and ctx["components"] is not None) else None
    pf = ctx["pf"]
    rng = np.random.default_rng(0)
    rows, acc_f, acc_t, probe_val, probe_train = [], Acc(), Acc(), [], []
    loader = DataLoader(Subset(ctx["val_ds"], ctx["val_idx"]), batch_size=1, shuffle=False, num_workers=a.num_workers)
    prev = None
    t0 = time.time()
    for (ep, t), batch in zip(ctx["frames"], loader):
        assert int(batch["ep_idx"][0]) == ep and int(batch["frame_idx"][0]) == t
        torch.manual_seed(ep * 100003 + t)
        m.stash = {}
        with torch.no_grad():
            _, core, terms = step(m, batch, False, True, ctx["val_frames"], 10**6, 0.3, 0.1, None)
            s = m.stash
            res = dict(episode=ep, t=t, core=core, **{f"loss_{k}": float(v) for k, v in terms.items()})
            res.update(recon_metrics(m, s, grid_xyz))
            cur = None
            if pf is not None:
                idx = batch["feat_cell_idx"][0].to(device).long()
                cls = cell_classes(s, idx, bounds, grid_xyz, device)
                if has_feat:
                    _, _, counts = pf.frame(ep, t)
                    cur = feature_metrics(m, s, (idx, batch["feat_cell"][0].to(device)), counts, cls, pf.frame_pairs(ep, t), V, acc_f, res)
                    cur["z"] = s["z"]
                    if prev is not None and prev["key"] == (ep, t - 1):
                        temporal(prev, cur, prev["z"], cur["z"], base, acc_t)
                    cur["key"] = (ep, t)
                probe_val.append(probe_rows(m, s, idx, cls, unit(batch["feat_cell"][0].to(device)), cur, rng, a.probe_max_scene))
            prev = cur
        rows.append(res)
    t_val = time.time() - t0
    if pf is not None and ctx["train_ds"] is not None and a.probe_train_frames:
        loader = DataLoader(Subset(ctx["train_ds"], ctx["train_idx"]), batch_size=1, shuffle=False, num_workers=a.num_workers)
        for (ep, t), batch in zip(ctx["train_frames_list"], loader):
            torch.manual_seed(ep * 100003 + t)
            m.stash = {}
            with torch.no_grad():
                step(m, batch, False, False, ctx["train_frames"], 10**6, 0.3, 0.1, None)
                s = m.stash
                idx = batch["feat_cell_idx"][0].to(device).long()
                cls = cell_classes(s, idx, bounds, grid_xyz, device)
                cur, t_ = None, unit(batch["feat_cell"][0].to(device))
                if has_feat:
                    g_hat = m.model.decode_features(s["z"], torch.zeros_like(idx), idx).float()
                    cur = dict(t_hat=unit(g_hat + m.model.feat_mu.float()))
                probe_train.append(probe_rows(m, s, idx, cls, t_, cur, rng, a.probe_max_scene))
    summary = {}
    keys = sorted({k for r in rows for k in r if k not in ("episode", "t")})
    for k in keys:
        v = np.array([r.get(k, np.nan) for r in rows], np.float64)
        summary[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    if has_feat:
        summary.update({f"feat/{k}": v for k, v in acc_f.means().items()})
        summary.update({f"temporal/{k}": v for k, v in acc_t.means().items()})
    if probe_train:
        inputs = ["true", "latent_geo_col"] + (["recon", "latent_feat"] if has_feat else [])
        for key in inputs:  # "true" does not depend on the run: the same number in every column is a sanity check
            for k, v in train_probe(stack(probe_train, key), stack(probe_val, key), device).items():
                summary[f"probe/{key}/{k}"] = v
    summary["eval_seconds_val"] = t_val
    summary["checkpoint"] = str(path)
    summary["epoch"] = ck.get("epoch")
    summary["feature_k"] = int(getattr(m.model, "latent_feat", 0))
    out = Path(a.out)
    (out / f"{name}.json").write_text(json.dumps(dict(summary=summary, frames=rows), indent=1, default=float))
    print(f"[{name}] done in {time.time() - t0:.0f} s", flush=True)
    del m
    torch.cuda.empty_cache()
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="droid_cup_bowl", choices=sorted(TASKS))
    p.add_argument("--data-root", required=True)
    p.add_argument("--run", action="append", required=True, metavar="NAME=CHECKPOINT")
    p.add_argument("--features-root", default=None, help="needed for feature runs, the probe and the class breakdown")
    p.add_argument("--feature-model", default="vino", choices=("vino", "utonia"))
    p.add_argument("--feature-zoom", type=int, default=7)
    p.add_argument("--feature-stats", default=None, help="npz from feature_stats.py: PCA components for the linear oracle")
    p.add_argument("--recipe", default="full", choices=("minimal", "full"))
    p.add_argument("--frames-per-episode", type=int, default=8, help="frame pairs per validation episode")
    p.add_argument("--probe-train-frames", type=int, default=2, help="frames per training episode for the probe, 0 = no probe")
    p.add_argument("--probe-max-scene", type=int, default=800)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--out", required=True)
    wandb_run.add_args(p)
    a = p.parse_args()
    device = "cuda"
    T_ = TASKS[a.task]
    bounds = ([T_["x_range"][0], T_["y_range"][0], T_["z_range"][0]], [T_["x_range"][1], T_["y_range"][1], T_["z_range"][1]])
    runs = [r.split("=", 1) for r in a.run]
    feat_of = {name: torch.load(path, map_location="cpu", weights_only=False)["args"].get("feat") for name, path in runs}
    root = Path(a.data_root) / T_["datasets"][0]
    val_ds = AlohaPackedPCDataset([str(root / "val")], n_points=N_POINTS, point_bounds=bounds)
    pf = None
    if a.features_root:
        cfgs = {(c["model"], int(c["zoom"])) for c in feat_of.values() if c}
        if len(cfgs) > 1:
            raise SystemExit(f"runs use different feature sets {cfgs}: evaluate them separately")
        ck0 = next((c for c in feat_of.values() if c), None)
        model_name, zoom = (ck0["model"], int(ck0["zoom"])) if ck0 else (a.feature_model, a.feature_zoom)
        pf = PointFeatures(a.features_root, model_name, zoom, bounds[0], bounds[1], T_["grid"])
        val_ds = WithFeatureCells(val_ds, pf)
    frames = fixed_frames(val_ds.ds if pf is not None else val_ds, a.frames_per_episode)
    where = index_of(val_ds.ds if pf is not None else val_ds)
    ctx = dict(device=device, task=T_, bounds=bounds, pf=pf, val_ds=val_ds, frames=frames, val_idx=[where[k] for k in frames],
               val_frames=Frames(val_ds.files, device, gripper=a.recipe == "full"), train_ds=None,
               lpips=lpips.LPIPS(net="vgg", verbose=False).to(device).eval(), components=None)
    if a.feature_stats:
        ctx["components"] = torch.from_numpy(np.load(a.feature_stats)["components"]).float()
    if pf is not None and a.probe_train_frames:
        tr = WithFeatureCells(AlohaPackedPCDataset([str(root / "train")], n_points=N_POINTS, point_bounds=bounds), pf)
        tw = index_of(tr.ds)
        tl = []
        for ep in sorted({k[0] for k in tw}):
            T = max(t for (e, t) in tw if e == ep) + 1
            tl += [(ep, int(t)) for t in np.unique(np.linspace(0, T - 1, a.probe_train_frames + 2).round().astype(int))[1:-1]]
        ctx.update(train_ds=tr, train_frames_list=tl, train_idx=[tw[k] for k in tl], train_frames=Frames(tr.files, device, gripper=a.recipe == "full"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "frames.json").write_text(json.dumps(frames))
    print(f"{len(frames)} validation frames ({a.frames_per_episode} pairs per episode); runs: {[r[0] for r in runs]}", flush=True)
    run = wandb_run.Run(a, dict(vars(a), frames=len(frames)), out, "eval")
    results = {}
    for name, path in runs:
        results[name] = evaluate(name, path, a, ctx)
        run.log({f"{name}/{k}": v for k, v in results[name].items() if isinstance(v, (int, float))})
    names = [r[0] for r in runs]
    (out / "summary.json").write_text(json.dumps({n: results[n] for n in names}, indent=1, default=float))
    keys = sorted({k for n in names for k, v in results[n].items() if isinstance(v, (int, float))})
    lines = ["| metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k in keys:
        cells = []
        for n in names:
            v = results[n].get(k)
            cells.append("" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.4g}")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    if run.run is not None:
        import wandb

        run.run.log({"summary": wandb.Table(columns=["metric"] + names, data=[[k] + [results[n].get(k) for n in names] for k in keys])})
    run.finish()
    print(f"wrote {out / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
