"""Evaluate dynamics models by open-loop rollouts on the validation latents (question 5 of AGENT_INSTRUCTIONS.md).

A model is a latent folder, a dynamics checkpoint and the autoencoder that made the latents; for the feature model,
also the feature dynamics checkpoint (train_feature_dynamics.py): then geometry and colour come from the (frozen)
dynamics checkpoint and the features from the feature model, rolled out together.

For every model given with --model, from fixed start frames of every validation episode: seed with the true history,
replay the recorded actions for --horizon steps, and score every step h (h / 15 s) against:
- the true latent of that frame: MSE per latent group (geometry, colour, feature);
- the decoded true latent: occupancy F1 of a free decode of the prediction, at the latent and the finest level;
- for feature models, the true features of that frame: cosine (raw and centred) of the features decoded from the
  prediction, on cells that move (object cells of either frame, and cells that were empty at the last seen frame) and
  on static cells.
Each score comes with "repeat the last frame" (the last true history latent), and the feature scores also with the
autoencoder's own reconstruction of the true latent (the best the dynamics model can reach through this decoder) and
with the true features of the last frame at the same cells.

    python scripts/eval_feature_dynamics.py --task droid_cup_bowl --features-root $FEAT --out eval/dyn \\
        --model reference=$LAT/ref/val,$CK/dyn_100pct/run/checkpoints/latest.pth,$CK/ae_run_a/run/checkpoints/latest.pth \\
        --model vino7_k8=$LAT/vino7_k8/val,$CK/dyn_100pct/run/checkpoints/latest.pth,runs/vino7_k8/checkpoints/best.pth,runs/fdyn_vino7_k8/checkpoints/best.pth

Results: <out>/<model>.json (per step and per start), <out>/summary.json, <out>/summary.md and one W&B run.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets.latent_seq import read_dense_z  # noqa: E402
from datasets.point_features import PointFeatures  # noqa: E402
from models.build import load_vae  # noqa: E402
from models.dynamics_coarse3d import CoarseDynamics3D  # noqa: E402
from tasks import TASKS  # noqa: E402
from train_dynamics import group_slices, predict  # noqa: E402
from train_feature_dynamics import joint_predict  # noqa: E402
import wandb_run  # noqa: E402

FPS = 15.0


def load_dyn(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd, a = ck["model_state_dict"], ck["args"]
    model = CoarseDynamics3D(
        latent_channels=int(sd["out.weight"].shape[0]),
        action_dim=int(sd["action_ch.0.weight"].shape[1]),
        n_history=int(a["n_history"]),
        n_future=1,
        width=56,
        action_emb_dim=128,
        n_levels=3,
        film=True,
    )
    model.load_state_dict(sd)
    return model.to(device).eval(), ck


def episodes(latent_dir):
    return sorted(Path(latent_dir).glob("episode_*_latents.h5"), key=lambda p: int(p.stem.split("_")[1]))


def unit(x):
    return F.normalize(x.float(), dim=-1, eps=1e-6)


def prf1(pred, gt):
    tp = float((pred & gt).sum())
    p, r = tp / max(float(pred.sum()), 1.0), tp / max(float(gt.sum()), 1.0)
    return 2 * p * r / max(p + r, 1e-8)


class Steps:
    """Per-step sums: value[(h, key)] -> (sum, count)."""

    def __init__(self):
        self.d = {}

    def add(self, h, key, v, n=1):
        s, c = self.d.get((h, key), (0.0, 0))
        self.d[(h, key)] = (s + float(v), c + int(n))

    def table(self):
        out = {}
        for (h, k), (s, c) in sorted(self.d.items()):
            out.setdefault(h, {})[k] = s / max(c, 1)
        return out


@torch.no_grad()
def evaluate(name, latent_dir, dyn_path, ae_path, a, ctx, feat_dyn_path=None):
    device = ctx["device"]
    dyn, dck = load_dyn(dyn_path, device)
    fdyn = load_dyn(feat_dyn_path, device)[0] if feat_dyn_path else None
    ae = load_vae(torch.load(ae_path, map_location="cpu", weights_only=False), device)
    has_feat = bool(getattr(ae, "latent_feat", 0))
    pf = ctx["pf"] if has_feat else None
    if has_feat and pf is None:
        raise SystemExit(f"{name}: a feature model needs --features-root")
    n_hist = dyn.T - 1
    amean, astd = np.asarray(dck["action_mean"], np.float32), np.asarray(dck["action_std"], np.float32)
    L = len(ae.grid_shapes) - 1
    st = Steps()
    groups = None
    t0 = time.time()
    n_roll = 0
    for fp in episodes(latent_dir):
        ep = int(fp.stem.split("_")[1])
        with h5py.File(fp, "r") as f:
            z_all = torch.from_numpy(read_dense_z(f)).to(device)  # (T, C, nz, ny, nx)
            act = torch.from_numpy((f["action"][:].astype(np.float32) - amean) / astd).to(device)
            obj = torch.from_numpy(f["obj_occ"][:].astype(np.float32)).to(device) > 0.5 if "obj_occ" in f else None
            g = tuple(int(v) for v in f.attrs.get("latent_groups", (z_all.shape[1] - 4, 4, 0)))
        if groups is None:
            groups = g
        expect = (dyn.C, fdyn.C) if fdyn is not None else (dyn.C,)
        ok = (g[0] + g[1], z_all.shape[1]) == expect if fdyn is not None else z_all.shape[1] == dyn.C
        assert g == groups and ok, f"{fp}: latent groups {g}, dynamics models expect {expect} channels"
        sl = group_slices(groups)
        T = z_all.shape[0]
        last = T - a.horizon - 1
        if last < n_hist - 1:
            continue
        starts = np.unique(np.linspace(n_hist - 1, last, a.starts_per_episode).round().astype(int))
        dec_cache = {}

        def occ(t, z=None):
            """Free-decode occupancy at level 0 and the finest level, of a latent (cached for true latents)."""
            if z is None and t in dec_cache:
                return dec_cache[t]
            out = ae.decode((z_all[t : t + 1] if z is None else z).float(), occ_mask_0=None, use_gt_mask=False)
            r = (out["scene_occ_0"] > 0).reshape(-1), (out[f"scene_occ_{L}"] > 0).reshape(-1)
            if z is None:
                dec_cache[t] = r
            return r

        for s0 in starts:  # s0 = last seen frame
            torch.manual_seed(ep * 100003 + int(s0))
            z_hist = z_all[s0 - n_hist + 1 : s0 + 1][None]
            z_last = z_all[s0 : s0 + 1]
            if has_feat:
                last_idx, last_feat, _ = pf.frame(ep, int(s0))
                last_lookup = {int(c): i for i, c in enumerate(last_idx)}
                last_t = unit(torch.from_numpy(last_feat).to(device))
            for h in range(1, a.horizon + 1):
                t = s0 + h
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if fdyn is not None:
                        pred = joint_predict(dyn, fdyn, z_hist, act[None, t - n_hist : t], act[None, t : t + 1], groups[0] + groups[1])
                    else:
                        pred = predict(dyn, z_hist, act[None, t - n_hist : t], act[None, t : t + 1])
                pred = pred.float()
                z_hist = torch.cat([z_hist, pred], 1)[:, -n_hist:]
                zp, zt = pred[0, 0], z_all[t]
                for gname, s_ in sl.items():
                    st.add(h, f"mse_{gname}", ((zp[s_] - zt[s_]) ** 2).mean())
                    st.add(h, f"persist_mse_{gname}", ((z_last[0, s_] - zt[s_]) ** 2).mean())
                st.add(h, "mse", ((zp - zt) ** 2).mean())
                gt0, gtL = occ(t)
                p0, pL = occ(None, pred[0])
                q0, qL = occ(s0)
                st.add(h, "occ_f1_l0", prf1(p0, gt0))
                st.add(h, f"occ_f1_l{L}", prf1(pL, gtL))
                st.add(h, "persist_occ_f1_l0", prf1(q0, gt0))
                st.add(h, f"persist_occ_f1_l{L}", prf1(qL, gtL))
                if has_feat:
                    idx_np, feat, _ = pf.frame(ep, int(t))
                    idx = torch.from_numpy(idx_np).to(device)
                    tt = unit(torch.from_numpy(feat).to(device))
                    mu = ae.feat_mu.float()
                    gg = tt - mu
                    cb = torch.zeros_like(idx)
                    zf = pred[:, 0]
                    if a.renorm_feat:  # predicted feature channels back to unit length, as the decoder was trained on
                        zf = zf.clone()
                        zf[:, groups[0] + groups[1] :] = F.normalize(zf[:, groups[0] + groups[1] :], dim=1, eps=1e-8)
                    variants = {
                        "pred": ae.decode_features(zf, cb, idx).float(),
                        "persist_latent": ae.decode_features(z_last.float(), cb, idx).float(),
                        "ae_recon": ae.decode_features(zt[None].float(), cb, idx).float(),
                    }
                    new = torch.tensor([int(c) not in last_lookup for c in idx_np], device=device)
                    moving = new.clone()
                    if obj is not None:
                        moving |= obj[t].reshape(-1)[idx] | obj[s0].reshape(-1)[idx]
                    masks = {"all": torch.ones_like(moving), "moving": moving, "static": ~moving}
                    for vname, gh in variants.items():
                        c_raw = (unit(gh + mu) * tt).sum(-1)
                        c_cen = (unit(gh) * unit(gg)).sum(-1)
                        for mname, mk in masks.items():
                            if mk.any():
                                st.add(h, f"feat_cos_{vname}/{mname}", c_raw[mk].sum(), int(mk.sum()))
                                st.add(h, f"feat_cos_centred_{vname}/{mname}", c_cen[mk].sum(), int(mk.sum()))
                    seen = ~new
                    if seen.any():  # true features of the last seen frame at the same cells
                        j = torch.tensor([last_lookup[int(c)] for c in idx_np[seen.cpu().numpy()]], device=device)
                        prev_t = last_t[j]
                        c_raw = (prev_t * tt[seen]).sum(-1)
                        c_cen = (unit(prev_t - mu) * unit(gg[seen])).sum(-1)
                        stat = ~moving[seen]
                        for mname, mk in {"all": torch.ones_like(stat), "moving": ~stat, "static": stat}.items():
                            if mk.any():
                                st.add(h, f"feat_cos_persist_true/{mname}", c_raw[mk].sum(), int(mk.sum()))
                                st.add(h, f"feat_cos_centred_persist_true/{mname}", c_cen[mk].sum(), int(mk.sum()))
                    st.add(h, "moving_cell_share", moving.float().mean())
            n_roll += 1
        print(f"  [{name}] episode {ep}: {len(starts)} rollouts", flush=True)
    table = st.table()
    summary = dict(rollouts=n_roll, horizon=a.horizon, n_history=n_hist, latent_groups=list(groups or ()), seconds=time.time() - t0)
    for h in (1, a.horizon // 2, a.horizon):
        if h in table:
            summary.update({f"h{h}/{k}": v for k, v in table[h].items()})
    mean = {}
    for h, row in table.items():
        for k, v in row.items():
            mean.setdefault(k, []).append(v)
    summary.update({f"mean/{k}": float(np.mean(v)) for k, v in mean.items()})
    out = Path(a.out)
    (out / f"{name}.json").write_text(json.dumps(dict(summary=summary, per_step={int(h): r for h, r in table.items()}), indent=1))
    return summary, table


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="droid_cup_bowl", choices=sorted(TASKS))
    p.add_argument("--model", action="append", required=True, metavar="NAME=LATENT_DIR,DYN_CKPT,AE_CKPT[,FEATURE_DYN_CKPT]")
    p.add_argument("--features-root", default=None)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--starts-per-episode", type=int, default=6)
    p.add_argument("--renorm-feat", action="store_true", help="rescale predicted feature channels to unit length before decoding")
    p.add_argument("--out", required=True)
    wandb_run.add_args(p)
    a = p.parse_args()
    T_ = TASKS[a.task]
    bounds = ([T_["x_range"][0], T_["y_range"][0], T_["z_range"][0]], [T_["x_range"][1], T_["y_range"][1], T_["z_range"][1]])
    models = []
    for spec in a.model:
        name, rest = spec.split("=", 1)
        parts = rest.split(",")
        models.append((name, *parts[:3], parts[3] if len(parts) > 3 else None))
    pf = None
    feats = {}
    for name, _, _, ae, _ in models:
        c = torch.load(ae, map_location="cpu", weights_only=False)["args"].get("feat")
        if c:
            feats[(c["model"], int(c["zoom"]))] = name
    if len(feats) > 1:
        raise SystemExit(f"models use different feature sets {list(feats)}: evaluate them separately")
    if feats and a.features_root:
        (fm, fz), = feats
        pf = PointFeatures(a.features_root, fm, fz, bounds[0], bounds[1], T_["grid"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = dict(device="cuda", pf=pf)
    run = wandb_run.Run(a, vars(a), out, "eval")
    results, tables = {}, {}
    for name, lat, dyn, ae, fdyn in models:
        results[name], tables[name] = evaluate(name, lat, dyn, ae, a, ctx, fdyn)
    for h in range(1, a.horizon + 1):  # one W&B step per horizon step, every model in it
        row = {"horizon_s": h / FPS}
        for name, table in tables.items():
            row.update({f"{name}/{k}": v for k, v in table.get(h, {}).items()})
        run.log(row, step=h)
    names = [m_[0] for m_ in models]
    (out / "summary.json").write_text(json.dumps(results, indent=1))
    keys = sorted({k for n in names for k, v in results[n].items() if isinstance(v, (int, float))})
    lines = ["| metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join("" if results[n].get(k) is None else f"{results[n][k]:.4g}" for n in names) + " |")
    (out / "summary.md").write_text(f"Horizon h in steps of 1/{FPS:.0f} s.\n\n" + "\n".join(lines) + "\n")
    run.finish()
    print(f"wrote {out / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
