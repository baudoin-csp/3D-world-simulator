"""Train a separate feature dynamics model next to a frozen geometry dynamics model.

The geometry and colour channels of the latent are those of the frozen autoencoder, so the trained geometry dynamics
model (dyn_100pct) keeps predicting them, unchanged and frozen. A second model of the same architecture predicts only
the k feature channels. Per step it reads:
- the history of all 8 + k channels (geometry and colour as the geometry model rolled them out, features as this
  model predicted them), with the history noise of upstream's training;
- the actions;
- in the future slot, the geometry and colour that the geometry model predicts for the next frame, and noise in the
  feature channels.
Its loss is upstream's weighted MSE (objects weighted by --object-alpha), on the feature channels only. Training rolls
both models out autoregressively, as at test time (--future-geo gt uses the true next geometry instead).

    python scripts/train_feature_dynamics.py --latent-dir $LAT/vino7_k8/train --val-latent-dir $LAT/vino7_k8/val \\
        --geo-model $CK/dyn_100pct/run/checkpoints/latest.pth --init-expand $CK/dyn_100pct/run/checkpoints/latest.pth \\
        --out-dir $RUNS/fdyn_vino7_k8
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets.latent_seq import LatentSeqDataset  # noqa: E402
from models.dynamics_coarse3d import CoarseDynamics3D  # noqa: E402
from train_dynamics import DISCOUNT, INFER_HIST_NOISE, MAX_HIST_NOISE, expand_state, forward, predict, weighted_mse  # noqa: E402
import wandb_run  # noqa: E402


def load_geo(path, device):
    """The frozen geometry dynamics model and its action normalisation."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd, a = ck["model_state_dict"], ck["args"]
    m = build(int(sd["out.weight"].shape[0]), int(sd["action_ch.0.weight"].shape[1]), int(a["n_history"]))
    m.load_state_dict(sd)
    m.to(device).eval().requires_grad_(False)
    return m, np.asarray(ck["action_mean"], np.float32), np.asarray(ck["action_std"], np.float32), sd


def build(C, action_dim, n_history):
    return CoarseDynamics3D(latent_channels=C, action_dim=action_dim, n_history=n_history, n_future=1, width=56,
                            action_emb_dim=128, n_levels=3, film=True)


def feat_forward(model, z_hist, act_hist, act_next, ns_hist, future_gc):
    """The feature model's prediction (B, 1, C, ...): the future slot holds the given geometry and colour and noise in
    the feature channels; only the feature channels of the output are used."""
    B, _, C, nz, H, W = z_hist.shape
    k = C - future_gc.shape[2]
    z_next = torch.cat([future_gc, torch.randn(B, 1, k, nz, H, W, device=z_hist.device, dtype=z_hist.dtype)], 2)
    return forward(model, z_hist, act_hist, act_next, ns_hist, z_next)


@torch.no_grad()
def joint_predict(geo, feat, z_hist, act_hist, act_next, base, hist_noise=INFER_HIST_NOISE):
    """One step of the joint rollout: geometry and colour from the geometry model, features from the feature model.
    z_hist (B, n, 8 + k, ...) -> (B, 1, 8 + k, ...)."""
    B, n = z_hist.shape[:2]
    g = predict(geo, z_hist[:, :, :base], act_hist, act_next, hist_noise).to(z_hist.dtype)
    f = feat_forward(feat, z_hist, act_hist, act_next, torch.full((B, n), hist_noise, device=z_hist.device), g)
    return torch.cat([g, f[:, :, base:].to(g.dtype)], 2)


@torch.no_grad()
def validate(geo, feat, loader, n_hist, max_ar, val_iters, device, base):
    feat.eval()
    s = dict(feat=0.0, geo=0.0, col=0.0, feat_last=0.0, persist_feat=0.0)
    n = n_last = 0
    for bi, batch in enumerate(loader):
        if bi >= val_iters:
            break
        z, act = batch["z_seq"].to(device), batch["actions"].to(device)
        z_hist = z[:, :n_hist]
        last = z[:, n_hist - 1, base:]
        for step in range(1 + max_ar):
            t = n_hist + step
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = joint_predict(geo, feat, z_hist, act[:, t - n_hist : t], act[:, t : t + 1], base)
            pred = pred.float()
            sq = (pred[:, 0] - z[:, t]) ** 2
            s["feat"] += sq[:, base:].mean().item()
            s["geo"] += sq[:, : base - 4].mean().item()
            s["col"] += sq[:, base - 4 : base].mean().item()
            s["persist_feat"] += ((last - z[:, t, base:]) ** 2).mean().item()
            n += 1
            if step == max_ar:
                s["feat_last"] += sq[:, base:].mean().item()
                n_last += 1
            z_hist = torch.cat([z_hist, pred], 1)[:, -n_hist:]
    feat.train()
    return {k: v / max(n_last if k.endswith("_last") else n, 1) for k, v in s.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--latent-dir", required=True)
    p.add_argument("--val-latent-dir", required=True)
    p.add_argument("--geo-model", required=True, help="trained geometry dynamics checkpoint (dyn_100pct), kept frozen")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--init-expand", default=None, help="start the feature model from this geometry dynamics checkpoint, widened")
    p.add_argument("--future-geo", default="pred", choices=("pred", "gt"), help="geometry in the future slot during training")
    p.add_argument("--n-history", type=int, default=8)
    p.add_argument("--ar-schedule", type=int, nargs="+", default=[1, 2, 4, 6, 8, 10])
    p.add_argument("--ar-schedule-epochs", type=int, nargs="+", default=[10, 20, 30, 40, 50, 150])
    p.add_argument("--object-alpha", type=float, default=20.0)
    p.add_argument("--lr", type=float, default=8e-5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--val-iters", type=int, default=40)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--save-interval", type=int, default=10)
    p.add_argument("--resume", default=None)
    p.add_argument("--seed", type=int, default=0)
    wandb_run.add_args(p)
    a = p.parse_args()
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    device = "cuda"
    out = Path(a.out_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    geo, amean, astd, geo_sd = load_geo(a.geo_model, device)
    n_hist = a.n_history
    if geo.T - 1 != n_hist:
        raise SystemExit(f"the geometry model uses {geo.T - 1} history frames, not {n_hist}")
    seq_len = n_hist + 1 + max(a.ar_schedule)
    train_ds = LatentSeqDataset(a.latent_dir, seq_len, action_mean=amean, action_std=astd)
    val_ds = LatentSeqDataset(a.val_latent_dir, seq_len, action_mean=amean, action_std=astd)
    groups = train_ds.latent_groups
    base, C = groups[0] + groups[1], sum(groups)
    if groups[2] == 0 or base != geo.C or val_ds.latent_groups != groups:
        raise SystemExit(f"latent groups {groups} / {val_ds.latent_groups} do not fit a geometry model of {geo.C} channels")
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers, drop_last=True)
    raw = build(C, train_ds.action_dim, n_hist)  # on the CPU until the widened weights are copied in
    if a.init_expand and not a.resume:
        old = torch.load(a.init_expand, map_location="cpu", weights_only=False)["model_state_dict"]
        state, loaded, skipped = expand_state(old, raw.state_dict(), int(old["out.weight"].shape[0]), C, raw.T)
        if skipped:
            raise SystemExit(f"--init-expand: tensors not mapped: {skipped}")
        raw.load_state_dict(state)
        print(f"init-expand: {len(loaded)} tensors from {a.init_expand}", flush=True)
    raw = raw.to(device)
    model = torch.compile(raw)
    opt = torch.optim.AdamW(raw.parameters(), lr=a.lr, weight_decay=0.0001)
    start, best = 0, float("inf")
    if a.resume:
        ck = torch.load(a.resume, map_location=device, weights_only=False)
        raw.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        start, best = ck["epoch"] + 1, ck["best_val"]
    cw = torch.cat([torch.zeros(base), torch.ones(C - base)]).to(device)  # loss on the feature channels only
    print(f"latent groups {groups}; feature model of {sum(p_.numel() for p_ in raw.parameters()):,} parameters; "
          f"geometry model frozen ({a.geo_model})", flush=True)
    run = wandb_run.Run(a, dict(vars(a), latent_groups=list(groups)), out, "feature_dynamics")
    for epoch in range(start, a.ar_schedule_epochs[-1]):
        model.train()
        max_ar = next((ar for end, ar in zip(a.ar_schedule_epochs, a.ar_schedule) if epoch < end), a.ar_schedule[-1])
        total, it, t0 = 0.0, iter(train_loader), time.time()
        for _ in range(a.iters):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(train_loader)
                batch = next(it)
            z, act = batch["z_seq"].to(device, non_blocking=True), batch["actions"].to(device, non_blocking=True)
            w = 1.0 + (a.object_alpha - 1.0) * batch["obj_occ"].to(device, non_blocking=True)
            opt.zero_grad()
            z_hist = z[:, :n_hist].clone()
            B = z.shape[0]
            for ar in range(1 + max_ar):
                t = n_hist + ar
                ah, an = act[:, t - n_hist : t], act[:, t : t + 1]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    g = predict(geo, z_hist[:, :, :base], ah, an).float()
                    fut = g if a.future_geo == "pred" else z[:, t : t + 1, :base]
                    ns = torch.rand(B, n_hist, device=device) * MAX_HIST_NOISE
                    noisy = z_hist + torch.randn_like(z_hist) * ns[:, :, None, None, None, None]
                    pred = feat_forward(model, noisy, ah, an, ns, fut)
                pred = pred.float()
                loss = DISCOUNT**ar * weighted_mse(pred[:, 0], z[:, t], w[:, t].unsqueeze(1), cw)
                loss.backward()
                total += loss.item()
                nxt = torch.cat([g if a.future_geo == "pred" else z[:, t : t + 1, :base], pred[:, :, base:].detach()], 2)
                z_hist = torch.cat([z_hist, nxt], 1)[:, -n_hist:]
            torch.nn.utils.clip_grad_norm_(raw.parameters(), 10.0)
            opt.step()
        train_s = time.time() - t0
        vs = validate(geo, raw, val_loader, n_hist, max_ar, a.val_iters, device, base)
        val = vs["feat"]
        print(f"[ep {epoch}] ar {max_ar} train {total / a.iters:.5f} val feat {val:.5f} (last {vs['feat_last']:.5f}, "
              f"repeat last frame {vs['persist_feat']:.5f}; geo {vs['geo']:.5f} col {vs['col']:.5f}) "
              f"{a.iters / max(train_s, 1e-6):.2f} it/s", flush=True)
        rec = dict(epoch=epoch, max_ar=max_ar, train=total / a.iters, iters_per_s=a.iters / max(train_s, 1e-6),
                   **{f"val_{k}": v for k, v in vs.items()})
        if torch.cuda.is_available():
            rec["gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
        with open(out / "metrics.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        logd = {"train/loss": rec["train"], "train/max_ar": max_ar, "train/iters_per_s": rec["iters_per_s"]}
        logd.update({f"val/{k}": v for k, v in vs.items()})
        if "gpu_mem_gb" in rec:
            logd["sys/gpu_mem_gb"] = rec["gpu_mem_gb"]
        run.log(logd, step=epoch)
        ck = dict(model_state_dict=raw.state_dict(), optimizer_state_dict=opt.state_dict(), epoch=epoch, best_val=best,
                  action_mean=amean, action_std=astd,
                  args=dict(vars(a), latent_groups=list(groups), role="feature", geo_model=str(a.geo_model)))
        torch.save(ck, out / "checkpoints" / "latest.pth")
        # the validation rollout gets longer with the curriculum, so only epochs at the final length compete for best
        if max_ar == a.ar_schedule[-1] and val < best:
            best = ck["best_val"] = val
            torch.save(ck, out / "checkpoints" / "best.pth")
        if (epoch + 1) % a.save_interval == 0:
            torch.save(ck, out / "checkpoints" / f"model_{epoch}.pth")
    run.summary(dict(best_val=best))
    run.finish()


if __name__ == "__main__":
    main()
