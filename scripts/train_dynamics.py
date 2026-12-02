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
from datasets.latent_seq import LatentSeqDataset
from models.dynamics_coarse3d import CoarseDynamics3D
import wandb_run

MAX_HIST_NOISE, INFER_HIST_NOISE, DISCOUNT = 0.4, 0.1, 0.95


def forward(model, z_hist, act_hist, act_next, ns_hist, z_next):
    B, n = z_hist.shape[:2]
    noise = torch.cat([ns_hist, torch.ones(B, 1, device=z_hist.device)], 1)
    actions = torch.cat([act_hist, act_next], 1).permute(1, 0, 2)
    return model(torch.cat([z_hist, z_next], 1), actions, noise_std=noise)[:, -1:]


def predict_train(model, z_hist, act_hist, act_next):
    B, n, C, nz, H, W = z_hist.shape
    device = z_hist.device
    ns = torch.rand(B, n, device=device) * MAX_HIST_NOISE
    noisy = z_hist + torch.randn_like(z_hist) * ns[:, :, None, None, None, None]
    return forward(model, noisy, act_hist, act_next, ns, torch.randn(B, 1, C, nz, H, W, device=device))


@torch.no_grad()
def predict(model, z_hist, act_hist, act_next, hist_noise=INFER_HIST_NOISE):
    B, n, C, nz, H, W = z_hist.shape
    device = z_hist.device
    return forward(
        model,
        z_hist,
        act_hist,
        act_next,
        torch.full((B, n), hist_noise, device=device),
        torch.randn(B, 1, C, nz, H, W, device=device),
    )


GROUP_NAMES = ("geo", "col", "feat")


def weighted_mse(pred, gt, w, cw=None):
    """Cell- and channel-weighted MSE. pred, gt (B,C,Z,Y,X); w (B,1,Z,Y,X); cw (C,) or None.

    Normalised by the total weight, so with cw all ones this is the original loss."""
    sq = (pred - gt) ** 2
    if cw is not None:
        w = w * cw.view(1, -1, 1, 1, 1)
    return (sq * w).sum() / w.expand_as(sq).sum().clamp(min=1.0)


def channel_weights(groups, group_weights, device):
    """Per-channel weights from group sizes (geo, col, feat) and one weight per group."""
    groups = [int(g) for g in groups]
    gw = list(group_weights) + [1.0] * (len(groups) - len(group_weights))
    return torch.cat([torch.full((n,), float(v)) for n, v in zip(groups, gw)]).to(device)


def group_slices(groups):
    out, a = {}, 0
    for name, n in zip(GROUP_NAMES, groups):
        if n:
            out[name] = slice(a, a + n)
        a += n
    return out


def validate(model, loader, n_hist, max_ar, val_iters, device, groups, cw):
    """Autoregressive validation. Returns the channel-weighted MSE (the checkpoint criterion, equal to the
    plain MSE when every group weight is 1), the plain MSE, and the MSE of each latent group, averaged over
    all rollout steps and at the last step."""
    model.eval()
    sl = group_slices(groups)
    sums = {k: 0.0 for k in ["mse", *sl, *(f"{g}_last" for g in sl)]}
    n = n_last = 0
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if bi >= val_iters:
                break
            z, act = batch["z_seq"].to(device), batch["actions"].to(device)
            z_hist = z[:, :n_hist]
            for step in range(1 + max_ar):
                t = n_hist + step
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = predict(model, z_hist, act[:, t - n_hist : t], act[:, t : t + 1])
                pred = pred.float()
                sq = (pred - z[:, t : t + 1]) ** 2
                sums["mse"] += sq.mean().item()
                for g, s_ in sl.items():
                    v = sq[:, :, s_].mean().item()
                    sums[g] += v
                    if step == max_ar:
                        sums[f"{g}_last"] += v
                n += 1
                n_last += step == max_ar
                z_hist = torch.cat([z_hist, pred], 1)[:, -n_hist:]
    out = {k: v / max(n_last if k.endswith("_last") else n, 1) for k, v in sums.items()}
    num = sum(float(cw[s_].sum()) * out[g] for g, s_ in sl.items())
    out["weighted"] = num / max(float(cw.sum()), 1e-8)
    return out


def expand_state(old, new, c_old, c_new, T):
    """Map an 8-channel dynamics state dict onto a model with more latent channels.

    Every tensor whose shape matches is copied. The three tensors that touch the latent channels are copied
    on the old channels: enc0's first conv (inputs are T frames of [z | action 8 | noise 1]), lat (one such
    frame) and out (one row per channel). The new feature channels keep their fresh initialisation."""
    k = c_new - c_old
    fin_old, fin_new = c_old + 9, c_new + 9
    idx_old = torch.arange(fin_old)
    idx_new = torch.where(idx_old < c_old, idx_old, idx_old + k)
    loaded, skipped = [], []
    for name, v in old.items():
        if name not in new:
            skipped.append(name)
            continue
        tgt = new[name]
        if tgt.shape == v.shape:
            new[name] = v.clone()
        elif name == "enc0.0.weight":
            for t in range(T):
                tgt[:, t * fin_new + idx_new] = v[:, t * fin_old + idx_old]
        elif name == "lat.weight":
            tgt[:, idx_new] = v
        elif name in ("out.weight", "out.bias"):
            tgt[:c_old] = v
        else:
            skipped.append(name)
            continue
        loaded.append(name)
    return new, loaded, skipped


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--latent-dir", required=True)
    p.add_argument("--val-latent-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n-history", type=int, default=8)
    p.add_argument("--ar-schedule", type=int, nargs="+", default=list(range(1, 11)))
    p.add_argument("--ar-schedule-epochs", type=int, nargs="+", default=[50 * i for i in range(1, 11)])
    p.add_argument("--object-alpha", type=float, default=20.0)
    p.add_argument("--tactile-alpha", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=8e-5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--val-iters", type=int, default=40)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--save-interval", type=int, default=10)
    p.add_argument("--resume", default=None)
    p.add_argument("--init", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--group-weights",
        type=float,
        nargs="+",
        default=[1.0, 1.0, 1.0],
        help="loss weight of each latent group (geometry, colour, feature); all ones is the original loss",
    )
    p.add_argument(
        "--init-expand",
        default=None,
        help="start from a dynamics checkpoint trained on fewer latent channels (geometry + colour); "
        "its weights are copied onto those channels and the feature channels start fresh",
    )
    wandb_run.add_args(p)
    a = p.parse_args()
    if a.seed is not None:
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
    device = "cuda"
    out = Path(a.out_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    n_hist, seq_len = a.n_history, a.n_history + 1 + max(a.ar_schedule)
    norm = out / "action_norm_params.npz"
    if not norm.exists():
        mean, std = LatentSeqDataset(a.latent_dir, seq_len).compute_action_norm_params()
        np.savez(norm, action_mean=mean, action_std=std)
    d = np.load(norm)
    amean, astd = d["action_mean"], d["action_std"]
    train_ds = LatentSeqDataset(a.latent_dir, seq_len, action_mean=amean, action_std=astd)
    val_ds = LatentSeqDataset(a.val_latent_dir, seq_len, action_mean=amean, action_std=astd)
    train_loader = DataLoader(
        train_ds, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers, drop_last=True)
    C = train_ds[0]["z_seq"].shape[1]
    groups = train_ds.latent_groups
    if sum(groups) != C or val_ds.latent_groups != groups:
        raise ValueError(f"latent groups {groups} / {val_ds.latent_groups} do not match {C} channels")
    cw = channel_weights(groups, a.group_weights, device)
    print(f"latent groups (geo, col, feat) = {groups}; group weights {a.group_weights[:len(groups)]}", flush=True)
    raw = CoarseDynamics3D(
        latent_channels=C,
        action_dim=train_ds.action_dim,
        n_history=n_hist,
        n_future=1,
        width=56,
        action_emb_dim=128,
        n_levels=3,
        film=True,
    ).to(device)
    model = torch.compile(raw)
    opt = torch.optim.AdamW(raw.parameters(), lr=a.lr, weight_decay=0.0001)
    start, best = 0, float("inf")
    if a.resume:
        ck = torch.load(a.resume, map_location=device, weights_only=False)
        raw.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        start, best = ck["epoch"] + 1, ck["best_val"]
    elif a.init:
        raw.load_state_dict(torch.load(a.init, map_location=device, weights_only=False)["model_state_dict"])
    elif a.init_expand:
        old = torch.load(a.init_expand, map_location=device, weights_only=False)["model_state_dict"]
        c_old = int(old["out.weight"].shape[0])
        if c_old != groups[0] + groups[1]:
            raise ValueError(f"--init-expand has {c_old} channels, expected geometry + colour = {groups[0] + groups[1]}")
        state, loaded, skipped = expand_state(old, raw.state_dict(), c_old, C, raw.T)
        if skipped:
            raise ValueError(f"--init-expand: tensors not mapped: {skipped}")
        raw.load_state_dict(state)
        print(f"init-expand: {len(loaded)} tensors from {a.init_expand} ({c_old} -> {C} channels)", flush=True)
    run = wandb_run.Run(a, dict(vars(a), latent_groups=list(groups), latent_channels=C), out, "dynamics")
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
            if "tac_occ" in batch and a.tactile_alpha != 1.0:
                w = w * (1.0 + (a.tactile_alpha - 1.0) * batch["tac_occ"].to(device, non_blocking=True))
            opt.zero_grad()
            z_hist = z[:, :n_hist].clone()
            for ar in range(1 + max_ar):
                t = n_hist + ar
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = predict_train(model, z_hist, act[:, t - n_hist : t], act[:, t : t + 1])
                pred = pred.float()
                loss = DISCOUNT**ar * weighted_mse(pred[:, 0], z[:, t], w[:, t].unsqueeze(1), cw)
                loss.backward()
                total += loss.item()
                z_hist = torch.cat([z_hist, pred.detach()], 1)[:, -n_hist:]
            torch.nn.utils.clip_grad_norm_(raw.parameters(), 10.0)
            opt.step()
        train_s = time.time() - t0
        vs = validate(raw, val_loader, n_hist, max_ar, a.val_iters, device, groups, cw)
        val = vs["weighted"]
        parts = " ".join(f"{g} {vs[g]:.5f}" for g in GROUP_NAMES if g in vs)
        print(f"[ep {epoch}] ar {max_ar} train {total / a.iters:.5f} val {val:.5f} ({parts})", flush=True)
        rec = dict(epoch=epoch, max_ar=max_ar, train=total / a.iters, iters_per_s=a.iters / max(train_s, 1e-6))
        rec.update({f"val_{k}": v for k, v in vs.items()})
        if torch.cuda.is_available():
            rec["gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
        with open(out / "metrics.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        logd = {"train/loss": rec["train"], "train/max_ar": max_ar, "train/iters_per_s": rec["iters_per_s"]}
        logd.update({f"val/{k}": v for k, v in vs.items()})
        if "gpu_mem_gb" in rec:
            logd["sys/gpu_mem_gb"] = rec["gpu_mem_gb"]
        run.log(logd, step=epoch)
        ck = dict(
            model_state_dict=raw.state_dict(),
            optimizer_state_dict=opt.state_dict(),
            epoch=epoch,
            best_val=best,
            action_mean=amean,
            action_std=astd,
            args=dict(vars(a), latent_groups=list(groups)),
        )
        torch.save(ck, out / "checkpoints" / "latest.pth")
        if val < best:
            best = ck["best_val"] = val
            torch.save(ck, out / "checkpoints" / "best.pth")
        if (epoch + 1) % a.save_interval == 0:
            torch.save(ck, out / "checkpoints" / f"model_{epoch}.pth")
    run.summary(dict(best_val=best))
    run.finish()


if __name__ == "__main__":
    main()
