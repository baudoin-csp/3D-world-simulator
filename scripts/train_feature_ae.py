"""Train the feature branch alone, on top of a trained, frozen autoencoder.

Only the feature encoder branch and the feature decoder are trained. Everything else (the geometry and colour towers
and heads, the decoder, the Gaussian head, the background) is loaded from --init-from and never changes, so the
geometry and colour channels of the latent, and every output of the existing decoder, stay exactly those of the
starting model.

The branch reads only the per-cell features and the feature decoder reads only the k feature channels, so a step needs
no point cloud, no sparse convolution and no rendering: cell features -> branch -> unit length (+ the training noise of
train_vae.py) -> feature decoder -> (1 - cos) + beta * squared error on the centred target.

The checkpoint is a full autoencoder checkpoint (the starting model's weights, head and background, plus the branch),
which export_latents.py, eval_feature_ae.py and load_vae read like any other.

    python scripts/train_feature_ae.py --init-from $CK/ae_run_a/run/checkpoints/latest.pth --split-root $SRC_DATA \\
        --features-root $FEAT --feature-model vino --feature-zoom 7 --feature-stats $STATS/vino7.npz --feat-k 8 \\
        --out-dir $RUNS/vino7_k8
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets.point_features import PointFeatures  # noqa: E402
from models.build import make_vae  # noqa: E402
from models.feature_branch import centred_target, feature_loss  # noqa: E402
from tasks import TASKS  # noqa: E402
from feature_stats import split_episodes  # noqa: E402
import wandb_run  # noqa: E402

NEW = ("feature_branch.", "feature_decoder.")


class FeatureFrames(Dataset):
    """Every frame (or every `stride`-th) of the given episodes: (cell_idx, cell_feat) from PointFeatures."""

    def __init__(self, pf, episodes, stride=1):
        self.pf = pf
        self.items = []
        for ep in episodes:
            T, _ = pf.episode_info(ep)
            self.items += [(ep, t) for t in range(0, T, stride)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ep, t = self.items[i]
        idx, feat, _ = self.pf.frame(ep, t)
        return torch.from_numpy(idx.astype(np.int64)), torch.from_numpy(feat)


def collate(batch):
    b = torch.cat([torch.full((len(i),), j, dtype=torch.long) for j, (i, _) in enumerate(batch)])
    return b, torch.cat([i for i, _ in batch]), torch.cat([f for _, f in batch]), len(batch)


def unit_group(x):
    """normalize_latent's scaling of one group to unit length per cell."""
    return x / (torch.norm(x, dim=1, keepdim=True) + 1e-8)


def forward(model, cb, ci, cf, B, noise):
    fz = unit_group(model.encode_features((cb, ci, cf), B))
    if noise > 0:
        fz = fz + torch.randn_like(fz) * (torch.rand(1).item() * noise)
    g_hat = model.feature_decoder(fz, cb, ci)
    return g_hat, centred_target(cf, model.feat_mu)


@torch.no_grad()
def validate(model, loader, beta, device, max_batches):
    model.eval()
    s = dict(loss=0.0, cos_centred=0.0, cos=0.0, mean_baseline_cos=0.0, sq=0.0)
    n = nb = 0
    mu = model.feat_mu.float()
    for bi, (cb, ci, cf, B) in enumerate(loader):
        if bi >= max_batches:
            break
        cb, ci, cf = cb.to(device), ci.to(device), cf.to(device).float()
        g_hat, g = forward(model, cb, ci, cf, B, 0.0)
        loss, cosc, sq = feature_loss(g_hat, g, beta)
        t = F.normalize(cf, dim=-1, eps=1e-6)
        m = len(g)
        s["loss"] += float(loss) * m
        s["cos_centred"] += float(cosc) * m
        s["sq"] += float(sq) * m
        s["cos"] += float((F.normalize(g_hat.float() + mu, dim=-1) * t).sum())
        s["mean_baseline_cos"] += float((F.normalize(mu, dim=0)[None] * t).sum())
        n += m
        nb += 1
    model.train()
    return {k: v / max(n, 1) for k, v in s.items()} | {"cells": n, "batches": nb}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init-from", required=True, help="trained autoencoder checkpoint (kept frozen)")
    p.add_argument("--task", default="droid_cup_bowl", choices=sorted(TASKS))
    p.add_argument("--split-root", required=True, help="dataset folder with splits.json or train/ and val/ episode files")
    p.add_argument("--features-root", required=True)
    p.add_argument("--feature-model", default="vino", choices=("vino", "utonia"))
    p.add_argument("--feature-zoom", type=int, default=7)
    p.add_argument("--feature-stats", required=True, help="npz from feature_stats.py with the training mean mu")
    p.add_argument("--feat-k", type=int, default=8)
    p.add_argument("--feat-proj", type=int, default=64)
    p.add_argument("--beta-feat", type=float, default=1.0)
    p.add_argument("--noise", type=float, default=0.03, help="max std of the latent noise, as train_vae.py")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n-epochs", type=int, default=40)
    p.add_argument("--iters", type=int, default=1000, help="steps per epoch")
    p.add_argument("--batch-size", type=int, default=8, help="frames per step")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=1, help="epochs")
    p.add_argument("--val-stride", type=int, default=5, help="every n-th frame of the validation episodes")
    p.add_argument("--val-batches", type=int, default=10**9)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--save-interval", type=int, default=10)
    p.add_argument("--resume", default=None)
    p.add_argument("--seed", type=int, default=0)
    wandb_run.add_args(p)
    a = p.parse_args()
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    T_ = TASKS[a.task]
    lo = [T_["x_range"][0], T_["y_range"][0], T_["z_range"][0]]
    hi = [T_["x_range"][1], T_["y_range"][1], T_["z_range"][1]]
    out = Path(a.out_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)

    pf = PointFeatures(a.features_root, a.feature_model, a.feature_zoom, lo, hi, T_["grid"])
    splits = split_episodes(a.split_root)
    feat_cfg = dict(dim=pf.dim, k=a.feat_k, proj=a.feat_proj, model=a.feature_model, zoom=a.feature_zoom,
                    fixed_empty=True)

    init_ck = torch.load(a.init_from, map_location="cpu", weights_only=False)
    model = make_vae(T_["grid"], T_["x_range"], T_["y_range"], T_["z_range"], feat=feat_cfg).to(device)
    missing, unexpected = model.load_state_dict(init_ck["model_state_dict"], strict=False)
    bad = [k for k in missing if not k.startswith(NEW + ("feat_mu",))]
    if bad or unexpected:
        raise SystemExit(f"--init-from does not match the model: missing {bad[:5]}, unexpected {unexpected[:5]}")
    stats = np.load(a.feature_stats)
    if str(stats["feature_model"]) != a.feature_model or int(stats["feature_zoom"]) != a.feature_zoom:
        raise SystemExit(f"{a.feature_stats} is for {stats['feature_model']} zoom {stats['feature_zoom']}")
    if sorted(stats["train_episodes"].tolist()) != sorted(splits["train"]):
        raise SystemExit("--feature-stats was computed on other training episodes than --split-root's")
    model.feat_mu.copy_(torch.from_numpy(stats["mu"]).to(device))
    for n_, p_ in model.named_parameters():
        p_.requires_grad_(n_.startswith(NEW))
    params = [p_ for n_, p_ in model.named_parameters() if n_.startswith(NEW)]
    frozen = {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith(NEW) and k != "feat_mu"}
    print(f"training {sum(p_.numel() for p_ in params):,} parameters; {len(frozen)} tensors frozen; D = {pf.dim}, k = {a.feat_k}", flush=True)

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    total = a.n_epochs * a.iters

    def lr_at(step):
        if step < a.warmup * a.iters:
            return (step + 1) / (a.warmup * a.iters)
        q = (step - a.warmup * a.iters) / max(total - a.warmup * a.iters, 1)
        return (a.min_lr + (a.lr - a.min_lr) * 0.5 * (1 + math.cos(math.pi * q))) / a.lr

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    start, best = 0, float("inf")
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        if bool(ck["args"]["feat"].get("fixed_empty", False)) != feat_cfg["fixed_empty"]:
            raise SystemExit("--resume: this run was trained without the fixed empty-cell code; start a new run")
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        sched.load_state_dict(ck["scheduler_state_dict"])
        start, best = ck["epoch"] + 1, ck.get("best_val_loss", best)

    train_ds = FeatureFrames(pf, splits["train"])
    val_ds = FeatureFrames(pf, splits["val"], stride=a.val_stride)
    print(f"train {len(train_ds)} frames ({len(splits['train'])} episodes), val {len(val_ds)} frames ({len(splits['val'])} episodes)", flush=True)
    sampler = torch.utils.data.RandomSampler(train_ds, replacement=True, num_samples=a.iters * a.batch_size)
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, sampler=sampler, num_workers=a.num_workers,
                              collate_fn=collate, pin_memory=True, persistent_workers=a.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers, collate_fn=collate)
    run = wandb_run.Run(a, dict(vars(a), feat=feat_cfg, train_frames=len(train_ds), val_frames=len(val_ds)), out, "feature_ae")
    model.train()
    for epoch in range(start, a.n_epochs):
        t0, sums, n, nb = time.time(), dict(loss=0.0, cos_centred=0.0, sq=0.0), 0, 0
        for cb, ci, cf, B in train_loader:
            cb, ci, cf = cb.to(device, non_blocking=True), ci.to(device, non_blocking=True), cf.to(device, non_blocking=True).float()
            g_hat, g = forward(model, cb, ci, cf, B, a.noise)
            loss, cosc, sq = feature_loss(g_hat, g, a.beta_feat)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            m = len(g)
            sums["loss"] += float(loss) * m
            sums["cos_centred"] += float(cosc) * m
            sums["sq"] += float(sq) * m
            n += m
            nb += 1
        dt = time.time() - t0
        vs = validate(model, val_loader, a.beta_feat, device, a.val_batches)
        rec = dict(epoch=epoch, lr=sched.get_last_lr()[0], iters_per_s=nb / max(dt, 1e-6),
                   **{f"train_{k}": v / max(n, 1) for k, v in sums.items()}, **{f"val_{k}": v for k, v in vs.items()})
        if torch.cuda.is_available():
            rec["gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
        print(f"[ep {epoch}] train {rec['train_loss']:.4f} (cos_c {rec['train_cos_centred']:.3f}) val {vs['loss']:.4f} "
              f"(cos_c {vs['cos_centred']:.3f}, cos {vs['cos']:.3f}, mean baseline {vs['mean_baseline_cos']:.3f}) "
              f"{rec['iters_per_s']:.1f} it/s", flush=True)
        with open(out / "metrics.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        run.log({("train/" + k[6:]) if k.startswith("train_") else ("val/" + k[4:]) if k.startswith("val_") else f"sys/{k}": v
                 for k, v in rec.items() if k != "epoch"}, step=epoch)
        for k, v in model.state_dict().items():  # the starting model must not have moved
            if k in frozen and not torch.equal(v, frozen[k]):
                raise RuntimeError(f"frozen tensor {k} changed")
        is_best = vs["loss"] < best
        if is_best:
            best = vs["loss"]
        ck = dict(
            model_state_dict=model.state_dict(),
            seed_head_state_dict=init_ck["seed_head_state_dict"],
            new_head=init_ck.get("new_head"),
            bg_bank_state_dict=init_ck["bg_bank_state_dict"],
            optimizer_state_dict=opt.state_dict(),
            scheduler_state_dict=sched.state_dict(),
            epoch=epoch,
            best_val_loss=best,
            pos_mean=init_ck["pos_mean"],
            pos_std=init_ck["pos_std"],
            args=dict(init_ck["args"], grid=T_["grid"], x_range=T_["x_range"], y_range=T_["y_range"], z_range=T_["z_range"],
                      feat=feat_cfg, init_from=str(a.init_from), beta_feat=a.beta_feat, frozen_base=True,
                      feature_stats=str(a.feature_stats)),
        )
        torch.save(ck, out / "checkpoints" / "latest.pth")
        if is_best:
            torch.save(ck, out / "checkpoints" / "best.pth")
        if (epoch + 1) % a.save_interval == 0:
            torch.save(ck, out / "checkpoints" / f"model_{epoch}.pth")
    run.summary(dict(best_val_loss=best))
    run.finish()


if __name__ == "__main__":
    main()
