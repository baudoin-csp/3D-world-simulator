"""Invariants of the feature branch (docs/feature_fusion/AGENT_INSTRUCTIONS.md, "What must stay true"). CPU, no data needed.

    pytest -q tests/test_feature_branch.py

The upstream comparison builds the model from upstream's own files, taken from the git commit that imported e17a08a
(found by its message, or set UPSTREAM_REF); it is skipped when git or that commit is not available.
"""
import importlib
import os
import subprocess
import sys
import tarfile
import io
from pathlib import Path

import numpy as np
import pytest
import spconv.pytorch.conv as spconv_conv
import torch

# spconv's CUDA build picks an algorithm that only runs on the GPU; these tests run on the CPU, so use the native one
spconv_conv.CPU_ONLY_BUILD = True

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.point_features import cell_index, cell_means, cell_pairs, point_level_cos  # noqa: E402
from models.build import load_vae, make_vae, normalize_latent  # noqa: E402
from models.feature_branch import centred_target, feature_loss  # noqa: E402
from tasks import TASKS  # noqa: E402

# spconv's multi-threaded CPU convolution is not deterministic (runs differ by up to ~1 on the same input); one thread is
torch.set_num_threads(1)

T = TASKS["droid_cup_bowl"]
LO = np.array([T["x_range"][0], T["y_range"][0], T["z_range"][0]], np.float32)
HI = np.array([T["x_range"][1], T["y_range"][1], T["z_range"][1]], np.float32)
D, K = 96, 8  # a small feature size keeps the tests fast; nothing depends on D


def cloud(n=6000, seed=0, outside=0.02):
    """Points in the workspace box, a few just outside, and some exactly on cell boundaries."""
    g = torch.Generator().manual_seed(seed)
    lo, hi = torch.from_numpy(LO), torch.from_numpy(HI)
    xyz = lo + (hi - lo) * torch.rand(n, 3, generator=g)
    m = int(n * outside)
    xyz[:m] = lo - 0.01 + (hi - lo + 0.02) * torch.rand(m, 3, generator=g)
    size = (hi - lo) / torch.tensor(T["grid"], dtype=torch.float32)
    xyz[m : 2 * m, 0] = lo[0] + size[0] * torch.randint(0, T["grid"][0], (m,), generator=g).float()
    rgb = torch.rand(n, 3, generator=g) * 2 - 1
    return xyz, rgb


def norm(xyz):
    pm, ps = xyz.mean(0).numpy(), xyz.std(0).numpy()
    return ((xyz - torch.from_numpy(pm)) / torch.from_numpy(ps))[None], pm, ps


def feat_cells(xyz, seed=0, n_patch=200):
    rng = np.random.default_rng(seed)
    flat = cell_index(xyz.numpy(), LO, HI, T["grid"])
    pp = rng.integers(0, n_patch, len(flat))
    pfeat = rng.standard_normal((n_patch, D)).astype(np.float16)
    ci, cf, cnt = cell_means(flat, pp, pfeat)
    return (torch.zeros(len(ci), dtype=torch.long), torch.from_numpy(ci), torch.from_numpy(cf).float()), (flat, pp, pfeat)


def build(feat=None, seed=0):
    torch.manual_seed(seed)
    return make_vae(T["grid"], T["x_range"], T["y_range"], T["z_range"], feat=feat).eval()


@pytest.fixture(scope="module")
def models():
    base = build()
    fm = build(dict(dim=D, k=K))
    missing, unexpected = fm.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected
    assert all(k.startswith(("feature_branch.", "feature_decoder.", "feat_mu")) for k in missing)
    fm.feat_mu.copy_(torch.nn.functional.normalize(torch.randn(D), dim=0) * 0.5)
    return base, fm


@pytest.fixture(scope="module")
def frame():
    xyz, rgb = cloud()
    xyzn, pm, ps = norm(xyz)
    fc, raw = feat_cells(xyz)
    return xyz, xyzn, rgb[None], pm, ps, fc, raw


def encode(model, frame, fc=None):
    xyz, xyzn, rgb, pm, ps, _, _ = frame
    mean = model.encode(xyzn, rgb, pos_mean=pm, pos_std=ps, feat_cells=fc)[0]
    return normalize_latent(mean, model.latent_split, feat=getattr(model, "latent_feat", 0))


# ------------------------------------------------------------------------------------------------------ binning, cache
def test_cell_index_matches_encoder(models, frame):
    base, _ = models
    xyz = frame[0]
    ours = cell_index(xyz.numpy(), LO, HI, T["grid"])
    enc = base.encoder
    bx, by, bz = enc.bottleneck_shape_xyz
    feats = torch.arange(len(xyz), dtype=torch.float32)[:, None]
    grid = enc._bottleneck_feat_grid(xyz, torch.ones_like(feats), 1)[0, 0].reshape(-1)  # 1 where a point landed
    assert set(np.unique(ours).tolist()) == set(torch.nonzero(grid > 0)[:, 0].tolist())
    # point by point: a one-hot feature per point lands in the cell cell_index names
    sel = torch.randperm(len(xyz))[:64]
    onehot = torch.eye(len(sel))
    g = enc._bottleneck_feat_grid(xyz[sel], onehot, 1)[0].reshape(len(sel), -1)
    assert torch.equal(g.argmax(1), torch.from_numpy(ours[sel.numpy()]))


def test_cell_means_equal_encoder_averaging(models, frame):
    """The cached cell means equal the encoder's own per-cell averaging of the unit-normalised point features."""
    base, _ = models
    xyz = frame[0]
    flat, pp, pfeat = frame[6]
    u = torch.nn.functional.normalize(torch.from_numpy(pfeat).float(), dim=1)[torch.from_numpy(pp)]
    grid = base.encoder._bottleneck_feat_grid(xyz, u, 1)[0].reshape(D, -1).T
    ci, cf, cnt = cell_means(flat, pp, pfeat)
    assert torch.allclose(grid[torch.from_numpy(ci)], torch.from_numpy(cf), atol=1e-5)
    assert cnt.sum() == len(flat)


def test_point_level_ceiling():
    flat, pp = np.array([0, 0, 1, 1, 1]), np.array([0, 1, 2, 2, 3])
    pfeat = np.eye(4, 5, dtype=np.float32)
    cells, pair_cell, pair_vec, pair_w = cell_pairs(flat, pp, pfeat)
    _, cf, _ = cell_means(flat, pp, pfeat)
    c = point_level_cos(cf, pair_cell, pair_vec, pair_w)
    # cell 0: two orthogonal points, mean at 45 deg -> cos 0.707 each; cell 1: (2 x e2 + e3)/3 -> cos 2/sqrt5 and 1/sqrt5
    expect = (2 * 2**-0.5 + 2 * 2 / 5**0.5 + 1 / 5**0.5) / 5
    assert abs(c - expect) < 1e-6
    # e0 for both cells: only the single point carrying e0 scores 1, out of 5 points
    assert abs(point_level_cos(np.eye(2, 5, dtype=np.float32)[[0, 0]], pair_cell, pair_vec, pair_w) - 1 / 5) < 1e-6


# ------------------------------------------------------------------------------------------------- branch off = upstream
def upstream_ref():
    ref = os.environ.get("UPSTREAM_REF")
    try:
        if not ref:
            ref = subprocess.check_output(["git", "-C", str(ROOT), "log", "--format=%H", "-1", "--grep=e17a08a"], text=True).strip()
        if not ref:
            return None
        data = subprocess.check_output(["git", "-C", str(ROOT), "archive", ref, "models", "tasks.py"])
        return ref, data
    except Exception:
        return None


@pytest.mark.skipif(upstream_ref() is None, reason="upstream import commit not available")
def test_branch_off_is_upstream(tmp_path, models, frame):
    """Built from upstream's own files, the upstream model has the same state dict as ours with the branch off, loads it
    strictly and gives identical latents and decoder outputs."""
    base, _ = models
    _, data = upstream_ref()
    tarfile.open(fileobj=io.BytesIO(data)).extractall(tmp_path / "up", filter="data")
    saved = {k: v for k, v in sys.modules.items() if k == "models" or k.startswith("models.") or k == "tasks"}
    for k in saved:
        del sys.modules[k]
    sys.path.insert(0, str(tmp_path / "up"))
    try:
        up_build = importlib.import_module("models.build")
        up = up_build.make_vae(T["grid"], T["x_range"], T["y_range"], T["z_range"]).eval()
        assert set(up.state_dict()) == set(base.state_dict())
        up.load_state_dict(base.state_dict(), strict=True)
        xyz, xyzn, rgb, pm, ps, _, _ = frame
        with torch.no_grad():
            z_up = up_build.normalize_latent(up.encode(xyzn, rgb, pos_mean=pm, pos_std=ps)[0], up.latent_split)
            z = encode(base, frame)
            assert torch.equal(z_up, z)
            o_up, o = up.decode(z_up, use_gt_mask=False), base.decode(z, use_gt_mask=False)
        assert set(o_up) == set(o)
        for k in o:
            if torch.is_tensor(o[k]):
                assert torch.equal(o_up[k], o[k]), k
    finally:
        sys.path.remove(str(tmp_path / "up"))
        for k in [k for k in sys.modules if k == "models" or k.startswith("models.") or k == "tasks"]:
            del sys.modules[k]
        sys.modules.update(saved)


def test_branch_off_round_trip(models, frame, tmp_path):
    base, _ = models
    ck = dict(model_state_dict=base.state_dict(), args=dict(grid=T["grid"], x_range=T["x_range"], y_range=T["y_range"], z_range=T["z_range"]))
    torch.save(ck, tmp_path / "ck.pth")
    loaded = load_vae(torch.load(tmp_path / "ck.pth", weights_only=False), "cpu")
    assert not hasattr(loaded, "feature_branch") and loaded.latent_channels == 8
    with torch.no_grad():
        assert torch.equal(encode(loaded, frame), encode(base, frame))


# ------------------------------------------------------------------------------------------------------- warm start
def test_warm_start_keeps_geometry_and_colour(models, frame):
    """Right after the warm start, the geometry and colour channels and every decoder output equal the step-1 model's."""
    base, fm = models
    fc = frame[5]
    with torch.no_grad():
        z0 = encode(base, frame)
        z1 = encode(fm, frame, fc)
        assert z1.shape[1] == 8 + K
        assert torch.equal(z1[:, :8], z0)
        o0, o1 = base.decode(z0, use_gt_mask=False), fm.decode(z1, use_gt_mask=False)
    for k in o0:
        if torch.is_tensor(o0[k]):
            assert torch.equal(o0[k], o1[k]), k


def test_feature_channels_do_not_reach_decoder(models, frame):
    _, fm = models
    with torch.no_grad():
        z = encode(fm, frame, frame[5])
        z2 = z.clone()
        z2[:, 8:] = torch.randn_like(z2[:, 8:])
        a, b = fm.decode(z, use_gt_mask=False), fm.decode(z2, use_gt_mask=False)
    for k in a:
        if torch.is_tensor(a[k]):
            assert torch.equal(a[k], b[k]), k


def test_encode_needs_feature_cells(models, frame):
    _, fm = models
    with pytest.raises(Exception):
        encode(fm, frame, None)


# ------------------------------------------------------------------------------------------------------- latent groups
def test_every_group_has_unit_length(models, frame):
    """At occupied cells every group has unit length. (At empty cells upstream's colour group is zero.)"""
    _, fm = models
    with torch.no_grad():
        z = encode(fm, frame, frame[5])
    occ = torch.from_numpy(np.unique(cell_index(frame[0].numpy(), LO, HI, T["grid"])))
    for a, b in ((0, 4), (4, 8), (8, 8 + K)):
        n = z[0, a:b].flatten(1)[:, occ].norm(dim=0)
        assert torch.allclose(n, torch.ones_like(n), atol=1e-4), (a, b)


def test_normalize_latent_upstream_call():
    x = torch.randn(2, 8, 3, 4, 5)
    a = normalize_latent(x, 4)
    b = normalize_latent(x, 4, feat=0)
    assert torch.equal(a, b)
    assert torch.allclose(a[:, :4].norm(dim=1), torch.ones(2, 3, 4, 5), atol=1e-5)


# ----------------------------------------------------------------------------------------------------------- gradients
def test_feature_loss_gradient_is_zero_on_geometry_and_colour_channels(models, frame):
    """The gradient of the feature loss with respect to the geometry and colour latent channels is exactly zero, and the
    existing decoder is not on its path. (CPU: spconv has no CPU backward, so the encoder towers are held fixed here;
    the GPU test below runs the full backward.)"""
    _, fm = models
    xyz, xyzn, rgb, pm, ps, fc, _ = frame
    cb, ci, cf = fc
    with torch.no_grad():
        gc = fm.encode(xyzn, rgb, pos_mean=pm, pos_std=ps, feat_cells=fc)[0][:, :8]
    gc = gc.clone().requires_grad_(True)
    fz = fm.encode_features(fc, 1)
    z = normalize_latent(torch.cat([gc, fz], 1), fm.latent_split, feat=K)
    with torch.no_grad():
        assert torch.equal(z, encode(fm, frame, fc))  # the same composition as encode()
    loss = feature_loss(fm.decode_features(z, cb, ci), centred_target(cf, fm.feat_mu))[0]
    new = [p for n, p in fm.named_parameters() if n.startswith(("feature_branch.", "feature_decoder."))]
    dec = [p for n, p in fm.named_parameters() if n.startswith(("conv_decoder.", "decoder."))]
    grads = torch.autograd.grad(loss, [gc] + new + dec, allow_unused=True)
    assert grads[0] is None or float(grads[0].abs().max()) == 0.0
    assert all(g_ is not None for g_ in grads[1 : 1 + len(new)]) and sum(float(g_.abs().sum()) for g_ in grads[1 : 1 + len(new)]) > 0
    assert all(g_ is None for g_ in grads[1 + len(new) :])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="spconv backward needs CUDA")
def test_feature_loss_sends_no_gradient_into_geometry_and_colour(models, frame):
    _, fm = models
    fm = fm.cuda().train()
    frame = tuple(x.cuda() if torch.is_tensor(x) else x for x in frame[:5]) + (tuple(x.cuda() for x in frame[5]), frame[6])
    try:
        fm.zero_grad(set_to_none=True)
        fc = frame[5]
        z = encode(fm, frame, fc)
        cb, ci, cf = fc
        g = centred_target(cf, fm.feat_mu)
        loss, cos, sq = feature_loss(fm.decode_features(z, cb, ci), g)
        loss.backward()
        new = ("feature_branch.", "feature_decoder.")
        for n, p in fm.named_parameters():
            if n.startswith(new):
                continue
            assert p.grad is None or float(p.grad.abs().max()) == 0.0, n
        grads = [p.grad for n, p in fm.named_parameters() if n.startswith(new)]
        assert all(g_ is not None for g_ in grads) and sum(float(g_.abs().sum()) for g_ in grads) > 0
    finally:
        fm.cpu().eval()
        fm.zero_grad(set_to_none=True)


def test_feature_loss_values():
    g = torch.randn(50, D)
    loss, cos, sq = feature_loss(g.clone(), g)
    assert abs(float(loss)) < 1e-5 and abs(float(cos) - 1) < 1e-5 and float(sq) < 1e-10
    loss, cos, _ = feature_loss(-g, g, beta=0.0)
    assert abs(float(loss) - 2.0) < 1e-5


def test_feature_round_trip(models, frame, tmp_path):
    _, fm = models
    ck = dict(model_state_dict=fm.state_dict(),
              args=dict(grid=T["grid"], x_range=T["x_range"], y_range=T["y_range"], z_range=T["z_range"], feat=dict(dim=D, k=K, proj=64)))
    torch.save(ck, tmp_path / "ck.pth")
    loaded = load_vae(torch.load(tmp_path / "ck.pth", weights_only=False), "cpu")
    with torch.no_grad():
        z0, z1 = encode(fm, frame, frame[5]), encode(loaded, frame, frame[5])
        assert torch.equal(z0, z1)
        cb, ci, _ = frame[5]
        assert torch.equal(fm.decode_features(z0, cb, ci), loaded.decode_features(z1, cb, ci))
    assert torch.equal(loaded.feat_mu, fm.feat_mu)


def test_fixed_empty_code(models, frame):
    """With fixed_empty, empty cells hold the same constant unit vector whatever the frame, in every item of a batch, and
    occupied cells are those of the same weights without the option. Without the key, the old behaviour is kept."""
    _, old = models
    new = build(dict(dim=D, k=K, fixed_empty=True))
    new.load_state_dict(old.state_dict(), strict=True)  # the option adds no weights
    assert new.feature_branch.fixed_empty and not old.feature_branch.fixed_empty
    _, ci, cf = frame[5]
    n = len(ci) // 3
    cells = (torch.cat([torch.zeros(len(ci)), torch.ones(n)]).long(), torch.cat([ci, ci[:n]]), torch.cat([cf, -cf[:n]]))
    with torch.no_grad():
        z_new, z_old = (normalize_latent(torch.cat([torch.ones(2, 8, *m.encode_features(cells, 2).shape[2:]),
                                                    m.encode_features(cells, 2)], 1), 4, feat=K)[:, 8:].flatten(2) for m in (new, old))
    for b, idx in enumerate((ci, ci[:n])):
        empty = torch.ones(z_new.shape[2], dtype=torch.bool)
        empty[idx] = False
        assert empty.any()
        assert torch.allclose(z_new[b][:, empty], torch.tensor(K**-0.5), atol=1e-6)
        assert torch.equal(z_new[b][:, idx], z_old[b][:, idx])
    assert torch.allclose(z_new.norm(dim=1), torch.ones(2, z_new.shape[2]), atol=1e-5)


# ------------------------------------------------------------------------------------------------------------- dynamics
def test_dynamics_expand_keeps_old_channels():
    """A dynamics model widened with --init-expand predicts the old channels exactly as before when the new input
    channels are zero."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from models.dynamics_coarse3d import CoarseDynamics3D
    from train_dynamics import expand_state

    kw = dict(action_dim=14, n_history=2, n_future=1, width=16, action_emb_dim=16, n_levels=2, film=True)
    torch.manual_seed(0)
    d8 = CoarseDynamics3D(latent_channels=8, **kw).eval()
    for p_ in d8.parameters():  # FiLM output layers start at zero: give them values so the test covers them
        p_.data.add_(0.01 * torch.randn_like(p_))
    d16 = CoarseDynamics3D(latent_channels=8 + K, **kw).eval()
    state, loaded, skipped = expand_state(d8.state_dict(), d16.state_dict(), 8, 8 + K, d16.T)
    assert not skipped
    d16.load_state_dict(state)
    z8 = torch.randn(1, 3, 8, 8, 8, 8)
    z16 = torch.cat([z8, torch.zeros(1, 3, K, 8, 8, 8)], 2)
    act = torch.randn(3, 1, 14)
    noise = torch.tensor([[0.1, 0.1, 1.0]])
    with torch.no_grad():
        a = d8(z8, act, noise_std=noise, future_only=True)
        b = d16(z16, act, noise_std=noise, future_only=True)
    assert torch.allclose(a, b[:, :, :8], atol=1e-5)


def test_weighted_mse_all_ones_is_upstream():
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_dynamics import channel_weights, weighted_mse

    pred, gt = torch.randn(2, 16, 4, 4, 4), torch.randn(2, 16, 4, 4, 4)
    w = 1 + torch.rand(2, 1, 4, 4, 4)
    sq = (pred - gt) ** 2
    upstream = (sq * w).sum() / w.expand_as(sq).sum()
    cw = channel_weights((4, 4, 8), (1, 1, 1), "cpu")
    assert torch.allclose(weighted_mse(pred, gt, w, cw), upstream)
    cw = channel_weights((4, 4, 8), (1, 1, 0), "cpu")
    assert torch.allclose(weighted_mse(pred, gt, w, cw), weighted_mse(pred[:, :8], gt[:, :8], w))
