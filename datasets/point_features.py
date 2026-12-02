"""Per-latent-cell features from research-cvg/droid-cup-in-bowl-point-features.

That dataset holds, for every frame of every episode, its own point cloud (points/episode_NNN.h5: xyz in the same world
frame and box as the 3DWS data) and one feature vector per patch of a pretrained point network
(<model>/zoom_<z>/episode_NNN.h5: feat (K, D), patch_offset, point_patch). Every point carries the vector of its patch.

The per-cell feature of a frame is the mean over the feature dataset's points falling in a latent cell of their
unit-normalised feature vectors (points binned exactly as SpconvEncoder._bottleneck_feat_grid). It is computed on the fly
from the (cell, patch) pairs of the frame, so no second copy of the features is stored.

    pf = PointFeatures(root, "vino", 7, bounds_min, bounds_max, grid_xyz)
    cell_idx, cell_feat, count = pf.frame(episode_id, t)

Episodes are matched by their id (attribute ``episode``, 0..169) and, when the 3DWS file tells it, by the DROID episode
name (attribute ``droid_episode`` of the feature files).
"""
import os
from collections import OrderedDict
from pathlib import Path

import h5py
import numpy as np


def cell_index(xyz, bounds_min, bounds_max, grid_xyz):
    """Flat latent-cell index of each point: (iz * by + iy) * bx + ix, truncated and clamped as the encoder does.

    The arithmetic is float32, step for step as SpconvEncoder._bottleneck_feat_grid, so points on a cell boundary land
    in the same cell."""
    g = np.asarray(grid_xyz, np.int64)
    lo = np.asarray(bounds_min, np.float32)
    size = (np.asarray(bounds_max, np.float32) - lo) / g.astype(np.float32)
    ijk = ((np.asarray(xyz, np.float32) - lo) / size).astype(np.int64)  # truncation toward zero, as .long()
    ijk = np.clip(ijk, 0, g - 1)
    return (ijk[:, 2] * g[1] + ijk[:, 1]) * g[0] + ijk[:, 0]


def cell_means(flat, point_patch, patch_feat):
    """Mean of unit-normalised patch vectors over the points of each cell.

    flat (n,) cell of each point, point_patch (n,) patch of each point, patch_feat (K, D).
    -> cell_idx (M,) int64 sorted, cell_feat (M, D) float32, count (M,) int32 points per cell.
    """
    K = patch_feat.shape[0]
    u = patch_feat.astype(np.float32)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
    key, w = np.unique(flat.astype(np.int64) * K + point_patch.astype(np.int64), return_counts=True)  # sorted by cell
    pc, pp = key // K, key % K
    cell_idx, start = np.unique(pc, return_index=True)
    sums = np.add.reduceat(u[pp] * w[:, None].astype(np.float32), start, axis=0)
    count = np.add.reduceat(w, start).astype(np.int32)
    return cell_idx, (sums / count[:, None].astype(np.float32)).astype(np.float32), count


def cell_pairs(flat, point_patch, patch_feat):
    """The (cell, patch) pairs of a frame, for point-level scores.

    -> cell_idx (M,) sorted cells, pair_cell (Q,) position of each pair's cell in cell_idx, pair_vec (Q, D) float32 unit
    patch vector of each pair, pair_w (Q,) number of points of the pair."""
    K = patch_feat.shape[0]
    u = patch_feat.astype(np.float32)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
    key, w = np.unique(flat.astype(np.int64) * K + point_patch.astype(np.int64), return_counts=True)
    pc, pp = key // K, key % K
    cell_idx, pair_cell = np.unique(pc, return_inverse=True)
    return cell_idx, pair_cell, u[pp], w


def point_level_cos(cell_vecs, pair_cell, pair_vec, pair_w, offset=None):
    """Mean over points of cos(v_cell(p) - offset, u_p - offset): how well one vector per cell stands for its points.

    cell_vecs (M, D) one vector per cell (in cell_idx order of cell_pairs), offset (D,) or None (e.g. the dataset mean,
    for the centred score)."""
    v, u = cell_vecs[pair_cell].astype(np.float32), pair_vec
    if offset is not None:
        v, u = v - offset, u - offset
    c = (v * u).sum(1) / np.maximum(np.linalg.norm(v, axis=1) * np.linalg.norm(u, axis=1), 1e-8)
    return float((c * pair_w).sum() / pair_w.sum())


class PointFeatures:
    def __init__(self, root, model, zoom, bounds_min, bounds_max, grid_xyz, cache_frames=64):
        root = Path(root)
        self.points_dir, self.feat_dir = root / "points", root / model / f"zoom_{zoom}"
        if not self.feat_dir.is_dir():
            raise FileNotFoundError(f"no features under {self.feat_dir}")
        self.bounds_min, self.bounds_max, self.grid_xyz = bounds_min, bounds_max, tuple(int(v) for v in grid_xyz)
        self._h, self._cache, self.cache_frames = {}, OrderedDict(), cache_frames
        files = sorted(self.feat_dir.glob("episode_*.h5"))
        if not files:
            raise FileNotFoundError(f"no episode files under {self.feat_dir}")
        with h5py.File(files[0], "r") as f:
            self.dim = int(f.attrs["feat_dim"])
            self.meta = {k: (v.item() if hasattr(v, "item") else v) for k, v in f.attrs.items()}

    def _files(self, ep):
        if getattr(self, "_pid", None) != os.getpid():  # h5py handles must not cross a fork (DataLoader workers)
            self._pid, self._h, self._cache = os.getpid(), {}, OrderedDict()
        if ep not in self._h:
            name = f"episode_{int(ep):03d}.h5"
            self._h[ep] = (h5py.File(self.points_dir / name, "r"), h5py.File(self.feat_dir / name, "r"))
        return self._h[ep]

    def episode_info(self, ep):
        """(number of frames, DROID episode name) of an episode in the feature dataset."""
        P, F = self._files(ep)
        return int(F.attrs["num_frames"]), str(F.attrs.get("droid_episode", ""))

    def points(self, ep, t):
        """xyz (n, 3) float32 and rgb (n, 3) uint8 of the feature dataset's points of a frame."""
        P, _ = self._files(ep)
        a, b = P["frame_offset"][t], P["frame_offset"][t + 1]
        return P["xyz"][a:b], P["rgb"][a:b]

    def point_features(self, ep, t):
        """xyz (n, 3) and the per-point feature (n, D) float16 of a frame (each point carries its patch's vector)."""
        P, F = self._files(ep)
        a, b = P["frame_offset"][t], P["frame_offset"][t + 1]
        pa, pb = F["patch_offset"][t], F["patch_offset"][t + 1]
        return P["xyz"][a:b], F["feat"][pa:pb][F["point_patch"][a:b]]

    def frame_pairs(self, ep, t):
        """cell_pairs of frame t of episode ep (not cached)."""
        P, F = self._files(ep)
        a, b = P["frame_offset"][t], P["frame_offset"][t + 1]
        pa, pb = F["patch_offset"][t], F["patch_offset"][t + 1]
        flat = cell_index(P["xyz"][a:b], self.bounds_min, self.bounds_max, self.grid_xyz)
        return cell_pairs(flat, F["point_patch"][a:b], F["feat"][pa:pb])

    def frame(self, ep, t):
        """cell_idx (M,) int64, cell_feat (M, D) float16, count (M,) int32 for frame t of episode ep."""
        key = (int(ep), int(t))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        P, F = self._files(ep)
        T = int(F.attrs["num_frames"])
        if not 0 <= t < T:
            raise IndexError(f"frame {t} out of range for feature episode {ep} ({T} frames)")
        a, b = P["frame_offset"][t], P["frame_offset"][t + 1]
        pa, pb = F["patch_offset"][t], F["patch_offset"][t + 1]
        flat = cell_index(P["xyz"][a:b], self.bounds_min, self.bounds_max, self.grid_xyz)
        cell_idx, feat, count = cell_means(flat, F["point_patch"][a:b], F["feat"][pa:pb])
        out = (cell_idx, feat.astype(np.float16), count)
        self._cache[key] = out
        if len(self._cache) > self.cache_frames:
            self._cache.popitem(last=False)
        return out


class WithFeatureCells:
    """Wraps an AlohaPackedPCDataset: each sample also carries the per-cell features of its frame.

    Adds ``feat_cell_idx`` (M,) int64 and ``feat_cell`` (M, D) float16. With batch size 1 the default collate gives them a
    leading batch dimension of 1.
    """

    def __init__(self, ds, features):
        self.ds, self.features = ds, features
        self.files = ds.files

    def __len__(self):
        return len(self.ds)

    def __getattr__(self, name):  # pos_mean, compute_norm_params, world_bounds, ... of the wrapped dataset
        if name in ("ds", "features", "files"):
            raise AttributeError(name)
        return getattr(self.ds, name)

    def __setattr__(self, name, value):
        if name in ("ds", "features", "files"):
            object.__setattr__(self, name, value)
        else:
            setattr(self.ds, name, value)

    def __getitem__(self, i):
        out = self.ds[i]
        idx, feat, _ = self.features.frame(int(out["ep_idx"]), int(out["frame_idx"]))
        import torch

        out["feat_cell_idx"] = torch.from_numpy(idx)
        out["feat_cell"] = torch.from_numpy(feat)
        return out
