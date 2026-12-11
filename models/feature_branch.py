"""Feature branch (no-fusion baseline): per-cell features of a pretrained point network (VINO or Utonia, dimension D)
encoded into k extra latent channels and decoded back to a D-dimensional vector per latent cell.

The branch shares only the latent grid with the geometry and colour paths: it reads no geometry or colour features, and
its decoder reads only the k feature channels. See docs/feature_fusion/DESIGN.md.

Cells are given as three tensors of equal length M:
    cell_b    (M,) long   batch index
    cell_idx  (M,) long   flat index into the latent grid, (iz * by + iy) * bx + ix, as SpconvEncoder._bottleneck_feat_grid
    cell_feat (M, D)      input feature of the cell (see `centred_target`)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def centred_target(cell_feat, mu):
    """Unit-normalise each cell's mean feature, then subtract the dataset mean ``mu`` (D,): g = normalise(f) - mu."""
    return F.normalize(cell_feat.float(), dim=-1, eps=1e-6) - mu


def scatter_cells(values, cell_b, cell_idx, B, grid_zyx):
    """(M, C) values at the given cells -> dense (B, C, bz, by, bx), zero elsewhere."""
    bz, by, bx = grid_zyx
    dense = values.new_zeros(B, values.shape[1], bz * by * bx)
    dense[cell_b, :, cell_idx] = values
    return dense.view(B, values.shape[1], bz, by, bx)


def gather_cells(dense, cell_b, cell_idx):
    """dense (B, C, bz, by, bx) -> (M, C) at the given cells."""
    return dense.flatten(2)[cell_b, :, cell_idx]


class FeatureEncoderBranch(nn.Module):
    """Centred cell features (M, D) -> k latent channels on the dense grid.

    A learned linear projection D -> ``proj`` runs at occupied cells only (the D channels are never put on the grid), then
    1x1x1 convolutions with GroupNorm and SiLU, as in the existing geometry head: proj -> hidden -> hidden -> k.

    ``fixed_empty``: every empty cell gets the same constant unit vector, (1, ..., 1) / sqrt(k), in every frame. Without it
    (checkpoints trained before the option existed) empty cells get the head's output for a zero input, which changes from
    frame to frame through the GroupNorm statistics and which the feature decoder is very sensitive to.
    """

    def __init__(self, dim, k=8, proj=64, hidden=64, fixed_empty=False):
        super().__init__()
        self.dim, self.k, self.fixed_empty = int(dim), int(k), bool(fixed_empty)
        self.proj = nn.Linear(dim, proj, bias=False)
        self.head = nn.Sequential(
            nn.Conv3d(proj, hidden, 1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
            nn.Conv3d(hidden, hidden, 1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
            nn.Conv3d(hidden, k, 1),
        )

    def forward(self, g, cell_b, cell_idx, B, grid_zyx):
        z = self.head(scatter_cells(self.proj(g), cell_b, cell_idx, B, grid_zyx))
        if self.fixed_empty:
            occupied = scatter_cells(z.new_ones(len(cell_idx), 1), cell_b, cell_idx, B, grid_zyx) > 0
            z = torch.where(occupied, z, z.new_tensor(self.k**-0.5))
        return z


class FeatureDecoder(nn.Module):
    """The k feature channels of the latent -> centred feature prediction g_hat (M, D) at the given cells.

    Two 3x3x3 convolutions on the dense latent grid give each cell context from its neighbours' feature channels
    (k -> mid -> ctx); an MLP ctx -> hidden -> D then runs at the requested cells only.
    """

    def __init__(self, k, dim, mid=64, ctx=128, hidden=256):
        super().__init__()
        self.ctx = nn.Sequential(
            nn.Conv3d(k, mid, 3, padding=1),
            nn.GroupNorm(8, mid),
            nn.SiLU(),
            nn.Conv3d(mid, ctx, 3, padding=1),
            nn.GroupNorm(8, ctx),
            nn.SiLU(),
        )
        self.mlp = nn.Sequential(nn.Linear(ctx, hidden), nn.SiLU(), nn.Linear(hidden, dim))

    def forward(self, z_feat, cell_b, cell_idx):
        return self.mlp(gather_cells(self.ctx(z_feat), cell_b, cell_idx))


def feature_loss(g_hat, g, beta=1.0):
    """(1 - cos(g_hat, g)) + beta * ||g_hat - g||^2, averaged over cells, in fp32. Returns (loss, mean cosine, mean sq. error)."""
    g_hat, g = g_hat.float(), g.float()
    cos = F.cosine_similarity(g_hat, g, dim=-1, eps=1e-6)
    sq = ((g_hat - g) ** 2).sum(-1)
    return (1 - cos).mean() + beta * sq.mean(), cos.mean().detach(), sq.mean().detach()
