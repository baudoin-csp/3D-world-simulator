"""Draw the feature-fusion scheme (Option B, no-fusion baseline): per-point D-dimensional features (VINO or Utonia)
encoded by a separate branch that shares only the latent grid with the geometry and colour paths.

Usage:  python make_feature_fusion_scheme.py [out.png]
Plain matplotlib; grey boxes = existing modules, orange boxes = new modules.
"""
import sys

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

W, H = 103, 136
INK, MUTED = "#1F2328", "#6B7280"
EX_FILL, EX_EDGE = "#F1F2F4", "#8A9099"
NEW_FILL, NEW_EDGE, NEW_TXT = "#FDEBDD", "#C8561B", "#9A3F0E"
LH = 2.05  # line height (7 pt text) in drawing units


def draw():
    fig = plt.figure(figsize=(7.2, 7.2 * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    def box(x0, x1, y0, y1, title, lines=(), new=False, accent=()):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.9",
                                    fc=NEW_FILL if new else EX_FILL, ec=NEW_EDGE if new else EX_EDGE,
                                    lw=1.3 if new else 0.9))
        ax.text(x0 + 1.2, y0 + 1.1, title, fontsize=8, fontweight="bold", color=NEW_TXT if new else INK, va="top")
        y = y0 + 3.6
        for s in lines:
            ax.text(x0 + 1.2, y, s, fontsize=7, color=INK, va="top")
            y += LH
        for s in accent:
            ax.text(x0 + 1.2, y, s, fontsize=7, color=NEW_TXT, va="top")
            y += LH

    def arrow(pts, new=False, dashed=False, over=False):
        col = NEW_EDGE if new else MUTED
        lw = 1.2 if new else 1.0
        ls = "--" if dashed else "-"
        halo = [pe.withStroke(linewidth=4.5, foreground="white")] if over else None
        if len(pts) > 2:
            xs, ys = zip(*pts[:-1])
            ax.plot(xs, ys, color=col, lw=lw, ls=ls, solid_capstyle="butt", path_effects=halo)
        ax.annotate("", xy=pts[-1], xytext=pts[-2],
                    arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color=col, lw=lw, ls=ls,
                                    shrinkA=0, shrinkB=0, path_effects=halo))

    # ---------------- panel a: autoencoder
    ax.text(1.0, 2.2, "a", fontsize=10, fontweight="bold", va="center")
    ax.text(4.0, 2.2, "Baseline: the feature branch runs beside the geometry and colour paths and shares only the latent grid",
            fontsize=9, va="center")
    for i, (lab, new) in enumerate([("trained, frozen", False), ("new, trained", True)]):
        x = 4.0 + 16 * i
        ax.add_patch(FancyBboxPatch((x, 4.7), 3.2, 1.8, boxstyle="round,pad=0,rounding_size=0.4",
                                    fc=NEW_FILL if new else EX_FILL, ec=NEW_EDGE if new else EX_EDGE, lw=1.0))
        ax.text(x + 4.2, 5.6, lab, fontsize=7, va="center")
    ax.text(40.0, 5.6, "D: feature dimension of VINO or Utonia", fontsize=7, color=MUTED, va="center")

    r1, r2, r3, r4 = (8.5, 16.5), (19.5, 29.5), (33, 46.5), (53, 66.5)
    box(2, 64, *r1, "Point cloud", [r"$p_i = (x, y, z)$,  $c_i = (r, g, b)$  ·  N × 6"])
    box(68, 98, *r1, "Per-point features", [r"$f_i \in \mathbb{R}^{D}$, precomputed in the dataset"], new=True)
    box(2, 64, *r2, "Voxelise", ["mean of (p, c) per fine voxel; grid 8× finer than the latent"])
    box(68, 98, *r2, "Per-cell mean & centring",
        [r"L2-normalise $f_i$, average per cell $\to m_c$",
         r"$t_c = m_c / \|m_c\|$,  $g_c = t_c - \mu$",
         r"centred $g_c \in \mathbb{R}^{D}$ per occupied cell"],
        new=True)
    arrow([(33, r1[1]), (33, r2[0])])
    arrow([(83, r1[1]), (83, r2[0])], new=True)

    box(2, 32, *r3, "Geometry tower", ["reads xyz + rgb", "stem + 3 sparse residual stages", "→ dense, 64 per latent cell"])
    box(34, 64, *r3, "Colour tower", ["reads rgb", "stem + 3 sparse residual stages", "→ dense, 64 per latent cell"])
    box(68, 98, *r3, "Input projection (learned)",
        [r"Linear $D \to 64$ on $g_c$ at occupied cells", "trained end to end", "dense grid, 0 in empty cells"], new=True)
    arrow([(17, r2[1]), (17, r3[0])])
    arrow([(49, r2[1]), (49, r3[0])])
    arrow([(83, r2[1]), (83, r3[0])], new=True)

    box(2, 32, *r4, "Geometry head", ["[64, cell skip 6] → 64 → 64", "→ mean 4 (logvar dropped)"])
    box(34, 64, *r4, "Colour head", ["[64, cell rgb 3] → 64 → mean 4", "+ direct copy of cell rgb"])
    box(68, 98, *r4, "Feature head", ["projection 64 → 64 → 64 → k = 8", "1³ convs, GroupNorm, SiLU",
                                      r"empty cells: constant $(1,\dots,1)/\sqrt{k}$",
                                      "reads the features only"], new=True)
    arrow([(17, r3[1]), (17, r4[0])])
    arrow([(49, r3[1]), (49, r4[0])])
    arrow([(83, r3[1]), (83, r4[0])], new=True)

    lt = (70.5, 76.5)
    for x0, x1, lab, new in [(2, 32, "geometry · 4", False), (34, 64, "colour · 4", False), (68, 98, "feature · k = 8", True)]:
        ax.add_patch(Rectangle((x0, lt[0]), x1 - x0, lt[1] - lt[0], fc=NEW_FILL if new else "#DCDFE4",
                               ec=NEW_EDGE if new else EX_EDGE, lw=1.3 if new else 0.9))
        ax.text((x0 + x1) / 2, sum(lt) / 2, lab, fontsize=8, ha="center", va="center", color=NEW_TXT if new else INK)
    ax.text(10.5, lt[1] + 1.0, "latent z: 8 + k channels per latent cell, unit length per group", fontsize=7, color=MUTED, va="top")
    arrow([(17, r4[1]), (17, lt[0])])
    arrow([(49, r4[1]), (49, lt[0])])
    arrow([(83, r4[1]), (83, lt[0])], new=True)

    r6 = (83, 96.5)
    box(2, 64, *r6, "Decoder (unchanged)", ["reads the geometry and colour channels only, z[:, :8]",
                                            "3³ convs 8 → 64 → 64 → 128, then levels 0 and 1",
                                            "heads: occupancy, rgb, classes, tactile, Gaussians"])
    box(68, 98, *r6, "Feature decoder", ["reads the k feature channels only", "3³ convs k → 64 → 128",
                                         "MLP 128 → 256 → D per cell", "run only at occupied cells"], new=True)
    arrow([(6, lt[1]), (6, r6[0])])
    arrow([(56, lt[1]), (56, r6[0])])
    arrow([(83, lt[1]), (83, r6[0])], new=True)

    r7 = (100.5, 110)
    box(2, 64, *r7, "Existing losses", ["occupancy, rgb, classes, tactile, render, consistency × 100"],
        accent=["not used: geometry and colour stay exactly the trained model's"])
    box(68, 98, *r7, "Feature loss", [r"$(1-\cos(\hat g, g)) + \beta\,\|\hat g - g\|^2$,  $\beta = 1$",
                                      r"$g = t - \mu$, on occupied cells"], new=True)
    arrow([(33, r6[1]), (33, r7[0])])
    arrow([(83, r6[1]), (83, r7[0])], new=True)
    arrow([(98, 24.5), (100.3, 24.5), (100.3, 106.0), (98, 106.0)], new=True, dashed=True)
    ax.text(101.6, 65.0, "target", fontsize=7, color=NEW_TXT, rotation=90, ha="center", va="center")

    # ---------------- panel b: dynamics
    ax.text(1.0, 115.0, "b", fontsize=10, fontweight="bold", va="center")
    ax.text(4.0, 115.0, "The trained dynamics model keeps predicting geometry and colour; a second model predicts the features",
            fontsize=9, va="center")
    rb = (118.5, 133.5)
    box(2, 40, *rb, "Dynamics model (dyn_100pct)", ["CoarseDynamics3D, 8 channels", "history of 8 frames + actions",
                                                   "→ geometry and colour of the next frame"])
    box(44, 98, *rb, "Feature dynamics model",
        ["CoarseDynamics3D, 8 + k channels, started from dyn_100pct widened",
         "reads the 8 + k history, the actions, and the next geometry",
         "and colour predicted on the left (noise in the feature slot)",
         "→ the k feature channels of the next frame; loss on those only"], new=True)
    arrow([(40, 126), (44, 126)])
    return fig


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "savefig.dpi": 400, "savefig.bbox": "tight"})
    out = sys.argv[1] if len(sys.argv) > 1 else "feature_fusion_scheme.png"
    draw().savefig(out)
    print("wrote", out)
