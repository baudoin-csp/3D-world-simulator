"""Draw a lean, plain-English scheme of --init-expand (widening dyn_100pct from 8 to 16 latent channels).

Usage:  python make_init_expand_scheme.py [out.png]
"""
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

W, H = 104, 38
INK, MUTED = "#1F2328", "#57606A"
G_FILL, G_EDGE = "#E6E9EE", "#7D8590"
A_FILL, A_EDGE = "#F3F5F8", "#9AA3AE"
B_FILL, B_EDGE, B_TXT = "#D6E8FC", "#3B7DDD", "#1D4F91"
O_FILL, O_EDGE, O_TXT = "#FDE8D7", "#C8561B", "#9A3F0E"


def draw():
    fig = plt.figure(figsize=(8.4, 8.4 * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    def pill(x0, x1, y0, y1, fc, ec, lw=1.05, r=1.1, ls="-"):
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0), x1 - x0, y1 - y0,
                boxstyle=f"round,pad=0,rounding_size={r}",
                fc=fc, ec=ec, lw=lw, ls=ls,
            )
        )

    def arrow(pts, col=MUTED, lw=1.2, head=0.48):
        if len(pts) > 2:
            xs, ys = zip(*pts[:-1])
            ax.plot(xs, ys, color=col, lw=lw, solid_capstyle="butt")
        ax.annotate(
            "", xy=pts[-1], xytext=pts[-2],
            arrowprops=dict(
                arrowstyle=f"-|>,head_length={head},head_width={head * 0.5}",
                color=col, lw=lw, shrinkA=0, shrinkB=0,
            ),
        )

    def frame_strip(x0, y0, w_total, h, compact=False, future=False):
        """One 25-ch frame slice: [geo/col 8 | NEW feat 8 | act 8 | noise 1]."""
        # Exact proportional widths: 8 : 8 : 8 : 1 (slightly boost 1-ch sliver on tiny compact tiles for legibility)
        if compact:
            w_n = max(w_total * (1 / 25), 0.55)
            w_blk = (w_total - w_n) / 3.0
        else:
            w_n = w_total * (1.2 / 25)  # visually thin (~1/21) so it reads cleanly as dim 1
            w_blk = (w_total - w_n) / 3.0
        ec_g = O_EDGE if future else G_EDGE
        ec_a = O_EDGE if future else A_EDGE
        x_gc = x0
        x_ft = x_gc + w_blk
        x_ac = x_ft + w_blk
        x_no = x_ac + w_blk

        ax.add_patch(Rectangle((x_gc, y0), w_blk, h, fc=G_FILL, ec=ec_g, lw=0.85))
        ax.add_patch(Rectangle((x_ft, y0), w_blk, h, fc=O_FILL, ec=O_EDGE, lw=0.95, hatch="///"))
        ax.add_patch(Rectangle((x_ac, y0), w_blk, h, fc=A_FILL, ec=ec_a, lw=0.85))
        ax.add_patch(Rectangle((x_no, y0), w_n, h, fc=B_FILL, ec=B_EDGE, lw=0.85))

        if not compact:
            ax.text(x_gc + w_blk / 2, y0 + h / 2, "geo/col\n(8)", fontsize=5.8, ha="center", va="center", color=INK, linespacing=1.05)
            ax.text(x_ft + w_blk / 2, y0 + h / 2, "NEW feat\n(8)", fontsize=5.8, fontweight="bold", ha="center", va="center",
                    color=O_TXT, linespacing=1.05,
                    bbox=dict(boxstyle="square,pad=0.12", fc="#FFF7F2", ec="none", alpha=0.88))
            ax.text(x_ac + w_blk / 2, y0 + h / 2, "act\n(8)", fontsize=5.8, ha="center", va="center", color=INK, linespacing=1.05)
            ax.text(x_no + w_n / 2, y0 + h / 2, "1", fontsize=5.5, fontweight="bold", ha="center", va="center", color=B_TXT)
            # Small clean callout under the thin noise (1) sliver
            nx = x_no + w_n / 2
            ax.plot([nx, nx], [y0 + h + 0.15, y0 + h + 1.35], color=B_EDGE, lw=0.8)
            ax.text(nx, y0 + h + 1.65, "noise (1)", fontsize=5.6, fontweight="bold", ha="right", va="top", color=B_TXT)

    # ---- Compact legend on top ----
    pill(1.5, 4.2, 1.2, 3.1, G_FILL, G_EDGE, lw=0.9, r=0.35)
    ax.text(5.0, 2.15, "copied from dyn_100pct (geo/col, act, noise)", fontsize=6.4, color=INK, va="center")
    ax.add_patch(Rectangle((44.0, 1.2), 2.7, 1.9, fc=O_FILL, ec=O_EDGE, lw=0.9, hatch="///"))
    ax.text(47.5, 2.15, "new random init (8 feat ch)", fontsize=6.4, fontweight="bold", color=O_TXT, va="center")
    ax.text(102.0, 2.15, "all weights trained (nothing frozen)",
            fontsize=6.1, color=MUTED, ha="right", va="center")

    # =========================================================================
    # Left: Two widened input layers (plain-English titles)
    # =========================================================================
    lx0 = 1.5
    lw_box = 37.5

    # Top input layer: Spatial U-Net input (9 stacked frames: f1..f8 history + f9 future)
    ax.text(lx0, 5.8, "Input 1 — Spatial U-Net input", fontsize=6.9, fontweight="bold", color=INK, va="top")
    ax.text(lx0 + lw_box, 5.8, "9 × (17 → 25) = 153 → 225 ch", fontsize=5.9, color=MUTED, ha="right", va="top")

    y_e0, h_e0 = 11.2, 5.0
    sw = 6.7
    gap = 0.65
    f1x = lx0
    f2x = f1x + sw + gap
    f8x = f2x + sw + 3.2
    f9x = lx0 + lw_box - sw

    ax.plot([f1x, f8x + sw], [9.6, 9.6], color=G_EDGE, lw=0.85)
    ax.text((f1x + f8x + sw) / 2, 8.9, "8 history frames", fontsize=6.0, fontweight="bold", ha="center", va="bottom", color=INK)
    ax.plot([f9x, f9x + sw], [9.6, 9.6], color=O_EDGE, lw=0.9)
    ax.text(f9x + sw / 2, 8.9, "future", fontsize=6.0, fontweight="bold", ha="center", va="bottom", color=O_TXT)

    div_x = (f8x + sw + f9x) / 2
    ax.plot([div_x, div_x], [9.8, y_e0 + h_e0 + 1.8], color="#B8C0CC", lw=0.85, ls="--")

    for sx, lbl in [(f1x, "f1"), (f2x, "f2"), (f8x, "f8")]:
        frame_strip(sx, y_e0, sw, h_e0, compact=True, future=False)
        ax.text(sx + sw / 2, y_e0 + h_e0 + 0.6, lbl, fontsize=5.7, ha="center", va="top", color=MUTED)
    ax.text((f2x + sw + f8x) / 2, y_e0 + h_e0 / 2, "···", fontsize=8.5, ha="center", va="center", color=MUTED)

    frame_strip(f9x, y_e0, sw, h_e0, compact=True, future=True)
    ax.text(f9x + sw / 2, y_e0 + h_e0 + 0.6, "f9", fontsize=5.8, fontweight="bold", ha="center", va="top", color=O_TXT)

    # Bottom input layer: Per-frame token input (1 frame = 25 ch, zoomed-in view)
    ax.text(lx0, 21.6, "Input 2 — Per-frame token input", fontsize=6.9, fontweight="bold", color=INK, va="top")
    ax.text(lx0 + lw_box, 21.6, "17 → 25 ch per frame", fontsize=5.9, color=MUTED, ha="right", va="top")
    y_lat, h_lat = 24.4, 6.8
    frame_strip(lx0, y_lat, lw_box, h_lat, compact=False)

    # =========================================================================
    # Center: Unchanged backbone (100% copied)
    # =========================================================================
    mx0, mx1, my0, my1 = 44.5, 71.5, 11.2, 31.4
    pill(mx0, mx1, my0, my1, G_FILL, G_EDGE, lw=1.15, r=1.3)
    ax.text((mx0 + mx1) / 2, 15.6, "Rest of CoarseDynamics3D", fontsize=7.2, fontweight="bold",
            ha="center", va="center", color=INK)
    ax.text((mx0 + mx1) / 2, 20.6, "3D U-Net (enc / mid / dec)\ntemporal attention · FiLM\naction & noise MLPs",
            fontsize=6.2, ha="center", va="center", color=INK, linespacing=1.35)
    ax.text((mx0 + mx1) / 2, 28.0, "100% copied from dyn_100pct\n(identical shapes)",
            fontsize=6.0, fontweight="bold", ha="center", va="center", color=MUTED, linespacing=1.2)

    arrow([(lx0 + lw_box + 0.6, y_e0 + h_e0 / 2), (mx0, y_e0 + h_e0 / 2)], col=G_EDGE, lw=1.25)
    arrow([(lx0 + lw_box + 0.6, y_lat + h_lat / 2), (mx0, y_lat + h_lat / 2)], col=G_EDGE, lw=1.25)

    # =========================================================================
    # Right: Widened output layer (8 -> 16 output channels)
    # =========================================================================
    ox0, ox1 = 77.5, 102.0
    ax.text(ox0, 5.8, "Next-frame output layer", fontsize=6.9, fontweight="bold", color=INK, va="top")
    ax.text(ox0, 8.3, "8 → 16 output channels", fontsize=6.1, color=MUTED, va="top")

    oy0, oh = 12.2, 8.0
    ax.add_patch(Rectangle((ox0, oy0), ox1 - ox0, oh, fc=G_FILL, ec=G_EDGE, lw=0.95))
    ax.text((ox0 + ox1) / 2, oy0 + 2.6, "geo/col channels (0..7)", fontsize=6.3, fontweight="bold", ha="center", va="center", color=INK)
    ax.text((ox0 + ox1) / 2, oy0 + 5.5, "copied · zero loss grad · discarded", fontsize=5.7, ha="center", va="center", color=MUTED)

    ax.add_patch(Rectangle((ox0, oy0 + oh), ox1 - ox0, oh, fc=O_FILL, ec=O_EDGE, lw=1.1, hatch="///"))
    ax.text((ox0 + ox1) / 2, oy0 + oh + 2.6, "NEW feat channels (8..15)", fontsize=6.4, fontweight="bold", ha="center", va="center",
            color=O_TXT, bbox=dict(boxstyle="square,pad=0.14", fc="#FFF7F2", ec="none", alpha=0.9))
    ax.text((ox0 + ox1) / 2, oy0 + oh + 5.5, "random init · trained by loss", fontsize=5.8, fontweight="bold", ha="center", va="center",
            color=O_TXT, bbox=dict(boxstyle="square,pad=0.12", fc="#FFF7F2", ec="none", alpha=0.9))

    ax.text((ox0 + ox1) / 2, oy0 + 2 * oh + 1.5, "geo/col always come from frozen dyn_100pct",
            fontsize=5.6, ha="center", va="top", color=MUTED)

    arrow([(mx1, 20.2), (ox0, 20.2)], col=G_EDGE, lw=1.3)

    return fig


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "savefig.dpi": 400, "savefig.bbox": "tight"})
    out = sys.argv[1] if len(sys.argv) > 1 else "init_expand_scheme.png"
    draw().savefig(out)
    print("wrote", out)
