"""Draw a lean, compact 9-slot strip diagram of one feature-dynamics step.

Usage:  python make_dynamics_rollout_scheme.py [out.png]
"""
import sys

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

W, H = 102, 43
INK, MUTED = "#1F2328", "#57606A"
G_FILL, G_EDGE = "#E6E9EE", "#7D8590"
O_FILL, O_EDGE, O_TXT = "#FDE8D7", "#C8561B", "#9A3F0E"
B_FILL, B_EDGE, B_TXT = "#EBF3FC", "#3B7DDD", "#1D4F91"


def draw():
    fig = plt.figure(figsize=(8.2, 8.2 * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    def pill(x0, x1, y0, y1, fc, ec, lw=1.1, r=1.1, ls="-"):
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0), x1 - x0, y1 - y0,
                boxstyle=f"round,pad=0,rounding_size={r}",
                fc=fc, ec=ec, lw=lw, ls=ls,
            )
        )

    def arrow(pts, col=MUTED, lw=1.2, ls="-", over=False, head=0.5):
        halo = [pe.withStroke(linewidth=3.2, foreground="white")] if over else None
        if len(pts) > 2:
            xs, ys = zip(*pts[:-1])
            ax.plot(xs, ys, color=col, lw=lw, ls=ls, solid_capstyle="butt", path_effects=halo)
        ax.annotate(
            "", xy=pts[-1], xytext=pts[-2],
            arrowprops=dict(
                arrowstyle=f"-|>,head_length={head},head_width={head * 0.5}",
                color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=0, path_effects=halo,
            ),
        )

    # =========================================================================
    # Left-center: Lean 9-slot input strip (8 history + 1 future slot)
    # Row order puts noise level right beneath the latent frames so upward
    # "add noise" arrows never cross the actions row.
    # =========================================================================
    y_top = 11.2     # geo/col (8)
    y_bot = 16.4     # feat (8)
    row_h = 5.2
    y_sig = 25.4     # noise level strip (gap 3.8 below y_bot+row_h=21.6 for upward "+noise" arrows)
    y_act = 30.2     # actions strip

    ax.text(13.2, y_top + row_h / 2, "geo/col (8)", fontsize=6.6, fontweight="bold", ha="right", va="center", color=INK)
    ax.text(13.2, y_bot + row_h / 2, "feat (8)", fontsize=6.6, fontweight="bold", ha="right", va="center", color=O_TXT)
    ax.text(13.2, y_sig + 1.7, "noise level", fontsize=6.5, fontweight="bold", ha="right", va="center", color=B_TXT)
    ax.text(13.2, y_act + 1.6, "actions", fontsize=6.5, ha="right", va="center", color=MUTED)

    slot_w = 5.4
    gap = 0.65
    slots = [
        (14.5, "1", r"$a_1$", r"$\sigma_1$"),
        (14.5 + (slot_w + gap), "2", r"$a_2$", r"$\sigma_2$"),
        (14.5 + 2 * (slot_w + gap), "3", r"$a_3$", r"$\sigma_3$"),
    ]
    dots_x = 14.5 + 3 * (slot_w + gap) + 1.6
    s8_x = dots_x + 2.3
    s9_x = s8_x + slot_w + 3.0

    all_hist = slots + [(s8_x, "8", r"$a_8$", r"$\sigma_8$")]
    for sx, num, albl, slbl in all_hist:
        cx = sx + slot_w / 2
        ax.text(cx, y_top - 0.9, num, fontsize=6.3, ha="center", va="bottom", color=MUTED)
        ax.add_patch(Rectangle((sx, y_top), slot_w, row_h, fc=G_FILL, ec=G_EDGE, lw=0.85))
        ax.add_patch(Rectangle((sx, y_bot), slot_w, row_h, fc=O_FILL, ec=O_EDGE, lw=0.85))
        # Upward dashed blue arrow: during training, Gaussian noise of std sigma_i is added to the frame (all 16 ch)
        arrow([(cx, y_sig), (cx, y_bot + row_h + 0.1)], col=B_EDGE, lw=0.95, ls="--", head=0.38)
        ax.add_patch(Rectangle((sx, y_sig), slot_w, 3.4, fc=B_FILL, ec=B_EDGE, lw=0.85))
        ax.text(cx, y_sig + 1.7, slbl, fontsize=6.4, ha="center", va="center", color=B_TXT)
        ax.add_patch(Rectangle((sx, y_act), slot_w, 3.2, fc="#F8F9FA", ec="#C8CFD8", lw=0.75))
        ax.text(cx, y_act + 1.6, albl, fontsize=6.2, ha="center", va="center", color=INK)

    # Clear compact label right on the upward arrows band
    ax.text(13.2, (y_bot + row_h + y_sig) / 2, "train: +noise", fontsize=5.9, fontweight="bold",
            ha="right", va="center", color=B_TXT)
    ax.text(dots_x, (y_bot + row_h + y_sig) / 2, r"$+\mathcal{N}(0,\sigma_i^2)$", fontsize=5.8,
            ha="center", va="center", color=B_TXT)

    # Ellipsis between slot 3 and slot 8
    for ymid in (y_top + row_h / 2, y_bot + row_h / 2, y_sig + 1.7, y_act + 1.6):
        ax.text(dots_x, ymid, "···", fontsize=8.5, ha="center", va="center", color=MUTED)

    # History header
    hist_x0, hist_x1 = 14.5, s8_x + slot_w
    ax.plot([hist_x0, hist_x1], [8.1, 8.1], color="#B0B8C4", lw=0.85)
    ax.text((hist_x0 + hist_x1) / 2, 7.3, "8-frame history", fontsize=6.8, fontweight="bold", ha="center", va="bottom", color=INK)

    # Slot 9 (future slot)
    s9_w = 10.4
    s9_cx = s9_x + s9_w / 2
    ax.text(s9_cx + 1.1, 8.7, "9 · future slot", fontsize=6.5, fontweight="bold", ha="left", va="center", color=O_TXT)

    ax.add_patch(Rectangle((s9_x, y_top), s9_w, row_h, fc="#D5DAE2", ec=G_EDGE, lw=1.0))
    ax.text(s9_cx, y_top + row_h / 2, "pred. geo/col", fontsize=6.1, fontweight="bold", ha="center", va="center", color=INK)

    ax.add_patch(Rectangle((s9_x, y_bot), s9_w, row_h, fc="#FAD5B8", ec=O_EDGE, lw=1.0, hatch="///"))
    ax.text(s9_cx, y_bot + row_h / 2, r"$\mathcal{N}(0,1)$", fontsize=6.4, fontweight="bold",
            ha="center", va="center", color=O_TXT,
            bbox=dict(boxstyle="square,pad=0.12", fc="#FFF7F2", ec="none", alpha=0.9))

    # Upward solid blue arrow from level 1 -> N(0,1) future feat slot
    arrow([(s9_cx, y_sig), (s9_cx, y_bot + row_h + 0.1)], col=B_EDGE, lw=1.0, head=0.38)
    ax.text(s9_cx + 0.9, (y_bot + row_h + y_sig) / 2, "always", fontsize=5.6, ha="left", va="center", color=B_TXT)

    ax.add_patch(Rectangle((s9_x, y_sig), s9_w, 3.4, fc="#D6E8FC", ec=B_EDGE, lw=0.95))
    ax.text(s9_cx, y_sig + 1.7, "1", fontsize=6.8, fontweight="bold", ha="center", va="center", color=B_TXT)

    ax.add_patch(Rectangle((s9_x, y_act), s9_w, 3.2, fc="#F8F9FA", ec="#C8CFD8", lw=0.75))
    ax.text(s9_cx, y_act + 1.6, r"$a_9$", fontsize=6.3, ha="center", va="center", color=INK)

    # =========================================================================
    # Top sleek pill: Frozen geo/col dynamics (positioned over history, feeds Slot 9)
    # =========================================================================
    f_x0, f_x1, f_y0, f_y1 = 21.0, 44.0, 1.0, 5.4
    pill(f_x0, f_x1, f_y0, f_y1, G_FILL, G_EDGE, lw=1.0, r=1.0)
    ax.text((f_x0 + f_x1) / 2, (f_y0 + f_y1) / 2, "Frozen geo/col model (8 ch)",
            fontsize=6.7, fontweight="bold", ha="center", va="center", color=INK)

    arrow([(16.8, 7.6), (16.8, 3.2), (f_x0, 3.2)], col=G_EDGE, lw=1.15)
    ax.text(16.0, 5.1, "clean 8 ch + act", fontsize=5.7, ha="right", va="center", color=MUTED)
    arrow([(f_x1, 3.2), (s9_cx, 3.2), (s9_cx, y_top)], col=G_EDGE, lw=1.25, over=True)

    # =========================================================================
    # Right side: Feature dynamics pill with SEPARATE explicit arrows for:
    #   (1) 16-ch frames, (2) 9 noise levels (blue), (3) 9 actions (grey)
    # =========================================================================
    s9_end = s9_x + s9_w
    m_x0, m_x1, m_y0, m_y1 = s9_end + 9.0, s9_end + 25.5, 13.0, 33.4
    pill(m_x0, m_x1, m_y0, m_y1, O_FILL, O_EDGE, lw=1.35, r=1.2)
    ax.text((m_x0 + m_x1) / 2, 19.5, "Feature\ndynamics", fontsize=7.8, fontweight="bold",
            ha="center", va="center", color=O_TXT, linespacing=1.15)
    ax.text((m_x0 + m_x1) / 2, 24.8, "(16 ch)", fontsize=6.4, ha="center", va="center", color=INK)
    ax.text((m_x0 + m_x1) / 2, 29.8, "only this learns", fontsize=6.1, fontweight="bold",
            ha="center", va="center", color=O_TXT)

    # 1) Latent frames (16 ch) -> Feature dynamics
    bx = s9_end + 1.2
    ax.plot([bx, bx], [y_top + 0.6, y_bot + row_h - 0.6], color=O_EDGE, lw=1.0)
    arrow([(bx, y_top + row_h), (m_x0, y_top + row_h)], col=O_EDGE, lw=1.35)
    ax.text((bx + m_x0) / 2, y_top + row_h - 1.0, "9 frames", fontsize=5.8, fontweight="bold", ha="center", va="bottom", color=O_TXT)

    # 2) Dedicated blue arrow: 9 noise levels ALSO passed directly into Feature dynamics
    arrow([(s9_end, y_sig + 1.7), (m_x0, y_sig + 1.7)], col=B_EDGE, lw=1.35)
    ax.text((s9_end + m_x0) / 2, y_sig + 0.7, "9 levels", fontsize=5.9, fontweight="bold", ha="center", va="bottom", color=B_TXT)

    # 3) Dedicated grey arrow: 9 actions -> Feature dynamics
    arrow([(s9_end, y_act + 1.6), (m_x0, y_act + 1.6)], col=G_EDGE, lw=1.15)
    ax.text((s9_end + m_x0) / 2, y_act + 0.6, "9 actions", fontsize=5.8, ha="center", va="bottom", color=MUTED)

    # Output: combined next frame (compact tile on far right)
    out_x0 = m_x1 + 4.2
    out_w = 13.8
    out_y0 = 11.4
    ax.text(out_x0 + out_w / 2, out_y0 - 0.9, "next frame (16 ch)", fontsize=6.4, fontweight="bold",
            ha="center", va="bottom", color=INK)
    ax.add_patch(Rectangle((out_x0, out_y0), out_w, row_h, fc="#D5DAE2", ec=G_EDGE, lw=0.95))
    ax.text(out_x0 + out_w / 2, out_y0 + row_h / 2, "pred. geo/col (8)", fontsize=6.0, ha="center", va="center", color=INK)
    ax.add_patch(Rectangle((out_x0, out_y0 + row_h), out_w, row_h, fc="#F9CEB0", ec=O_EDGE, lw=0.95))
    ax.text(out_x0 + out_w / 2, out_y0 + row_h + row_h / 2, "pred. feat (8)", fontsize=6.1, fontweight="bold",
            ha="center", va="center", color=O_TXT)
    ax.text(out_x0 + out_w / 2, out_y0 + 2 * row_h + 1.1, "unnormalised", fontsize=5.6, ha="center", va="top", color=MUTED)

    arrow([(s9_cx, 3.2), (out_x0 - 2.1, 3.2), (out_x0 - 2.1, out_y0 + row_h / 2), (out_x0, out_y0 + row_h / 2)],
          col=G_EDGE, lw=1.1, ls="--", over=True)
    arrow([(m_x1, 19.2), (out_x0, 19.2)], col=O_EDGE, lw=1.35)

    # Compact Target / loss badge below next frame
    l_y0, l_y1 = 27.6, 33.4
    pill(out_x0, out_x0 + out_w, l_y0, l_y1, "#FFF7F2", O_EDGE, lw=1.05, r=0.8, ls="--")
    ax.text(out_x0 + out_w / 2, l_y0 + 1.9, "loss vs actual", fontsize=6.2, fontweight="bold", ha="center", va="center", color=O_TXT)
    ax.text(out_x0 + out_w / 2, l_y0 + 4.1, "encoded feat (8 ch)", fontsize=5.8, ha="center", va="center", color=INK)
    arrow([(m_x1 + 2.0, 19.2), (m_x1 + 2.0, (l_y0 + l_y1) / 2), (out_x0, (l_y0 + l_y1) / 2)], col=O_EDGE, lw=1.15, ls="--")

    # =========================================================================
    # Bottom inline key for the 9 noise levels (lean 2 lines)
    # =========================================================================
    ax.plot([14.5, s9_end], [35.4, 35.4], color=B_EDGE, lw=0.75, alpha=0.6)
    ax.text(14.5, 36.6, "Training:", fontsize=6.4, fontweight="bold", color=O_TXT, va="top")
    ax.text(22.6, 36.6, r"add Gaussian noise $\sigma_i \sim \mathcal{U}(0, 0.4)$ to each history frame (all 16 ch) — e.g. $[0.31, 0.05, \dots, 0.19 \mid \mathbf{1}]$",
            fontsize=6.2, color=INK, va="top")
    ax.text(14.5, 39.4, "Val / Eval:", fontsize=6.4, fontweight="bold", color=B_TXT, va="top")
    ax.text(22.6, 39.4, r"no noise added to history; levels $= [0.1, \dots, 0.1 \mid \mathbf{1}]$   (future feat always fresh $\mathcal{N}(0,1)$, level $1$)",
            fontsize=6.2, color=INK, va="top")

    return fig


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "savefig.dpi": 400, "savefig.bbox": "tight"})
    out = sys.argv[1] if len(sys.argv) > 1 else "dynamics_rollout_scheme.png"
    draw().savefig(out)
    print("wrote", out)
