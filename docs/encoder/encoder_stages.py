"""Generate an SVG showing the sparse voxel encoder (SpconvEncoder, models/occupancy_vae.py) on a voxelized mushroom.

Same outer cube in every panel; only cell size, cell count and the feature vectors change.
Illustrative grid 32^3 -> 4^3 (three stride-2 stages, factor 8 per axis, as in the released code).

Faithful to the code:
  * points -> mean 6-vector per fine voxel (standardised xyz + rgb)
  * two towers on the SAME active voxels: geometry (6 ch in) and colour (rgb, 3 ch in)
  * stem = 1x1x1 submanifold conv, no bias
  * each stage = 2 sparse residual blocks (submanifold 3^3) + SparseConv3d k3 s2 p1;
    a coarse cell is active if ANY fine voxel in its 3^3 window (fine 2j-1, 2j, 2j+1) is active
  * densify at the latent grid, append the per-cell skip (centroid + mean rgb; rgb only for colour)
  * per-cell 1x1x1 heads -> mean (4) + logvar (4) per tower; logvar discarded
  * latent = [geometry 4, colour 4], each half scaled to unit length
"""
import sys
import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else "encoder_stages.svg"
rng = np.random.default_rng(7)

N0 = 32
C30 = np.cos(np.pi / 6)

# ---------------------------------------------------------------- object
def hexrgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255.0

RED, RED2 = hexrgb("#C9302C"), hexrgb("#B22722")
WHITE = hexrgb("#F5F1E8")
STEM, STEM2 = hexrgb("#E9D9B6"), hexrgb("#DCC89F")
MOSS, MOSS2 = hexrgb("#4F8A3B"), hexrgb("#74AA4C")

occ = np.zeros((N0, N0, N0), bool)
col = np.zeros((N0, N0, N0, 3))
kind = np.zeros((N0, N0, N0), int)  # 1 moss, 2 stem, 3 cap

# the object fills part of the workspace, as in real scenes, so the latent grid keeps empty cells
SC = 0.62
cx = cy = 10.5
cap_c = np.array([cx, cy, 14.0 * SC]); rx, rz = 12.5 * SC, 11.5 * SC
theta_phi = [(45, 35), (20, 62), (70, 62), (-25, 55), (115, 50), (45, 75), (0, 15), (160, 30), (-70, 40), (85, 22)]
spots = [cap_c + np.array([rx * np.sin(np.radians(p)) * np.cos(np.radians(t)),
                           rx * np.sin(np.radians(p)) * np.sin(np.radians(t)),
                           rz * np.cos(np.radians(p))]) for t, p in theta_phi]

for x in range(N0):
    for y in range(N0):
        for z in range(N0):
            px, py, pz = x + 0.5, y + 0.5, z + 0.5
            rr = (px - cx) ** 2 + (py - cy) ** 2
            if z <= 1 and rr <= (13.5 * SC) ** 2:
                occ[x, y, z] = True; kind[x, y, z] = 1
                col[x, y, z] = MOSS if rng.random() < 0.55 else MOSS2
            elif 2 <= z <= int(15 * SC) and rr <= (4.6 * SC) ** 2:
                occ[x, y, z] = True; kind[x, y, z] = 2
                col[x, y, z] = STEM if rng.random() < 0.6 else STEM2
            elif pz >= 14 and rr / rx ** 2 + (pz - cap_c[2]) ** 2 / rz ** 2 <= 1:
                occ[x, y, z] = True; kind[x, y, z] = 3
                p = np.array([px, py, pz])
                if min(np.linalg.norm(p - s) for s in spots) < 2.4 * SC:
                    col[x, y, z] = WHITE
                else:
                    col[x, y, z] = RED if rng.random() < 0.7 else RED2

# keep only the surface shell: a point cloud only samples visible surfaces
pad = np.pad(occ, 1)
interior = (pad[2:, 1:-1, 1:-1] & pad[:-2, 1:-1, 1:-1] & pad[1:-1, 2:, 1:-1] &
            pad[1:-1, :-2, 1:-1] & pad[1:-1, 1:-1, 2:] & pad[1:-1, 1:-1, :-2])
occ = occ & ~interior

# highlighted cell: a red cap voxel facing the viewer, not on a spot
best, hl = -1e9, None
d = np.array([1, 1, 1.1]); d /= np.linalg.norm(d)
for x, y, z in zip(*np.nonzero(occ & (kind == 3))):
    if np.allclose(col[x, y, z], WHITE):
        continue
    v = np.array([x + .5 - cx, y + .5 - cy, z + .5 - cap_c[2]]); v /= np.linalg.norm(v)
    s = v @ d
    if s > best:
        best, hl = s, (x, y, z)

# ---------------------------------------------------------------- points (what the cameras give)
# one point per surface voxel, three in the highlighted voxel; the voxel feature is their mean
pts, pcol = [], []
for x, y, z in np.argwhere(occ):
    k = 3 if (x, y, z) == hl else 1
    for _ in range(k):
        pts.append(np.array([x, y, z]) + rng.uniform(0.1, 0.9, 3))  # noqa
        pcol.append(np.clip(col[x, y, z] + rng.normal(0, 0.035, 3), 0, 1))
pts, pcol = np.array(pts), np.array(pcol)
std = lambda p: p / N0 * 2 - 1                    # stand-in for (xyz - pos_mean) / pos_std
in_hl = np.all(np.floor(pts).astype(int) == np.array(hl), axis=1)
hl_pts = np.hstack([std(pts[in_hl]), pcol[in_hl]])  # (3, 6) point feature vectors
hl_vox = hl_pts.mean(0)                              # voxelize(): mean of the points in the voxel

# ---------------------------------------------------------------- coarsen like SparseConv3d(k=3, stride=2, pad=1)
def coarsen(o, c):
    """Coarse site j is active if any fine voxel 2j-1, 2j, 2j+1 (per axis) is active.
    Colour = mean colour over that overlapping 3^3 window (display only; real features are learned)."""
    m = o.shape[0] // 2
    po = np.pad(o, 1).astype(float)
    pc = np.pad(c, ((1, 1), (1, 1), (1, 1), (0, 0)))
    cnt = np.zeros((m, m, m)); s = np.zeros((m, m, m, 3))
    for a in range(3):
        for b in range(3):
            for e in range(3):
                w = po[a:a + 2 * m:2, b:b + 2 * m:2, e:e + 2 * m:2]
                cnt += w
                s += pc[a:a + 2 * m:2, b:b + 2 * m:2, e:e + 2 * m:2] * w[..., None]
    return cnt > 0, s / np.maximum(cnt, 1)[..., None]

def coarsen_blocks(o, c):  # the old 2x2x2 rule, kept only to report the difference
    n = o.shape[0] // 2
    o2 = o.reshape(n, 2, n, 2, n, 2).transpose(0, 2, 4, 1, 3, 5).reshape(n, n, n, 8)
    return o2.any(-1)

levels = [(occ, col)]
for _ in range(3):
    levels.append(coarsen(*levels[-1]))
old = [occ]
for _ in range(3):
    old.append(coarsen_blocks(old[-1], None))

# per-cell skip at the latent grid (_bottleneck_feat_grid): plain binning of the POINTS, no window
F = 8
hc = tuple(v // F for v in hl)
cell_pts = np.all(np.floor(pts / F).astype(int) == np.array(hc), axis=1)
skip = np.hstack([std(pts[cell_pts]).mean(0), pcol[cell_pts].mean(0)])   # centroid (3) + mean rgb (3)

# ---------------------------------------------------------------- drawing
S = 118.0            # cube edge in px (world)
PANEL_W = 246.0
LEFT = 40.0
TOP = 64.0
CUBE_TOP = TOP + 34
VEC_TOP = CUBE_TOP + 2 * S + 118
EH, EW = 4.4, 20.0   # vector entry height / width
ETH_BLUE = "#215CAF"
TEAL = "#0F8A7E"
INK = "#1F2328"
MUTED = "#6B7280"
FONT = "Helvetica, Arial, sans-serif"

out = []
def add(s): out.append(s)

def proj(p, ox, oy, u):
    x, y, z = p
    return ox + (x - y) * C30 * u, oy + (x + y) * 0.5 * u - z * u

def poly(pts_, fill, stroke=None, sw=0.0, op=1.0):
    d_ = " ".join(f"{a:.1f},{b:.1f}" for a, b in pts_)
    st = f' stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"' if stroke else ""
    o_ = f' fill-opacity="{op}"' if op < 1 else ""
    return f'<polygon points="{d_}" fill="{fill}"{o_}{st}/>'

def rgbhex(c):
    c = np.clip(c, 0, 1)
    return "#%02x%02x%02x" % tuple(int(round(v * 255)) for v in c)

def line(a, b, color, w, dash=None, op=1.0):
    ds = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" '
            f'stroke="{color}" stroke-width="{w}" stroke-opacity="{op}"{ds}/>')

def text(x, y, s, size=12, weight="normal", color=INK, anchor="middle", italic=False):
    st = ' font-style="italic"' if italic else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}"{st}>{s}</text>')

def cube_faces(P, x, y, z, base, edge, s=1.0, top=True, right=True, left=True):
    o = (1 - s) / 2
    x0, y0, z0, x1, y1, z1 = x + o, y + o, z + o, x + o + s, y + o + s, z + o + s
    g = []
    if top:
        g.append(poly([P((x0, y0, z1)), P((x1, y0, z1)), P((x1, y1, z1)), P((x0, y1, z1))],
                      rgbhex(base * 1.0 + 0.04), rgbhex(base * 0.75), edge))
    if right:
        g.append(poly([P((x1, y0, z0)), P((x1, y1, z0)), P((x1, y1, z1)), P((x1, y0, z1))],
                      rgbhex(base * 0.86), rgbhex(base * 0.65), edge))
    if left:
        g.append(poly([P((x0, y1, z0)), P((x1, y1, z0)), P((x1, y1, z1)), P((x0, y1, z1))],
                      rgbhex(base * 0.72), rgbhex(base * 0.55), edge))
    return g

def draw_cube(ox, oy, o, c, hl_cell, mode="voxels"):
    """mode: 'points' (raw cloud), 'voxels' (sparse: only active cells), 'dense' (every cell holds a vector)."""
    n = o.shape[0]
    u = S / n
    P = lambda p: proj(p, ox, oy, u)
    g = []
    wall = "#F6F7F9"
    g.append(poly([P((0, 0, 0)), P((n, 0, 0)), P((n, 0, n)), P((0, 0, n))], wall))
    g.append(poly([P((0, 0, 0)), P((0, n, 0)), P((0, n, n)), P((0, 0, n))], wall))
    g.append(poly([P((0, 0, 0)), P((n, 0, 0)), P((n, n, 0)), P((0, n, 0))], "#EEF0F3"))
    gw = 0.35 if n >= 32 else 0.6
    for i in range(1, n):
        g.append(line(P((i, 0, 0)), P((i, n, 0)), "#C9CED6", gw))
        g.append(line(P((0, i, 0)), P((n, i, 0)), "#C9CED6", gw))
        g.append(line(P((i, 0, 0)), P((i, 0, n)), "#D5D9DF", gw))
        g.append(line(P((0, 0, i)), P((n, 0, i)), "#D5D9DF", gw))
        g.append(line(P((0, i, 0)), P((0, i, n)), "#D5D9DF", gw))
        g.append(line(P((0, 0, i)), P((0, n, i)), "#D5D9DF", gw))
    for a, b in [((0, 0, 0), (n, 0, 0)), ((0, 0, 0), (0, n, 0)), ((0, 0, 0), (0, 0, n)),
                 ((n, 0, 0), (n, 0, n)), ((0, n, 0), (0, n, n)), ((0, 0, n), (n, 0, n)), ((0, 0, n), (0, n, n))]:
        g.append(line(P(a), P(b), "#9AA3AF", 1.0))
    if mode == "points":
        order = np.argsort(pts.sum(1), kind="stable")
        for i in order:
            px, py = P(pts[i])
            g.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.35" fill="{rgbhex(pcol[i])}"/>')
    else:
        pad_ = np.pad(o, ((0, 1), (0, 1), (0, 1)))
        cells = np.argwhere(np.ones_like(o) if mode == "dense" else o)
        cells = cells[np.argsort(cells.sum(1), kind="stable")]
        edge = 0.25 if n >= 32 else 0.7
        for x, y, z in cells:
            if o[x, y, z]:
                g += cube_faces(P, x, y, z, c[x, y, z], edge,
                                top=not pad_[x, y, z + 1], right=not pad_[x + 1, y, z], left=not pad_[x, y + 1, z])
            else:  # empty cell of the dense grid: holds the frame's shared "empty" vector
                g += cube_faces(P, x, y, z, hexrgb("#C3C8CF"), 0.6, s=0.38)
    for a, b in [((n, 0, 0), (n, n, 0)), ((0, n, 0), (n, n, 0)), ((n, n, 0), (n, n, n)),
                 ((n, 0, n), (n, n, n)), ((0, n, n), (n, n, n))]:
        g.append(line(P(a), P(b), "#9AA3AF", 1.0, op=0.8))
    x, y, z = hl_cell
    cb = [(x + i, y + j, z + k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    edges = [(a, b) for a in cb for b in cb if a < b and sum(abs(np.subtract(a, b))) == 1 and (x, y, z) not in (a, b)]
    for a, b in edges:
        g.append(line(P(a), P(b), "white", 4.2))
    for a, b in edges:
        g.append(line(P(a), P(b), ETH_BLUE, 2.0))
    return g

def div_color(v):
    v = float(np.clip(v, -1, 1))
    lo, mid, hi = hexrgb("#215CAF"), hexrgb("#F3F4F6"), hexrgb("#D1672A")
    return rgbhex(mid + (hi - mid) * v if v >= 0 else mid + (lo - mid) * (-v))

def pos_fill(v):
    return rgbhex(np.array([0.5 + 0.45 * float(np.clip(v, -1, 1))] * 3))

def rgb_fill(ch, v):
    e = np.zeros(3); e[ch] = 1.0
    return rgbhex(1 - (1 - e) * float(np.clip(v, 0, 1)))

def input_fills(vec6):
    return [pos_fill(v) for v in vec6[:3]] + [rgb_fill(i, v) for i, v in enumerate(vec6[3:6])]

GHOST = "ghost"

def draw_vector(xc, top, fills, frame):
    g = []
    x0 = xc - EW / 2
    for i, f in enumerate(fills):
        y = top + i * EH
        if f == GHOST:
            g.append(f'<rect x="{x0:.1f}" y="{y:.1f}" width="{EW}" height="{EH}" fill="#E5E7EB" stroke="white" stroke-width="0.6"/>')
        else:
            g.append(f'<rect x="{x0:.1f}" y="{y:.1f}" width="{EW}" height="{EH}" fill="{f}" stroke="white" stroke-width="0.6"/>')
    n = len(fills)
    g.append(f'<rect x="{x0:.1f}" y="{top:.1f}" width="{EW}" height="{n * EH:.1f}" fill="none" stroke="{frame}" stroke-width="1.3"/>')
    return g

def cross(xc, y0, y1):
    x0, x1 = xc - EW / 2, xc + EW / 2
    return [line((x0, y0), (x1, y1), MUTED, 1.0), line((x1, y0), (x0, y1), MUTED, 1.0)]

def bracket(x, y0, y1, label):
    return [f'<path d="M{x:.1f},{y0 + .6:.1f} h4 V{y1 - .6:.1f} h-4" fill="none" stroke="{MUTED}" stroke-width="1"/>',
            text(x + 8, (y0 + y1) / 2 + 3.5, label, 10, color=MUTED, anchor="start")]

def feat(seed, n, scale=0.9):
    return [div_color(v) for v in np.tanh(np.random.default_rng(seed).normal(0, scale, n))]

# ---- the vectors of the outlined cell, stage by stage
W_geo = np.random.default_rng(1).normal(0, 0.6, (16, 6))      # stem weight, geometry tower (no bias)
W_col = np.random.default_rng(2).normal(0, 0.8, (16, 3))      # stem weight, colour tower (no bias)
x_geo = np.r_[hl_vox[:3], hl_vox[3:] * 2 - 1]                 # network sees rgb in [-1, 1]
x_col = hl_vox[3:] * 2 - 1
stem_geo, stem_col = W_geo @ x_geo, W_col @ x_col
nz = lambda v: [div_color(a) for a in v / np.abs(v).max()]

geo_mean_raw = np.random.default_rng(9).normal(0, 1.2, 4)
col_mean_raw = np.r_[skip[3:] * 2 - 1, 0.15]                  # colour head starts as a copy of mean rgb
z_geo = geo_mean_raw / np.linalg.norm(geo_mean_raw)
z_col = col_mean_raw / np.linalg.norm(col_mean_raw)

stages = [
    # title, subtitle, level, cube mode, (geometry fills, colour fills), brackets
    ("Point cloud", "fused depth cameras", 0, "points", None, None),
    ("Voxelise", "mean of points per voxel", 0, "voxels", (input_fills(hl_vox), input_fills(hl_vox)[3:]), None),
    ("Stem", "1×1×1 conv, no bias", 0, "voxels", (nz(stem_geo), nz(stem_col)), None),
    ("Stage 1", "2 res blocks + stride 2", 1, "voxels", (feat(11, 16), feat(21, 16)), None),
    ("Stage 2", "2 res blocks + stride 2", 2, "voxels", (feat(12, 32), feat(22, 32)), None),
    ("Stage 3", "2 res blocks + stride 2", 3, "voxels", (feat(13, 64), feat(23, 64)), None),
    ("Densify + skip", "dense grid, + cell mean", 3, "dense",
     (feat(13, 64) + input_fills(skip), feat(23, 64) + input_fills(skip)[3:]), None),
    ("Heads", "1×1×1 MLP per cell", 3, "dense",
     ([div_color(np.tanh(v)) for v in geo_mean_raw] + [GHOST] * 4,
      [div_color(np.tanh(v)) for v in col_mean_raw] + [GHOST] * 4), None),
    ("Latent zₜ", "keep mean, ‖·‖ = 1 per half", 3, "dense", None, None),
]

W = LEFT * 2 + PANEL_W * len(stages)
H = VEC_TOP + 70 * EH + 86
add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.0f} {H:.0f}" width="{W:.0f}" height="{H:.0f}">')
add('<rect width="100%" height="100%" fill="white"/>')
add(text(LEFT, 34, "Sparse voxel encoder: the space stays the same, only cells and vectors change", 19, "bold", anchor="start"))

hx, hy, hz = hl
for k, (title, op, lvl, mode, vecs, _) in enumerate(stages):
    pcx = LEFT + PANEL_W * (k + 0.5)
    add(text(pcx, TOP + 4, title, 15, "bold"))
    add(text(pcx, TOP + 21, op, 11.5, color=MUTED))
    o, c = levels[lvl]
    n = o.shape[0]
    f = 2 ** lvl
    for s in draw_cube(pcx, CUBE_TOP + S, o, c, (hx // f, hy // f, hz // f), mode):
        add(s)
    if mode == "points":
        cap1, cap2 = f"{len(pts):,} points", "N × 6"
    elif mode == "dense":
        cap1, cap2 = f"{n} × {n} × {n} cells, all filled", f"cell edge × {f}"
    else:
        cap1, cap2 = f"{n} × {n} × {n} grid, {int(o.sum()):,} active", f"cell edge × {f}"
    add(text(pcx, CUBE_TOP + 2 * S + 26, cap1, 12.5, "bold"))
    add(text(pcx, CUBE_TOP + 2 * S + 43, cap2, 11.5, color=MUTED))

    gx_, cx_ = pcx - 34, pcx + 40
    if mode == "points":
        for j, xc in enumerate((pcx - 52, pcx - 22, pcx + 8)):
            for s in draw_vector(xc, VEC_TOP, input_fills(np.r_[hl_pts[j, :3], hl_pts[j, 3:]]), INK):
                add(s)
        add(text(pcx - 22, VEC_TOP - 12, "3 points · 6 each", 12.5, "bold", color=INK))
        for s in bracket(pcx + 8 + EW / 2 + 5, VEC_TOP, VEC_TOP + 3 * EH, "x̃ ỹ z̃"):
            add(s)
        for s in bracket(pcx + 8 + EW / 2 + 5, VEC_TOP + 3 * EH, VEC_TOP + 6 * EH, "R G B"):
            add(s)
    elif k == len(stages) - 1:
        xc = pcx - 10
        fills = [div_color(v) for v in z_geo] + [div_color(v) for v in z_col]
        for s in draw_vector(xc, VEC_TOP, fills[:4], ETH_BLUE) + draw_vector(xc, VEC_TOP + 4 * EH, fills[4:], TEAL):
            add(s)
        add(text(xc, VEC_TOP - 12, "8", 12.5, "bold", color=INK))
        for s in bracket(xc + EW / 2 + 5, VEC_TOP, VEC_TOP + 4 * EH, "geometry"):
            add(s)
        for s in bracket(xc + EW / 2 + 5, VEC_TOP + 4 * EH, VEC_TOP + 8 * EH, "colour"):
            add(s)
    else:
        gf, cf = vecs
        for s in draw_vector(gx_, VEC_TOP, gf, ETH_BLUE) + draw_vector(cx_, VEC_TOP, cf, TEAL):
            add(s)
        add(text(gx_, VEC_TOP - 12, str(len(gf)), 12.5, "bold", color=ETH_BLUE))
        add(text(cx_, VEC_TOP - 12, str(len(cf)), 12.5, "bold", color=TEAL))
        bx_g, bx_c = gx_ + EW / 2 + 5, cx_ + EW / 2 + 5
        if title == "Voxelise":
            for s in bracket(bx_g, VEC_TOP, VEC_TOP + 3 * EH, "x̃ ỹ z̃") + bracket(bx_g, VEC_TOP + 3 * EH, VEC_TOP + 6 * EH, "RGB"):
                add(s)
            for s in bracket(bx_c, VEC_TOP, VEC_TOP + 3 * EH, "RGB"):
                add(s)
        if title.startswith("Densify"):
            for s in bracket(bx_g, VEC_TOP + 64 * EH, VEC_TOP + 70 * EH, "skip") + bracket(bx_c, VEC_TOP + 64 * EH, VEC_TOP + 67 * EH, "skip"):
                add(s)
        if title == "Heads":
            for xc, bx in ((gx_, bx_g), (cx_, bx_c)):
                for s in bracket(bx, VEC_TOP, VEC_TOP + 4 * EH, "mean") + bracket(bx, VEC_TOP + 4 * EH, VEC_TOP + 8 * EH, "logvar") \
                        + cross(xc, VEC_TOP + 4 * EH, VEC_TOP + 8 * EH):
                    add(s)
    if k < len(stages) - 1:
        ax = LEFT + PANEL_W * (k + 1)
        ay = CUBE_TOP + S
        add(f'<path d="M{ax - 9:.1f},{ay - 8:.1f} L{ax + 3:.1f},{ay:.1f} L{ax - 9:.1f},{ay + 8:.1f}" '
            f'fill="none" stroke="{MUTED}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>')

# row label + tower legend
ly = VEC_TOP - 52
add(text(LEFT, ly, "Feature vector of the outlined cell", 12.5, "bold", color=INK, anchor="start"))
add(f'<rect x="{LEFT + 232:.1f}" y="{ly - 9:.1f}" width="11" height="11" fill="none" stroke="{ETH_BLUE}" stroke-width="1.6"/>')
add(text(LEFT + 249, ly, "geometry tower (reads xyz + rgb)", 12, color=ETH_BLUE, anchor="start"))
add(f'<rect x="{LEFT + 452:.1f}" y="{ly - 9:.1f}" width="11" height="11" fill="none" stroke="{TEAL}" stroke-width="1.6"/>')
add(text(LEFT + 469, ly, "colour tower (reads rgb only)", 12, color=TEAL, anchor="start"))

foot = H - 34
add(text(LEFT, foot, "Illustrative grid 32³ → 4³ (three stride-2 stages = factor 8 per axis; widths 16 / 32 / 64; latent 4 + 4). "
         "Real grids: cloth 512 × 256 × 512 → 64 × 32 × 64, part assembly 512 × 128 × 512 → 64 × 16 × 64.", 11, color=MUTED, anchor="start"))
add(text(LEFT, foot + 16, "Cell colours: mean input colour inside each overlapping 3³ stride-2 window, for display only; grey mini-cubes: empty cells, which all share one vector per frame. "
         "Vector entries after the input: blue &lt; 0 &lt; orange, illustrative.", 11, color=MUTED, anchor="start"))
add("</svg>")

with open(OUT, "w") as fh:
    fh.write("\n".join(out))
print("highlight", hl, "| active per level (k3 s2 p1):", [int(l[0].sum()) for l in levels],
      "| old 2x2x2 rule:", [int(o.sum()) for o in old], "| points", len(pts), "| size", W, H)
