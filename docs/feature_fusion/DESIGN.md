# Feature prediction baseline (Option B): design

**Goal of this experiment (no-fusion baseline).** Test whether we can carry offline per-point features $f_i \in \mathbb{R}^D$ (from VINO or Utonia) in the 3D latent grid and predict them forward in time:

1. **Compression (Stage 1 — autoencoder):** compress the $D$-dimensional per-voxel features into $k$ latent channels (default $k = 8$) and decode them back accurately for single frames.
2. **Forecasting (Stage 2 — dynamics):** given an 8-frame history, robot actions, and the next frame's geometry and colour predicted by the frozen dynamics model (`dyn_100pct`), roll out the $k$ feature channels autoregressively (10 feedback steps producing $H = 11$ frames / 0.73 s at 15 Hz; 10 steps = 0.67 s) and beat simply copying the last observed frame—especially on moving voxels (cup, gripper), rather than only preserving static background.

To isolate these two questions cleanly, we add a feature branch and feature decoder to the trained autoencoder (panel a) and a separate dynamics model for the new channels (panel b), while keeping the existing geometry/colour autoencoder and dynamics model completely frozen. Nothing flows from the feature channels back into geometry or colour, so the existing geometry and RGB simulator stays untouched by construction.

**Longer-term goal (true feature fusion).** Ultimately, we want to fuse VINO/Utonia features *into* the world model to improve its 3D physics and generalisation—using semantic features to help predict object motion and interactions better. This no-fusion baseline establishes that semantic features can be compressed and rolled out reliably first, and serves as the reference point before feeding features back into geometry and colour.

![Feature fusion scheme](feature_fusion_scheme.png)

Orange boxes are new; grey boxes are the existing model (`jwang771/3d-world-simulator` at `e17a08a`). The figure is drawn
by [`make_feature_fusion_scheme.py`](make_feature_fusion_scheme.py).

## Autoencoder (panel a)

A cell is *occupied* if it contains at least one point.

### Feature branch

- **Per-cell mean and centring.** Each $f_i$ is scaled to unit length (divided by its norm, $f_i / \lVert f_i \rVert$,
  which keeps only its direction). The vectors of all points in a cell are averaged into one vector $m_c$, re-normalised
  to its direction $t_c = m_c / \lVert m_c \rVert$, and centred by subtracting the fixed training mean $\mu$ (defined
  below), giving $g_c = t_c - \mu$. This centred vector $g_c$ is both the input of the branch and what the decoder learns
  to reconstruct.
- **Input projection.** A learned linear map $D \to 64$, applied to occupied cells only. The result is placed in the dense
  latent grid, with zeros in empty cells.
- **Feature head.** $1 \times 1 \times 1$ convolutions with GroupNorm and SiLU, $64 \to 64 \to 64 \to k$.
- **Empty cells.** All empty cells get the same constant unit vector, $(1, \dots, 1) / \sqrt{k}$, in every frame. Otherwise
  their code would drift from frame to frame, and the dynamics model would have to predict that drift.
- **Output.** $k$ channels per latent cell, scaled to unit length and appended to the existing 8. Default $k = 8$.

### Feature decoder

It reads the $k$ feature channels only. Two $3 \times 3 \times 3$ convolutions on the dense latent grid
($k \to 64 \to 128$) give each cell context from its neighbours. An MLP $128 \to 256 \to D$ then runs at occupied cells
only and outputs $\hat{g}$, the prediction of the target $g$ below.

### Target and loss

For each occupied cell $c$, let $t_c = m_c / \lVert m_c \rVert$ be the direction of its mean feature.
Before training, we compute a single $D$-dimensional vector $\mu$ by averaging these directions over sampled training frames.
For the VINO run, we take 12 evenly spaced frames from each of the 153 training episodes, giving $153 \times 12 = 1{,}836$ frames.

Let $\mathcal{O}_f$ be the set of occupied cells in sampled frame $f$, and $t_{f,c}$ the direction for cell $c$ in that
frame. Counting the occupied cells in each frame and adding those counts gives $M$, the number of directions in the mean.

$$
M = \sum_{f=1}^{1{,}836} |\mathcal{O}_f| = 9{,}474{,}255,
\qquad
\mu = \frac{1}{M} \sum_{f=1}^{1{,}836} \sum_{c\in\mathcal{O}_f} t_{f,c}.
$$

Each occupied cell counts once in each frame where it appears, regardless of how many points it contains.
The decoder's target is $g_c = t_c - \mu$. Subtracting the shared mean focuses the loss on what distinguishes one
cell from another. [VINO feature statistics](https://huggingface.co/research-cvg/droid-3dws-checkpoints/blob/main/feature_ae_vino7_k8/feature_stats/vino7.json)

The loss is averaged over the $N$ occupied cells of the batch (with default $\beta = 1$):

$$
L_{\mathrm{feat}} = \frac{1}{N} \sum_{c=1}^{N} \left[ 1 - \cos(\hat{g}_c, g_c) + \beta \, \lVert \hat{g}_c - g_c \rVert^2 \right]
$$

The cosine term trains the direction of $\hat{g}_c$, and the squared error also trains its length. Both are needed to
recover the feature by adding $\mu$ back:

$$
\hat{t}_c = \frac{\hat{g}_c + \mu}{\lVert \hat{g}_c + \mu \rVert}
$$

### Training

Only the branch and the decoder are trained (about 0.5M parameters, most of them in the decoder), on $L_{\mathrm{feat}}$
alone. Small random noise is added to the feature channels before decoding, so that the decoder tolerates imperfect
latents, such as those predicted by the dynamics model. A training step needs only the per-cell features: no point
cloud, no sparse convolution and no rendering.

## Dynamics (panel b)

- **Geometry and colour.** Still predicted by the existing dynamics model, frozen.
- **Features.** Predicted by a separate feature dynamics model. It has the same architecture as the existing one, with
  $8 + k$ channels instead of 8. It starts from the existing model's weights; only the weights for the $k$ new channels
  start from scratch.
  - **Input.** The past latents (all $8 + k$ channels), the actions, and the next frame's geometry and colour as predicted
    by the frozen model. During training, each history frame is perturbed with Gaussian noise of random standard deviation
    in $[0, 0.4]$ for the feature model (while the frozen geometry/colour model reads clean history with conditioning
    $0.1$); at inference and validation, history is kept clean with conditioning set to $0.1$. Because `CoarseDynamics3D`
    takes a single scalar noise level per frame, the future slot passes conditioning $1.0$ even though its geometry and
    colour channels are clean predictions from `dyn_100pct` and only the $k$ unknown feature channels hold standard
    Gaussian noise $\mathcal{N}(0, 1)$.
  - **Loss.** Mean squared error on the feature channels only, with a higher weight on cells that contain objects.
    At rollout step $s$, let $\hat{z}^s$ be the predicted latent, $z^s$ the true one, and $o_x \in \{0, 1\}$ mark the
    latent cells $x$ that contain an object. Channels $8+1, \dots, 8+k$ are the feature channels:

    $$
    L_s = \frac{\sum_x w_x \sum_{j=1}^{k} \left( \hat{z}^s_{x,\,8+j} - z^s_{x,\,8+j} \right)^2}{k \sum_x w_x},
    \qquad w_x = 1 + (\alpha - 1)\, o_x
    $$

    The sums run over every cell of the latent grid, empty ones included, and over the batch; object cells count
    $\alpha = 20$ times as much as the others. The steps of a rollout are discounted:

    $$
    L_{\mathrm{dyn}} = \sum_{s=0}^{S} \gamma^s L_s, \qquad \gamma = 0.95
    $$

    where $S$ (`max_ar`) is the number of autoregressive feedback steps, raised during training from 1 to 10 (so the
    rollout predicts $S + 1$ frames, growing from 2 to 11).
  - **Training.** Both models are rolled out autoregressively: they predict frame 1, feed that prediction back into the
    history to predict frame 2, and so on. Predicted latents are detached before entering the next step's history
    (1-step truncated gradients, no backpropagation through time across rollout steps), and are not re-normalised to unit
    length. This teaches the feature model to cope with its own errors, as it must at test time.
- **Where the groups meet.** The feature dynamics model is the only place where the feature channels and the geometry
  and colour channels interact; nothing flows back into geometry.
- **Latents.** The feature dynamics model trains on latents saved to disk. The saved ones have only 8 channels, so every frame is
  encoded again with the extended autoencoder to save all $8 + k$. Each group (geometry 4, colour 4, feature $k$) is
  scaled to unit length separately. The existing decoder must be given the first 8 channels only, `z[:, :8]`.
- **Reading features out of a rollout.** At test time, run the feature decoder on predicted latents at cells the geometry
  decoder predicts as occupied (`WorldModel.decode_features`). During offline rollout evaluation, features are decoded at the ground-truth occupied cells of the actual frame so
  they can be compared directly against that frame's observed VINO features.
