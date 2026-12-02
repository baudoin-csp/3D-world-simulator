# Feature fusion (Option B): design

Goal: add per-point features fᵢ ∈ ℝᴰ to the autoencoder, so that the latent carries them and the model can predict a
**D-dimensional feature vector per latent cell**. D is the feature dimension of VINO or Utonia, which are run offline
for every frame of every episode. The trained autoencoder and dynamics model stay exactly as they are, frozen: only the
new feature branch and feature decoder are trained, and a separate feature dynamics model learns to predict the new
channels.

![Feature fusion scheme](feature_fusion_scheme.png)

Grey boxes are the current model (upstream `jwang771/3d-world-simulator` at `e17a08a`); orange boxes are new. The figure is
drawn by [`make_feature_fusion_scheme.py`](make_feature_fusion_scheme.py). The training plan, the dataset and what to
check are in [`AGENT_INSTRUCTIONS.md`](AGENT_INSTRUCTIONS.md).

The idea is to add a third branch next to the geometry and colour towers. It gets its own channel group in the latent
and has its own decoder and target. **The model is a no-fusion baseline:** the feature branch shares only the latent grid
with the geometry and colour paths. No geometry or colour information flows into it, and none of it flows out. When the
branch is added to a trained autoencoder, everything that already works stays identical.

## Encoder (top half of panel a)

- **Per-cell mean.** Each fᵢ is scaled to unit length, then averaged per latent cell with exactly the binning of the
  existing cell skip (`SpconvEncoder._bottleneck_feat_grid`), over the feature dataset's own points of the frame. The
  means are computed when a frame is loaded, from the (cell, patch) pairs of its points (`datasets/point_features.py`),
  so no second copy of the features is stored. The per-cell means are both the branch's input and the decoder's
  target.
- **Input projection (learned).** A linear map D → 64 is applied to the occupied cells only. The result is scattered
  into the dense latent grid, with zeros in empty cells. It is trained end to end, and the D channels are never put on
  the full grid.
- **Feature head.** It reads the projection (64) only. It mirrors the existing geometry head: 1³ convolutions with
  GroupNorm and SiLU, 64 → 64 → 64 → k. It sees nothing from the geometry or colour towers.
- **k.** Default k = 8; sweep 4, 8 and 16, and compare with the PCA spectrum of the per-cell features.

## Latent

z = [geometry 4 | colour 4 | feature k]: 8 + k channels per latent cell. `normalize_latent` is generalised to three
groups (4, 4, k), each scaled to unit length. The geometry and colour channels are those of the trained, frozen
autoencoder.

## Training (panel a)

Only the feature branch and the feature decoder are trained, on the feature loss alone, with the latent noise of
upstream's training on the feature channels (`scripts/train_feature_ae.py`). Everything else is loaded from the trained
autoencoder and frozen, so the geometry and colour channels and every output of the existing decoder stay exactly as
they were. Since the branch reads only per-cell features and the feature decoder only the feature channels, a training
step needs no point cloud, no sparse convolution and no rendering. (`scripts/train_vae.py --feat-k` can also train the
whole model with the branch; then the half-subsample consistency loss stays on the geometry and colour channels, whose
weight the identical feature channels would otherwise dilute.)

## Decoder and losses (bottom half of panel a)

- **Existing decoder: unchanged.** It reads the geometry and colour channels only, `z[:, :8]`.
- **Feature decoder (new).** It reads the k feature channels only. Two 3³ convolutions on the dense latent grid
  (k → 64 → 128) give each cell context from its neighbours' feature channels; an MLP 128 → 256 → D then runs at
  occupied cells only, giving ĝ.
- **Feature target and loss.**
  - t = the per-cell mean, scaled to unit length; μ = mean of t over training cells; g = t − μ.
  - L_feat = mean over cells with points of (1 − cos(ĝ, g)) + β‖ĝ − g‖².
  - Centring removes the component that all foundation-model features share, which otherwise makes raw cosines look high
    even for unrelated points. β fixes the scale, so the reconstructed feature is t̂ = normalise(ĝ + μ).
- **Why the groups stay separate.** The feature branch and the geometry and colour paths have no connection in either
  direction, so the feature loss sends no gradient into the geometry and colour encoders, and the existing decoder never
  reads the feature channels.
- **Size.** About 0.5M new parameters, most of them in the feature decoder, next to the encoder's 1.33M.

## Dynamics (panel b)

- **Geometry and colour: the trained model, frozen.** The autoencoder's geometry and colour paths are frozen, so its
  latents keep exactly the geometry and colour channels the trained dynamics model (`dyn_100pct`) was trained on. It
  keeps predicting them, unchanged.
- **Features: a separate feature dynamics model.** Same architecture (`CoarseDynamics3D`, 8 + k channels), started
  from `dyn_100pct` widened to 8 + k channels. Per step it reads the history of all 8 + k channels, the actions, and in
  the future slot the geometry and colour that the frozen model predicts for the next frame (noise in the feature
  channels). Its loss is upstream's weighted MSE on the feature channels only. Training rolls both models out
  autoregressively, as at test time (`scripts/train_feature_dynamics.py`).
- **Where the groups meet.** The feature dynamics model is the only place where the feature channels and the geometry
  and colour channels interact; nothing flows back into geometry.
- **Latents.** Re-export the latents with the per-cell features and the three-group normalisation. The file format is
  already channel-agnostic. Every direct call to the existing decoder must slice `z[:, :8]`.
- **Reading features out of a rollout.** Run the feature decoder on predicted latents at cells the geometry decoder
  predicts as occupied.
