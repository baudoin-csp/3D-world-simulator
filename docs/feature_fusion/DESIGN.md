# Feature fusion (Option B): design

Goal: add per-point features fᵢ ∈ ℝᴰ to the autoencoder, so that the latent carries them and the model can predict a
**D-dimensional feature vector per latent cell**. D is the feature dimension of VINO or Utonia, which are run offline
for every frame of every episode. The geometry and colour paths stay exactly as they are, and the dynamics model learns
to predict the new channels.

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
groups (4, 4, k), each scaled to unit length. The training noise covers the new channels automatically. Both encodings
of a step use the same per-cell features and the feature branch reads nothing else, so in this baseline the feature
channels are identical in the two encodings. The half-subsample consistency loss is therefore taken over the geometry
and colour channels only: averaged over all 8 + k channels, the zeros of the feature channels would lower its weight.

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

## Dynamics model (panel b)

- **Channel count.** C becomes 8 + k. `train_dynamics.py` already reads C from the latent files, but `WorldModel`
  hardcodes `latent_channels=8` (and `action_dim=14`). With 8 history frames plus 1 future slot, the first block takes
  9 · (C + 9) input channels instead of 153. Nothing else in the network changes.
- **Where the groups meet.** The dynamics model reads and predicts all groups together, so in the baseline it is the only
  place where the feature channels and the geometry and colour channels interact.
- **Loss weights.** `weighted_mse` weights every channel equally, so the feature group would take k/(8 + k) of the loss.
  Add one weight per group, starting with a low feature weight.
- **Latents.** Re-export the latents with the per-cell features and the three-group normalisation. The file format is
  already channel-agnostic. Every direct call to the existing decoder must slice `z[:, :8]`.
- **Reading features out of a rollout.** Run the feature decoder on predicted latents at cells the geometry decoder
  predicts as occupied.
