# Feature fusion

Adds precomputed per-point features fᵢ ∈ ℝᴰ (D: the feature dimension of VINO or Utonia) to the autoencoder (a third
latent group of k channels, a feature decoder predicting a D-dimensional vector per latent cell) and to the dynamics model (8 + k latent channels).

| File | What it is |
|---|---|
| [`DESIGN.md`](DESIGN.md) | The design: what is added, where it joins the original model, and why |
| [`AGENT_INSTRUCTIONS.md`](AGENT_INSTRUCTIONS.md) | Directions for the implementing agent: principles, training data (DROID cup-in-bowl), training plan, what to test and how to analyse results |
| [`feature_fusion_scheme.png`](feature_fusion_scheme.png) | The architecture of the no-fusion baseline: grey = existing, orange = new |
| [`make_feature_fusion_scheme.py`](make_feature_fusion_scheme.py) | Draws the scheme (`python make_feature_fusion_scheme.py out.png`) |

The model is a no-fusion baseline: the feature branch shares only the latent grid with the geometry and colour paths.

Status: design only. No model code has been changed yet; the code at the repository root is upstream `e17a08a`.
