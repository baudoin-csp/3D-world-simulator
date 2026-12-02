# Feature fusion

Adds precomputed per-point features fᵢ ∈ ℝᴰ (D: the feature dimension of VINO or Utonia) to the autoencoder (a third
latent group of k channels, a feature decoder predicting a D-dimensional vector per latent cell) and to the dynamics model (8 + k latent channels).

| File | What it is |
|---|---|
| [`DESIGN.md`](DESIGN.md) | The design: what is added, where it joins the original model, and why |
| [`AGENT_INSTRUCTIONS.md`](AGENT_INSTRUCTIONS.md) | Directions for the implementing agent: principles, training data (DROID cup-in-bowl), training plan, what to test and how to analyse results |
| [`IMPLEMENTATION.md`](IMPLEMENTATION.md) | What was implemented, where, the decisions taken, and the tests |
| [`TRAINING_PROCEDURE.md`](TRAINING_PROCEDURE.md) | The proposed training and evaluation stages on Euler (VINO first, then Utonia) |
| [`feature_fusion_scheme.png`](feature_fusion_scheme.png) | The architecture of the no-fusion baseline: grey = existing, orange = new |
| [`make_feature_fusion_scheme.py`](make_feature_fusion_scheme.py) | Draws the scheme (`python make_feature_fusion_scheme.py out.png`) |

The model is a no-fusion baseline: the feature branch shares only the latent grid with the geometry and colour paths.

Status: implemented on branch `feature-branch` (model, data, training, export, evaluation, tests, Slurm templates in `jobs/euler/`). Not trained yet: see [`TRAINING_PROCEDURE.md`](TRAINING_PROCEDURE.md).
