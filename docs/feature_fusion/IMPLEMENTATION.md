# Feature branch: implementation notes

What was built for the no-fusion baseline of [`DESIGN.md`](DESIGN.md), where it lives, and the choices made along the
way. The training procedure is in [`TRAINING_PROCEDURE.md`](TRAINING_PROCEDURE.md).

## Decisions taken with the user

- **Code base:** stay on upstream `e17a08a`. The DROID data, packed by `9152640` with side folders, is converted once
  with `scripts/consolidate_droid.py` (upstream's per-episode conversion, for a train/val layout).
- **Features:** VINO first, zoom 7× (`vino/zoom_7`); Utonia later with the same code (`--feature-model utonia`).
- **Frozen base:** only the feature branch and the feature decoder are trained (`scripts/train_feature_ae.py`); the
  trained autoencoder is loaded and frozen. No control run is needed.
- **Dynamics:** `dyn_100pct` stays frozen for geometry and colour; a separate feature dynamics model predicts the feature
  channels (`scripts/train_feature_dynamics.py`).
- **Alignment:** the per-cell means use the feature dataset's own points (`points/episode_NNN.h5`), binned into latent
  cells, not the points the 3DWS loader lifts from depth. Both clouds are in the same world frame and box;
  `scripts/feature_stats.py --check-alignment` measures how well they agree.

## Data path

`research-cvg/droid-cup-in-bowl-point-features` holds, per episode, the points of every frame and one D-dimensional vector
per patch (`feat`, `point_patch`, offsets). `datasets/point_features.py`:

- `cell_index` bins points into latent cells with the float32 arithmetic of `SpconvEncoder._bottleneck_feat_grid`, so a
  point on a cell boundary lands where the encoder would put it.
- `cell_means` averages the unit-normalised patch vectors over the points of each cell, through the (cell, patch) pairs
  of the frame. It takes about 0.05 s per frame, so the means are computed when a frame is loaded and nothing is cached
  on disk.
- `PointFeatures.frame(ep, t)` gives `(cell_idx, cell_feat, count)` for frame t of episode ep, matched by episode id and
  frame index. `WithFeatureCells` wraps the upstream dataset and adds `feat_cell_idx`, `feat_cell` to each sample.

## Model

| File | Change |
|---|---|
| `models/feature_branch.py` (new) | `FeatureEncoderBranch` (Linear D → 64 at occupied cells, scatter, 1³ convs 64 → 64 → 64 → k), `FeatureDecoder` (3³ convs k → 64 → 128, MLP 128 → 256 → D at occupied cells), `centred_target`, `feature_loss` |
| `models/occupancy_vae.py` | `feature_dim`, `feature_k`, `feature_proj` arguments; with k > 0: the branch, the feature decoder and the `feat_mu` buffer. `encode(..., feat_cells)` returns 8 + k channels; `decode` reads `z[:, :8]`; `decode_features` reads `z[:, 8:]` |
| `models/build.py` | `make_vae(..., feat=None)`, `load_vae` reads `args["feat"]`, `normalize_latent(..., feat=0)` with three groups |
| `models/world_model.py` | dynamics channel count and action size from the checkpoint; `decode_cells` slices the 8 channels; `decode_features` |
| `tasks.py` | task `droid_cup_bowl` (box and 64 × 64 × 32 grid of the dataset config, wrist camera 2, tactile off) |

With `feat=None` (or `--feat-k 0`) the model is upstream's: same state dict, same outputs (tested against upstream's own
files).

## Training and export

- `scripts/train_feature_ae.py`: trains the branch and the feature decoder alone on top of a frozen autoencoder
  (`--init-from`). A step reads cell features only: branch → unit length + latent noise → feature decoder → loss. The
  checkpoint is a full autoencoder checkpoint (frozen weights, head and background of the starting model, plus the
  branch); the script checks after each epoch that no frozen tensor moved.
- `scripts/train_feature_dynamics.py`: the feature dynamics model (8 + k channels, started from `dyn_100pct` widened)
  next to the frozen `dyn_100pct`. Its future slot holds the geometry and colour `dyn_100pct` predicts for the next
  frame; its loss covers the feature channels only; both models are rolled out together in training, validation and
  `eval_feature_dynamics.py` (`joint_predict`).
- `scripts/train_vae.py` (for training the whole model with the branch, not used in the plan): `--init-from` warm start (strict except for the new modules; the head and background bank are
  loaded too; the normalisation of the checkpoint is kept), a separate learning rate for the new modules (`--lr-new`),
  the feature loss with a linear ramp of λ over `--feat-ramp-epochs`, per-term loss logging, W&B.
- `scripts/export_latents.py`: encodes with the feature cells; latent files carry `latent_groups` (4, 4, k).
- `scripts/train_dynamics.py` (not used in the plan): `--group-weights` (one loss weight per group; all ones is upstream's loss),
  validation MSE per group, `--init-expand` (start from an 8-channel dynamics model: its weights go to the geometry and
  colour channels, the feature channels start fresh), W&B.
- `wandb_run.py`: optional W&B logging; host and key from the environment only.

Choices made in the code, beyond the design:

- **Consistency loss on 8 channels** (`train_vae.py` only). The feature channels are identical in the two encodings of a step (same feature
  cells). Averaged over 8 + k channels their zeros would cut this term's weight by (8 + k)/8, so it is computed on the
  geometry and colour channels only, exactly as upstream computes it.
- **Empty cells.** The feature group of an empty cell is the head's output for a zero input: one constant unit vector.
  (Upstream's colour group is zero there.)
- **Loss terms in upstream's order,** so that with the branch off the loss is bit for bit upstream's.
- **`--feat-max-cells`** (60,000) caps the cells per step in the feature loss; a frame has about 5,000.
- **Feature dynamics actions** use `dyn_100pct`'s action normalisation, so both models see the same inputs.
- **Environment on Euler:** upstream's versions (torch 2.11 cu128, spconv-cu126 2.3.8, gsplat 1.5.3 built with
  `cuda/12.8.0`) in `$HOME/venvs/feature3dws`. Jobs ask for A100 or RTX 4090 GPUs: the spconv wheels have no kernels
  for the Blackwell cards (`rtx_pro_*`).

## Data preparation, checks and evaluation

| Script | Purpose |
|---|---|
| `scripts/consolidate_droid.py` | Self-contained episodes for this code base from the downloaded data; writes `packed/`, `train/`, `val/`, `splits.json` |
| `scripts/feature_stats.py` | μ over training cells (the `--feature-stats` file), PCA spectrum, mean baseline, linear oracle, one-vector-per-cell ceiling, file integrity, neighbour vs random similarity, alignment with the 3DWS episodes (frame counts, DROID names, cell IoU and Chamfer at frame offsets) |
| `scripts/eval_feature_ae.py` | Questions 1–4 and 6 of the instructions on one fixed list of validation frames, for any set of checkpoints |
| `scripts/eval_feature_dynamics.py` | Question 5: open-loop rollouts, per-group latent error, occupancy F1, feature cosine on moving and static cells, against repeating the last frame |
| `jobs/euler/` | Slurm templates for every stage (account `ls_polle`), and `env.sh` with the folder layout |

## Tests

`pytest -q tests/test_feature_branch.py` (CPU, about 1.5 minutes; one GPU-only test is skipped on CPU):

- with the branch off, the model built from upstream's own files has the same state dict, loads ours strictly and gives
  identical latents and decoder outputs;
- right after the warm start, the geometry and colour channels and every decoder output are identical;
- the feature channels never reach the existing decoder;
- the feature loss has zero gradient on the geometry and colour channels, and none reaches the existing decoder (full
  backward on GPU);
- every group has unit length at occupied cells;
- `cell_index` and `cell_means` equal the encoder's own binning and per-cell averaging;
- checkpoints round-trip through `load_vae`;
- a dynamics model widened with `--init-expand` predicts the old channels exactly as before; group weights of one give
  upstream's loss.

spconv's multi-threaded CPU convolution is not deterministic (the same input gives outputs differing by up to about 1),
so the tests run on one thread.

## Known limits

- The evaluation's PSNR is taken over each camera's valid mask. The model card's "workspace PSNR" may be defined
  differently, so the check against the card is approximate; every comparison between our runs uses one definition.
- Upstream's `export_latents.py` encodes every lifted point (no statistical outlier filter, no box crop), while training
  crops to the box and filters. This is kept as upstream has it, for all runs alike.
