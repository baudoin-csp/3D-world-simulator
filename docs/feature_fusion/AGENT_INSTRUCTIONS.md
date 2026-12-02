# Feature fusion: directions for the implementing agent

This file sets the direction, the constraints and what to check. How to change the code is yours to work out. Read
[`DESIGN.md`](DESIGN.md) and the scheme [`feature_fusion_scheme.png`](feature_fusion_scheme.png) first. For a
layer-by-layer description of the original encoder, see [`../encoder/`](../encoder/README.md).

## Goal

The repository root holds `jwang771/3d-world-simulator` at commit `e17a08a`: a sparse-convolutional 3D autoencoder whose
latent grid is advanced in time by a dynamics model. We want two things:
- the latent also carries per-point features from a pretrained point network (VINO or Utonia, dimension D, computed
  offline for every frame);
- the model can predict a D-dimensional feature vector per latent cell, both from an encoded frame and from frames the
  dynamics model predicts.

The work is done when four things hold:
1. A feature autoencoder trained on our dataset reconstructs geometry and colour as well as the same model without the
   feature branch.
2. It reconstructs the features clearly better than simple references.
3. A dynamics model trained on its latents predicts the feature channels better than repeating the last frame, without
   losing geometry accuracy.
4. Everything is measured and written up.

## Principles to keep

These are design decisions. Do not change them without saying why.

- **The new branch is optional.** With it switched off, the code, the checkpoints and the outputs are exactly upstream's.
- **The geometry and colour paths are not touched.** That covers the encoder towers, their heads and the existing
  decoder. The existing decoder reads only the geometry and colour channels.
- **The feature branch fuses nothing.** The feature head reads only the features, and the feature decoder reads only
  the feature channels. Nothing flows between the feature branch and the geometry and colour paths, in either direction;
  they share only the latent grid.
- **The features join at the latent cell, not at the input.** They already encode neighbourhood context; feeding them
  into the fine grid would cost a lot and dominate the 6 input channels.
- **D-dimensional data lives only at occupied cells.** Never build a dense grid with D channels.
- **One per-cell feature serves as input and target.** The per-cell mean of the unit-normalised point features, with
  the same cell binning as the encoder's cell skip, is both the branch's input and the decoder's target.
- **The latent has three groups, each of unit length:** geometry 4, colour 4, feature k. In the baseline, the dynamics
  model is the only place where the feature channels and the geometry and colour channels meet.
- **The feature loss is computed on centred features** (the dataset mean removed), with a cosine term and a scale term.
  Always report it against the references below, because raw cosines between foundation-model features are high even
  for unrelated points.
- **Every split is by episode.** Frames 1/15 s apart are near duplicates, so a frame-level split measures memorisation.

## Training data

We train everything on one setup: 170 DROID episodes of a Franka arm putting a cup into a bowl, 18,633 frames at 15 Hz
(about 20 minutes in total, about 110 frames per episode on average). It was recorded by AUTOLab with three RGB-D cameras,
two fixed and one on the wrist. VINO or Utonia features exist for every point of every frame.

The data is `droid_autolab_cup_in_bowl/` in the Hugging Face dataset
[`research-cvg/droid-3dws-autolab`](https://huggingface.co/datasets/research-cvg/droid-3dws-autolab) (private; it also
holds seven other AUTOLab setups we do not use). It is already in 3DWS's packed HDF5 format, built with upstream commit
`9152640`. It contains:
- RGB, depth, valid and filtered masks, cameras (including the moving wrist camera) and 14-D padded actions;
- stereo disparities for the depth and free-space losses;
- forward-kinematics robot labels and gripper supervision, 3D-fused SAM 3 object masks (cup, bowl), and unseen robot-arm
  surface points;
- in `configs/`, one workspace box shared by all setups (0.61 × 0.66 × 0.45 m) with a 64 × 64 × 32 latent grid.

What this means for the work:

- **Loader.** The data was packed by upstream `9152640`, whose episodes keep masks and labels in side folders. This
  repository reads self-contained episodes, so the data is converted once with `scripts/consolidate_droid.py` (a
  wrapper of upstream's `scripts/consolidate_packed.py` for the train/val layout); upstream's loader then reads it
  unchanged. The features come with their own point cloud per frame (`points/`), in the same world frame and box; the
  per-cell means are taken over those points, binned like the encoder's cell skip, not over the loader's points.
- **Task configuration.** Add a task for this setup in `tasks.py`, with the workspace box and grid of `configs/` and
  tactile off. They must match the `args` stored in the starting checkpoints below.
- **Splits.** Use the dataset's own split: 153 training and 17 validation episodes. It is the split of the starting
  checkpoints, so our numbers stay comparable with theirs. There is no separate test split; report on the 17 validation
  episodes and never tune on anything else.
- **Small data.** About 17,000 training frames is enough for an autoencoder but small for a dynamics model. Watch the
  train/validation gap, keep upstream's latent noise and history noise, and stop early on validation.
- **Time scale.** At 15 Hz, an 8-frame history is about 0.5 s and a 10-step rollout about 0.7 s. Report horizons in
  seconds as well as steps.

## Starting checkpoints (no features)

A colleague has trained an autoencoder and a dynamics model on this data, without features, in the Hugging Face repo
[`research-cvg/droid-3dws-checkpoints`](https://huggingface.co/research-cvg/droid-3dws-checkpoints) (private). The two to
use are:

- **Autoencoder: `ae_run_a/`.** The single-task reference on `droid_autolab_cup_in_bowl`, trained with all three
  cameras for 200 epochs × 500 iterations. It holds `run/checkpoints/best.pth`, `run/checkpoints/latest.pth`
  (epoch 199), `run/norm_params.npz` and `run/metrics.jsonl`.
- **Dynamics: `dyn_100pct/`.** Trained on `ae_run_a` latents of all 153 training episodes for 500 epochs × 500
  iterations, with history 8 and autoregressive steps 1 to 10. It holds `run/checkpoints/best.pth`,
  `run/checkpoints/latest.pth` (epoch 499) and `run/action_norm_params.npz`.

The other folders are not ours to use: `ae_pooled6/` was trained on six setups pooled, `ae_run_b/` holds one camera out,
and `dyn_50pct/` and `dyn_25pct/` are data-scaling runs on fewer episodes.

**These checkpoints come from a colleague, and we have not verified their quality.** Treat them as candidates until
step 1 of the training plan has checked them. Points to keep in mind:
- They were trained with upstream commit `9152640`, three commits before this repository's `e17a08a`, through a wrapper
  that is not in this repository (multi-dataset background banks, unseen robot-arm points, per-dataset balanced
  sampling).
- Their model card reports, on the 17 validation episodes: for the autoencoder, workspace PSNR 26.1 / 25.5 / 26.3 dB
  (ext1 / ext2 / wrist) and Chamfer 0.44 cm; for the dynamics model over full open-loop rollouts, 19.1 / 20.0 / 16.6 dB
  and Chamfer 0.58 cm. These are their numbers, not ours.
- The card's evaluations use `latest.pth`. It does not say which autoencoder file produced the latents that
  `dyn_100pct` was trained on.

## Experiment tracking

Log every run to Weights & Biases, project
[`bcoispeau-ethz/feature-3dws`](https://forge.coreweave.com/wandb/bcoispeau-ethz/feature-3dws), on the CoreWeave-hosted
W&B instance (not wandb.ai). Upstream logs only to `metrics.jsonl`; keep that file and add W&B next to it.
- **What to log:** the full configuration and git commit, each loss term, the learning rate, throughput and GPU memory,
  the evaluation metrics, and a few reconstructions or rollouts of fixed validation frames.
- **Naming:** name and tag runs by stage (reference check, control, feature autoencoder, dynamics, ablation), so that each
  comparison in this file is one W&B view.
- **Keys:** never put a key or token in the repository; log in through the environment.

## Training plan

**1. Check the starting checkpoints.**
- Load `ae_run_a` and `dyn_100pct` with this repository's code, with strict state-dict loading.
- Re-run their evaluation on the 17 validation episodes and compare with the model-card numbers. Look at reconstructions
  and rollouts.
- Find out which autoencoder file (`best.pth` or `latest.pth`) matches the latents `dyn_100pct` was trained on.
- If they load and the numbers hold, `ae_run_a` is the step-1 autoencoder: the reference, the starting point of step 3
  and the source of the control. `dyn_100pct` is the reference dynamics model. If not, stop and ask; the fallback is to
  train the reference autoencoder with this repository's code.

**2. Feature data.** Verify that the features line up with the points.
- Check that the counts match, and that neighbouring points have far more similar features than random pairs.
- Compute the per-cell means (on the fly from the feature files, or cached).
- Compute the dataset mean feature and a PCA of the centred cell features, to see how many dimensions the features
  really use.

**3. Feature autoencoder.**
- Add the branch, the feature decoder and the loss.
- Warm-start from step 1, with the new parts freshly initialised.
- Fine-tune everything, with a higher learning rate for the new parts.
- Run a control fine-tune from the same checkpoint with the branch off, so that the effect of extra training and the
  effect of the branch can be told apart.
- Set the feature loss weight from the logged loss terms, so that it is a fair but not dominant share of the total, and
  report the value.

**4. Export.** Encode every frame of every episode with the frozen feature autoencoder. This gives one latent sequence
per episode. If the reference dynamics model has to be retrained (step 5), export the step-1 autoencoder's latents too.

**5. Dynamics.**
- Train the dynamics model on the feature latents, with one loss weight per latent group, starting with a low weight
  for the feature group.
- Compare with `dyn_100pct`. If the training code or recipe differs from the one it was trained with, also retrain the
  reference on the step-1 latents with exactly the feature model's recipe, so that the comparison is fair.

**6. Ablations,** once the main path works: k ∈ {4, 8, 16}; with or without the scale term; predicting features at
the finer decoder level.

## What must stay true (test these)

- With the branch off, an upstream-style checkpoint loads strictly and gives identical outputs.
- Right after the warm start, the geometry and colour latent channels and every output of the existing decoder are
  identical to the autoencoder from step 1.
- The feature loss sends no gradient into the geometry and colour encoders.
- Every latent group has unit length.
- The per-cell means equal the encoder's own per-cell averaging on the same points.

## How to analyse the results

Answer these questions on the 17 validation episodes, always on one fixed list of frames, and log every number to W&B.

1. **Does the branch cost anything?** Nothing is shared, so it should not; check it anyway against the control.
   Compare occupancy precision, recall and F1, colour error, cup/bowl and gripper IoU, and rendering quality if those
   losses run.
2. **How much of the features survives the bottleneck?** Report the centred cosine per cell against three references:
   - predicting the dataset mean;
   - the best linear compression to k dimensions (PCA);
   - the ceiling given by how well a single per-cell vector represents the points inside the cell.

   Break the results down by cup, bowl, gripper and the rest, and by number of points per cell.
3. **Do the reconstructed features keep their meaning?** Train a simple probe that classifies cells as cup, bowl, gripper
   or background. Train it on true features, on reconstructed features and on the geometry and colour latent alone, and
   compare.
4. **Is the feature latent stable over time?** Compare its frame-to-frame change with the frame-to-frame change of the
   features themselves.
5. **Does the dynamics model predict the features?** Over the rollout horizon, report:
   - the latent error per group;
   - geometry accuracy, against the reference dynamics model;
   - feature cosine on cells that move (the cup) and on static cells, against repeating the last frame.
6. **Which k is enough?** Plot the answers to 1 and 2 against k.

Also report the training cost (time per iteration and GPU memory), with and without the branch.

## Numbers worth keeping in mind

- **Latent:** 8 + k channels per cell; k = 8 to start.
- **Size:** the new modules add about 0.5M parameters, mostly in the feature decoder, next to the encoder's 1.33M.
- **Dynamics:** the first block of the dynamics model grows from T·17 to T·(17 + k) input channels, where T is history
  plus one; the rest is unchanged.

## When to stop and ask

Stop and ask in any of these cases:
- the features cannot be shown to line up with the points;
- the dataset lacks something this plan relies on (actions, camera calibration or images for rendering, masks);
- the starting checkpoints do not load, or fall clearly short of their model card, in step 1;
- the branch makes geometry or colour clearly worse than the control and no fix within these principles helps.

Report decisions as you make them, with a short reason: in particular which checkpoint files you started from, the
loss weights, k and the history length.

## Reporting

Keep everything in `docs/feature_fusion/results/RESULTS.md`:
- the commands and seeds, with the W&B run of each result;
- the data and split decisions;
- the answers to the analysis questions, with tables and figures;
- what failed and what remains open.
