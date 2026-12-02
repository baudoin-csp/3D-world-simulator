# Training procedure (proposal)

VINO at zoom 7 first; Utonia later with the same stages. **Status: proposal, nothing has run on Euler yet.** Every
stage has a Slurm template in [`jobs/euler/`](../../jobs/euler/) (account `ls_polle`, at most 2 GPUs at a time) and
logs to W&B project `bcoispeau-ethz/feature-3dws`.

| Stage | What | Resources | Gate before going on |
|---|---|---|---|
| 0 | Setup: repository in `$HOME`, Python env, W&B host and key, HF token | login node | imports work |
| 1 | Data: download features (points + `vino/zoom_7`, about 115 GB) and the two checkpoints; consolidate the 3DWS data | CPU jobs | 170 episodes, 153/17 split |
| 2 | Feature statistics and alignment | CPU job | see below |
| 3 | Check the colleague's checkpoints | 1 GPU | see below |
| 4 | Calibrate λ, measure speed and memory | 1 GPU, short | λ chosen |
| 5 | Fine-tune the control and the feature autoencoder | 2 GPUs in parallel | — |
| 6 | Evaluate the autoencoders (questions 1–4) | 1 GPU | no clear regression against the control |
| 7 | Export latents (control, feature model; train and val) | 1 GPU | — |
| 8 | Dynamics: control and feature model | 2 GPUs in parallel | — |
| 9 | Evaluate the dynamics models (question 5) | 1 GPU | — |
| 10 | Ablations: k ∈ {4, 16}, β = 0, feature weight of the dynamics loss; then Utonia | as needed | — |

## Stages

**1. Data.** `01_download.sbatch` fetches `points/` and `vino/zoom_7/` of the feature dataset and `ae_run_a/`,
`dyn_100pct/` of the checkpoints. `02_consolidate.sbatch` converts the 3DWS episodes for this code base and verifies
every array. `$SCRATCH` deletes files after 15 days, so the data is fetched close to use.

**2. Feature statistics** (`03_feature_stats.sbatch`). Writes μ (the file every feature run needs), the PCA spectrum
and the reference scores (mean baseline, linear oracle per k, one-vector-per-cell ceiling), and checks the data. Go on
only if: the files have no integrity errors; each episode has the same number of frames in both datasets (or a
difference that is explained); the best frame offset is 0 by cell IoU and by Chamfer distance; nearby points from
different patches are far more similar than random pairs. Otherwise stop and decide together.

**3. Reference check** (`04_reference_check.sbatch`). Loads `ae_run_a` (`latest.pth` and `best.pth`) and `dyn_100pct`
strictly with this code, scores both autoencoder files on the fixed validation frames, and rolls `dyn_100pct` out on the
latents of each. The file on whose latents `dyn_100pct` does clearly better is the one it was trained on. Go on if
both load and the numbers are close to the model card (PSNR 26.1 / 25.5 / 26.3 dB, Chamfer 0.44 cm; our PSNR
definition may differ a little). That file is the step-1 autoencoder: the starting point of every run below.

**4. λ calibration.** A 5-epoch feature run with λ = 1 (`05_train_ae.sbatch`, `EPOCHS=5`). From the logged terms,
set λ so that λ · L_feat is about 10–20 % of the core loss once the ramp is over. The same run gives iterations per
second and peak GPU memory, which set the time limits of stages 5 and 8.

**5. Autoencoders.** Two runs from the step-1 file, same seed and schedule, one per GPU:
- `control`: `--feat-k 0` (upstream model, extra training only);
- `vino7_k8`: `--feat-k 8`, VINO zoom 7, λ from stage 4, β = 1.

Schedule: 60 epochs × 500 iterations (30 % of the original 200 epochs), all three cameras from the start, no phase A/B
(the warm start already has a trained head and background), learning rate 5 · 10⁻⁵ with 2 warm-up epochs and a cosine
to 10⁻⁵, the new modules at 5 · 10⁻⁴, `--recipe full`. Validation every 5 epochs; `best.pth` is kept by validation
loss.

**6. Autoencoder evaluation** (`eval_feature_ae.py`, first half of `08_eval.sbatch`): reference, control and `vino7_k8`
on the same frames. Geometry and colour of `vino7_k8` must match the control; the feature scores are read against the
mean baseline, the linear oracle at k = 8 and the ceiling.

**7. Export** (`06_export.sbatch`): latents of every train and val episode for `control` and `vino7_k8`.

**8. Dynamics** (`07_train_dynamics.sbatch`), one per GPU, same recipe:
- `dyn_control`: control latents, starting from `dyn_100pct`;
- `dyn_vino7_k8`: feature latents, starting from `dyn_100pct` widened to 16 channels (`--init-expand`), feature group
  weight 0.3.

Schedule: 150 epochs × 500 iterations, history 8, autoregressive steps rising 1 → 10 over the first 50 epochs, learning
rate 8 · 10⁻⁵ (upstream's). The control run makes the comparison fair: both models see the same extra training.

**9. Dynamics evaluation** (`eval_feature_dynamics.py`, second half of `08_eval.sbatch`): `dyn_100pct` on the
reference latents, `dyn_control` and `dyn_vino7_k8`, over 10 steps (0.67 s).

**10. Ablations,** once 5–9 work: k = 4 and 16 (stages 5–9 with `K=4`, `K=16`), β = 0, feature weight 0.1 and 1 in
the dynamics loss. Then Utonia: stages 1–2 for its features (D = 1,224), then 4–9.

## Choices to confirm

1. **Starting autoencoder file:** whichever of `latest.pth` / `best.pth` stage 3 shows `dyn_100pct` was trained on
   (`latest.pth` if it cannot be told).
2. **Fine-tune instead of training from scratch,** for both autoencoders (60 epochs) and both dynamics models
   (150 epochs, widened warm start). Training everything from scratch would take about 3× the compute and would not
   reuse the checked checkpoints.
3. **λ** from a target share of 10–20 % of the core loss.
4. **Dynamics feature weight** 0.3 to start.
5. **One seed per run** at first; a second seed for the control and `vino7_k8` if their differences are small.

## Cost

The speeds on Euler are not known yet; stage 4 measures them. Per run: the autoencoder fine-tune is 30,000 iterations,
the dynamics fine-tune 75,000 iterations (each with up to 11 forward passes). Stages 5 and 8 each use the 2 GPUs
`ls_polle` allows, so the main path is about two autoencoder runs and two dynamics runs of wall time, plus the
evaluations. A job that hits its time limit continues with `RESUME=1`.
