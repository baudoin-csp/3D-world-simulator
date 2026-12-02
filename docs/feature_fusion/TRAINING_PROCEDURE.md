# Training procedure

VINO at zoom 7 first; Utonia later with the same stages. The trained autoencoder (`ae_run_a`) and dynamics model
(`dyn_100pct`) stay frozen: only the feature branch, the feature decoder and a separate feature dynamics model are
trained. Every stage has a Slurm template in [`jobs/euler/`](../../jobs/euler/) (account `ls_polle`, at most 2 GPUs at a
time) and logs to W&B project `bcoispeau-ethz/feature-3dws`.

| Stage | What | Job | Resources | Gate before going on |
|---|---|---|---|---|
| 0 | Python env (`$HOME/venvs/feature3dws`), repository in `$HOME/feature-3dws` | `00_setup.sh` | login node | imports work |
| 1a | Download features (points + `vino/zoom_7`, 115 GB) and the two checkpoints | `01_download` | CPU | — |
| 1b | Convert the 3DWS data for this code base | `02_consolidate` | CPU | 153/17 episodes, every array verified |
| 2 | Feature statistics and alignment | `03_feature_stats` | CPU | see below |
| 3 | Check the colleague's checkpoints | `04_reference_check` | 1 A100 | see below |
| 4 | Train the feature branch on the frozen autoencoder | `05_train_feature_ae` | 1 RTX 4090 | — |
| 5 | Export latents (train and val) | `06_export` | 1 RTX 4090 | — |
| 6 | Train the feature dynamics model next to the frozen `dyn_100pct` | `07_train_feature_dynamics` | 1 A100 | — |
| 7 | Evaluate (questions 1–5) | `08_eval` | 1 A100 | — |
| 8 | Ablations (k = 4, 16; β = 0), then Utonia | as above | as needed | — |

## Stages

**1. Data.** `01_download` fetches `points/` and `vino/zoom_7/` of the feature dataset and `ae_run_a/`, `dyn_100pct/`
of the checkpoints. `02_consolidate` writes self-contained episodes and verifies every array against the source.
`$SCRATCH` deletes files after 15 days: the source data there dates from 25 November.

**2. Feature statistics** (`03_feature_stats`). Writes μ (the file the feature runs need), the PCA spectrum and the
reference scores (mean baseline, linear oracle per k, one-vector-per-cell ceiling), and checks the data. Go on only if
the files have no integrity errors, each episode has the same number of frames in both datasets (or an explained
difference), the best frame offset is 0 by cell IoU and by Chamfer distance, and nearby points from different patches
are far more similar than random pairs. Otherwise stop and decide together.

**3. Reference check** (`04_reference_check`). Loads `ae_run_a` (`latest.pth`, `best.pth`) and `dyn_100pct` strictly
with this code, scores both autoencoder files on the fixed validation frames, exports their validation latents and
rolls `dyn_100pct` out on each. The file on whose latents `dyn_100pct` does clearly better is the one it was trained on,
and becomes the frozen base. Go on if both load and the numbers are close to the model card (PSNR 26.1 / 25.5 /
26.3 dB, Chamfer 0.44 cm; our PSNR definition may differ a little). This job also builds gsplat's CUDA code once.

**4. Feature autoencoder** (`train_feature_ae.py`). Branch and feature decoder only, on the feature loss, with the latent
noise of upstream's training; the rest is the frozen base. 40 epochs × 1,000 steps of 8 frames, AdamW 5 · 10⁻⁴ with
1 warm-up epoch and a cosine to 2 · 10⁻⁵, β = 1, k = 8. A step needs no point cloud, sparse convolution or rendering,
so it is cheap. Validation on every 5th frame of the 17 validation episodes; `best.pth` by validation loss. The script
checks after every epoch that no frozen tensor moved.

**5. Export** (`06_export`): latents of every train and val episode with the feature checkpoint. Their geometry and
colour channels are those of the frozen base.

**6. Feature dynamics** (`train_feature_dynamics.py`). `dyn_100pct` stays frozen and predicts geometry and colour. The
feature model (same architecture, 16 channels, started from `dyn_100pct` widened) reads the history, the actions and the
next geometry and colour from `dyn_100pct`, and predicts the feature channels. Both are rolled out together during
training. 150 epochs × 500 iterations, history 8, autoregressive steps rising 1 → 10 over the first 50 epochs, learning
rate 8 · 10⁻⁵, objects weighted 20 (upstream's settings).

**7. Evaluation** (`08_eval`): `eval_feature_ae.py` on the reference and the feature model (feature fidelity against
the mean baseline, the linear oracle at k = 8 and the ceiling; probe; temporal stability; geometry and colour identical
by construction), then `eval_feature_dynamics.py` on the reference rollout and the joint rollout over 10 steps
(0.67 s): latent error per group, feature cosine on moving and static cells against repeating the last frame.

**8. Ablations,** once 4–7 work: k = 4 and 16 (stages 4–7 with `K=4`, `K=16`), β = 0. Then Utonia: stages 1–2 for its
features (D = 1,224), then 4–7.

## Submitting

```bash
cd ~/feature-3dws && git pull
D1=$(sbatch --parsable jobs/euler/01_download.sbatch)
D2=$(sbatch --parsable jobs/euler/02_consolidate.sbatch)
sbatch --dependency=afterok:$D1:$D2 jobs/euler/03_feature_stats.sbatch
sbatch --dependency=afterok:$D1:$D2 jobs/euler/04_reference_check.sbatch
# after reviewing stages 2 and 3:
sbatch --export=ALL,NAME=vino7_k8,K=8,INIT=<step-1 file> jobs/euler/05_train_feature_ae.sbatch
sbatch --export=ALL,NAME=vino7_k8 jobs/euler/06_export.sbatch
sbatch --export=ALL,NAME=fdyn_vino7_k8,LATENTS=vino7_k8 jobs/euler/07_train_feature_dynamics.sbatch
sbatch --export=ALL,FEATRUN=vino7_k8 jobs/euler/08_eval.sbatch
```

A job that hits its time limit continues with `RESUME=1` and the same `NAME`.
