# Feature Fusion Experiments (`experiments/feature_fusion/`)

Structured, config-driven Stage-1 (Feature Autoencoder) and Stage-2 (Dynamics) experiment suite for 3D World Simulator feature fusion, strictly isolated from any earlier runs.

## Repository Layout

```text
experiments/feature_fusion/
├── README.md
├── configs/
│   ├── defaults/
│   │   └── ae.yaml                              # All Stage-1 defaults (never hardcoded in Python)
│   ├── axes/
│   │   ├── tasks/
│   │   │   └── droid_cup_bowl.yaml              # Task, dataset subfolder, bounds, splits
│   │   ├── features/
│   │   │   └── vino_zoom7.yaml                  # feature_model=vino, zoom=7, dim=768, stats_relpath
│   │   └── fusion/
│   │       └── no_fusion.yaml                   # fusion=no_fusion, frozen_base=true, base_ae=ae_run_a
│   └── runs/
│       └── ae/
│           └── ae__no_fusion__droid_cup_bowl__vino_zoom7_k8__seed42.yaml
├── jobs/
│   ├── env.sh                                   # Cluster paths, modules, venv activation
│   ├── run_stats.sbatch                         # CPU job: feature_stats.py -> upload_hf.py
│   └── run_ae.sbatch                            # GPU job: train_ae.py -> export_latents.py -> upload_hf.py
└── scripts/
    ├── config_utils.py                          # Recursive `extends:` loader, overrides, naming, provenance, CLI
    ├── feature_stats.py                         # Train-only stats.npz + alignment checks
    ├── pca_eval.py                              # Matched PCA k=1..128 evaluator on val frames
    ├── train_ae.py                              # Stage-1 AE training + PCA eval + plots
    ├── wandb_utils.py                           # define_metric + Workspace View helper
    ├── plot_ae.py                               # Overview & pca_vs_ae matplotlib figures
    └── upload_hf.py                             # Structured upload to HF Hub
```

## Run Naming Convention

```text
<stage>__<fusion>__<task>__<feature_model>_zoom<feature_zoom>_k<feat_k>[__<ablations>]__seed<seed>
```

- **Baseline AE run:** `ae__no_fusion__droid_cup_bowl__vino_zoom7_k8__seed42`
- **Ablation example:** `ae__no_fusion__droid_cup_bowl__vino_zoom7_k8__noise0.10__seed42`

### Core Axes (always in run name & W&B tags)

| Axis | Values |
|---|---|
| `stage` | `ae`, `dyn` |
| `fusion` | `no_fusion` (later: `early_fusion`, `joint_fusion`) |
| `task` | `droid_cup_bowl` |
| `feature_model` | `vino`, `utonia` |
| `feature_zoom` | `7` (`zoom7`) |
| `feat_k` | `8` (`k8`; ablations: `k4`, `k16`, `k32`) |
| `seed` | `42` (`seed42`; multi-seed: `seed43`, `seed44`) |

### Stage-1 (AE) Ablation Axes (omitted from run name when at default)

| Parameter | Default | Varied token |
|---|---|---|
| `fixed_empty` | `true` | `learned_empty` (when `false`) |
| `beta_feat` | `1.0` | `beta<val>` (e.g. `beta0.5`, `beta2`) |
| `target_centring` | `centered` | `<val>` (e.g. `raw`) |
| `latent_norm` | `unit` | `<val>` (e.g. `unnorm`) |
| `noise` | `0.03` | `noise<val:.2f>` (e.g. `noise0.10`) |
| `n_epochs` | `50` | `ep<val>` (e.g. `ep100`) |
| `base_ae` | `ae_run_a` | `base_<val>` |
| `base_ae_checkpoint` | `best.pth` | `baseckpt_<stem>` |

## Storage Isolation (`$SCRATCH/feature_fusion`)

All generated outputs live under `$EXP_ROOT` (`$SCRATCH/feature_fusion`), separate from read-only shared inputs:

- **Read-only inputs** (configured in `jobs/env.sh`):
  - `$DATA`: `$SCRATCH/data_e17` (packed `.hdf5` episodes)
  - `$FEAT`: `$SCRATCH/droid-cup-in-bowl-point-features` (precomputed VINO features)
  - `$BASE_CKPT`: `$SCRATCH/droid-3dws-checkpoints` (frozen base AE checkpoints)
- **Isolated outputs** under `$EXP_ROOT=$SCRATCH/feature_fusion`:
  - `$EXP_ROOT/stats/<task>/<feature_model>_zoom<feature_zoom>/` (`stats.npz`, `stats.json`)
  - `$EXP_ROOT/experiments/<task>/<fusion>/<stage>/<run_name>/` (`config.yaml`, `metrics.jsonl`, `pca_val.json`, `checkpoints/{best,latest}.pth`, `plots/`)
  - `$LAT=$EXP_ROOT/latents/<run_name>/{train,val}/`
  - `$WANDB_DIR=$EXP_ROOT/wandb`, `$MPLCONFIGDIR=$EXP_ROOT/.matplotlib`

## Hugging Face Mirrored Layout (`research-cvg/droid-3dws-checkpoints`)

```text
research-cvg/droid-3dws-checkpoints/
├── base/
│   └── ae_run_a/
├── stats/
│   └── droid_cup_bowl/
│       └── vino_zoom7/
│           ├── stats.npz
│           └── stats.json
└── experiments/
    └── droid_cup_bowl/
        └── no_fusion/
            └── ae/
                └── ae__no_fusion__droid_cup_bowl__vino_zoom7_k8__seed42/
                    ├── config.yaml
                    ├── metrics.jsonl
                    ├── pca_val.json
                    ├── checkpoints/
                    │   ├── best.pth
                    │   └── latest.pth
                    └── plots/
```

## W&B Layout (`bcoispeau-ethz/feature-3dws`)

- **Group:** `<task>/<fusion>/<stage>` (e.g. `droid_cup_bowl/no_fusion/ae`)
- **Job type:** `train_ae`
- **Tags (baseline):** `["droid_cup_bowl", "no_fusion", "ae", "vino", "zoom7", "k8", "baseline", "seed42"]`
- **Workspace sections (`AE Feature Fusion`):**
  1. **Combined plots:** `loss`, `cos_centred`, `squared_error`, `cos` vs. `epoch`; `lr` (`step/lr`) vs. `global_step`
  2. **Individual plots:** `train/{loss,cos_centred,squared_error,cos}`, then `val/{loss,cos_centred,squared_error,cos}`
  3. **Dedicated PCA comparison (`pca_vs_ae`):** `k in {1,2,4,8,16,32,64,128}` across `all`, `/object`, `/gripper`, `/rest` with AE `best.pth` overlaid at `k=8`
  4. **System logs:** built-in W&B hardware metrics only

## Euler Cluster Commands

### 1. Sync repo from local macOS to Euler

```bash
rsync -avz --exclude='.git' --exclude='__pycache__' \
  -e "ssh -i ~/Documents/claude-euler/euler_claude_ed25519 -o UserKnownHostsFile=~/Documents/claude-euler/known_hosts" \
  /Users/baudoincoispeau/Documents/ETHZ/MA3/MR/3D-world-simulator/ \
  bcoispeau@euler.ethz.ch:\$HOME/3D-world-simulator/
```

### 2. One-time Euler setup (log directory & Python packages)

```bash
ssh -i ~/Documents/claude-euler/euler_claude_ed25519 -o UserKnownHostsFile=~/Documents/claude-euler/known_hosts bcoispeau@euler.ethz.ch '
  mkdir -p "$HOME/jobs/logs/feature_fusion"
  uv pip install --python "$HOME/venvs/feature3dws/bin/python" matplotlib wandb-workspaces
'
```

### 3. Dry-run Slurm validation (`--test-only`)

```bash
cd "$HOME/3D-world-simulator"
sbatch --test-only experiments/feature_fusion/jobs/run_stats.sbatch
sbatch --test-only experiments/feature_fusion/jobs/run_ae.sbatch
```

### 4. Submit baseline stats + AE training chained with `--dependency=afterok`

```bash
cd "$HOME/3D-world-simulator"
STATS_JOB=$(sbatch --parsable experiments/feature_fusion/jobs/run_stats.sbatch)
sbatch --dependency=afterok:${STATS_JOB} experiments/feature_fusion/jobs/run_ae.sbatch
```

### 5. Resume an interrupted AE run from `latest.pth`

```bash
cd "$HOME/3D-world-simulator"
RESUME=1 sbatch --export=ALL,RESUME=1 experiments/feature_fusion/jobs/run_ae.sbatch
```

### 6. Launch an ablation via `OVERRIDES`

```bash
cd "$HOME/3D-world-simulator"
sbatch --export=ALL,OVERRIDES="noise=0.10" experiments/feature_fusion/jobs/run_ae.sbatch
sbatch --export=ALL,OVERRIDES="feat_k=16 beta_feat=0.5 seed=43" experiments/feature_fusion/jobs/run_ae.sbatch
```
