# Feature Autoencoder Experiment Plan (Stage 1)

## Data

- **Split:** 153 whole episodes for training (16,718 frames) and 17 whole episodes for validation (1,915 frames). There is no separate test set. Each episode stays entirely in one split.
- **Note:** This is **not** the same dataset the original 3DWS paper trained on, here it is DROID AUTOLab cup-in-bowl, `droid_cup_bowl`.
- **Precomputed VINO features:** `https://huggingface.co/datasets/research-cvg/droid-cup-in-bowl-point-features` (zoom 7, $D = 768$).
- **Voxel masks for validation:** Extracted once at startup from the consolidated 3DWS packed `.hdf5` validation episodes (using `obj_mask` + `labels/gripper/0` + `labels/robot/0`, with priority `object > gripper > arm > scene`, deterministic full point cloud) and cached in RAM for the 390 fixed validation frames (`val_stride = 5`).

---

## AE Training & Validation

- **Epochs:** 50 epochs (`1,000` steps/epoch, batch size `8`, AdamW `lr = 5e-4`, cosine decay to `min_lr = 2e-5` with 1-epoch linear warmup, grad clip `1.0`, latent noise $\sigma \sim \mathcal{U}[0, 0.03]$ during training and `0.0` during validation, `fixed_empty = True`, frozen base `ae_run_a`).
- **Loss & averaging:**
  - $L = (1 - \text{cos\_centred}) + \beta \cdot \text{squared\_error}$, with $\beta = 1.0$.
  - `squared_error` is the **sum** across the 768 feature dimensions ($\lVert \hat{g}_c - g_c \rVert_2^2$, not divided by 768).
  - Both training and validation metrics are **voxel-weighted** across all occupied voxels in the epoch/validation set.
- **Checkpointing:** Save **only `best.pth`** (lowest `val/loss`) and **`latest.pth`** (last epoch, with `best_val_loss` updated before saving).

---

## W&B Logging & Panel Layout

- W&B instance: bcoispeau-ethz/feature-3dws

Log clean native scalars using `wandb.define_metric` (`train/*` and `val/*` against `epoch`; `step/*` against `global_step`), paired with a W&B Workspace View enforcing the exact section and panel order below (plus exported matplotlib overview & PCA figures saved in the run folder and logged once at the end):

### W&B Section Order
1. **Combined plots**
2. **Individual plots (`train/`, then `val/`)**
3. **Dedicated PCA comparison (`pca_vs_ae`)**
4. **System logs** (W&B built-in system hardware plots only)

### 1. Combined Plots
| Panel | Lines | X-axis |
|---|---|---|
| `loss` | `train/loss`, `val/loss` | `epoch` |
| `cos_centred` | `train/cos_centred`, `val/cos_centred`, `val/cos_centred/object`, `val/cos_centred/gripper`, `val/cos_centred/rest` (`rest = arm ∪ scene`) | `epoch` |
| `squared_error` | `train/squared_error`, `val/squared_error` | `epoch` |
| `cos` | `train/cos`, `val/cos`, `val/cos_mean_baseline` | `epoch` |
| `lr` | `step/lr` (logged every 10 steps) | `global_step` |

### 2. Individual Plots (in exact order)
- **Training (`x = epoch`):**
  1. `train/loss`
  2. `train/cos_centred`
  3. `train/squared_error`
  4. `train/cos`
- **Validation (`x = epoch`):**
  1. `val/loss`
  2. `val/cos_centred` (plus splits: `val/cos_centred/object`, `val/cos_centred/gripper`, `val/cos_centred/rest`, where `rest = arm ∪ scene`)
  3. `val/squared_error`
  4. `val/cos` (and `val/cos_mean_baseline`)

### 3. Dedicated PCA Comparison (`pca_vs_ae`)

- **Goal:** Answer whether the neural autoencoder with $k = 8$ channels beats the best linear $k$-component compression (PCA), and identify its effective linear dimensionality across $k \in \{1, 2, 4, 8, 16, 32, 64, 128\}$.
- **Definition (zero data leakage):**
  - Fit $\mu$ and top-128 principal components $V_{128} \in \mathbb{R}^{128 \times 768}$ on **training episodes only** (12 evenly spaced frames per training episode, stored in `stats.npz`).
  - Log pca_vs_ae as both a wandb.Table and matplotlib figure plots/pca_vs_ae.png, and also record the per-split voxel counts (all, object, gripper, rest) inside pca_val.json.
  - Evaluate linear reconstruction $\hat{g}_c^{\text{PCA}, k} = V_k^\top (V_k g_c)$ and $\hat{t}_c^{\text{PCA}, k} = u(\hat{g}_c^{\text{PCA}, k} + \mu)$ for $k \in \{1, 2, 4, 8, 16, 32, 64, 128\}$ on the **exact same 390 validation frames and voxel masks** as the AE.
  - Score `loss`, `cos_centred`, `squared_error`, `cos`, and cumulative explained variance—both overall (`all`) and broken down by `/object`, `/gripper`, and `/rest`.
  - *Interpretation note:* Global PCA spends most of its top 8 components on the ~95% static background voxels, so comparing AE vs. PCA specifically on `/object` and `/gripper` is especially revealing.
- **W&B integration:** Kept strictly in its own dedicated `pca_vs_ae` panel (not mixed into the epoch training curves) showing metric vs. $\log_2(k)$ for $k \in \{1, 2, 4, 8, 16, 32, 64, 128\}$ across `all`, `/object`, `/gripper`, and `/rest`, with the AE's `best.pth` score overlaid at $k = 8$ (plus full raw numbers saved in `pca_val.json`).

### 4. System Logs
- Keep W&B's default built-in system metrics (GPU utilization, memory, power, CPU, etc.). No extra custom system metrics.

---

## Checkpointing & Hugging Face Storage

- Save **only `best.pth` and `latest.pth`** (locally and on Hugging Face).
- Upload to **`research-cvg/droid-3dws-checkpoints`** using a layout mirrored 1-to-1 with local `$SCRATCH`:

```text
research-cvg/droid-3dws-checkpoints/
├── base/
│   ├── ae_run_a/
│   └── dyn_100pct/
├── stats/
│   └── droid_cup_bowl/
│       └── vino_zoom7/
│           ├── stats.npz                                          # mu, eigvals, top-128 PCA components, train_episodes
│           └── stats.json                                         # integrity, alignment, explained variance
└── experiments/
    └── droid_cup_bowl/
        └── no_fusion/
            ├── ae/
            │   └── ae__no_fusion__droid_cup_bowl__vino_zoom7_k8__seed42/
            │       ├── config.yaml                                # Exact resolved config + git SHA + W&B run ID/URL
            │       ├── metrics.jsonl
            │       ├── pca_val.json                               # PCA k=1..128 vs AE on exact same 390 val frames
            │       ├── checkpoints/
            │       │   ├── best.pth
            │       │   └── latest.pth
            │       └── plots/                                     # Exported training & pca_vs_ae figures
            └── dyn/                                               # Stage 2 (later; config references parent AE run ID)
                └── dyn__no_fusion__droid_cup_bowl__vino_zoom7_k8__seed42/
                    ├── config.yaml
                    ├── metrics.jsonl
                    ├── checkpoints/
                    │   ├── best.pth
                    │   └── latest.pth
                    └── eval/
```

---

## Experiment Structure, Naming, Axes & Ablations

### Repository Layout (`experiments/feature_fusion/`)
```text
experiments/
└── feature_fusion/
    ├── README.md                              # Naming convention, axes/ablations matrix, launch commands
    ├── configs/
    │   ├── defaults/                          # Base defaults for every parameter (never hardcoded in Python)
    │   │   ├── ae.yaml                        # 50 ep, AdamW, cosine LR, beta=1.0, noise=0.03, fixed_empty=true, val_stride=5, ...
    │   │   └── dyn.yaml                       # Stage 2 defaults (added when we move to dynamics)
    │   ├── axes/                              # Reusable building blocks — one file per axis value
    │   │   ├── tasks/
    │   │   │   └── droid_cup_bowl.yaml        # task, dataset subfolder, split/bounds metadata
    │   │   ├── features/
    │   │   │   └── vino_zoom7.yaml            # feature_model=vino, zoom=7, stats path
    │   │   └── fusion/
    │   │       └── no_fusion.yaml             # fusion=no_fusion, frozen_base=true, base_ae=ae_run_a
    │   └── runs/                              # Thin experiment cards composing axes + any ablations
    │       ├── ae/
    │       │   └── ae__no_fusion__droid_cup_bowl__vino_zoom7_k8__seed42.yaml
    │       └── dyn/                           # Stage 2 run cards (later)
    ├── jobs/
    │   ├── env.sh                             # Cluster paths ($SCRATCH, $DATA, $FEAT, $BASE_CKPT, W&B, HF)
    │   ├── run_stats.sbatch                   # One-time CPU job per (task, feature_model, zoom) -> stats.npz + HF upload
    │   ├── run_ae.sbatch                      # Single Stage-1 GPU job: train_ae (+ PCA + plots) -> export_latents -> upload_hf
    │   └── run_dyn.sbatch                     # Single Stage-2 GPU job (later): train_dyn (+ rollout eval + plots) -> upload_hf
    └── scripts/
        ├── config_utils.py                    # Recursive YAML `extends:` loader, CLI overrides, run naming, saves resolved config.yaml
        ├── feature_stats.py                   # Train-only mu + top-128 PCA components + integrity/alignment checks
        ├── pca_eval.py                        # Matched PCA k=1..128 evaluator (all / object / gripper / rest) on the 390 val frames
        ├── train_ae.py                        # Stage-1 AE training (best + latest ckpt, voxel splits, step/lr, PCA eval, plots)
        ├── wandb_utils.py                     # define_metric (epoch vs global_step) + Workspace View helper
        ├── plot_ae.py                         # Generates overview & dedicated pca_vs_ae matplotlib figures
        └── upload_hf.py                       # Structured upload to research-cvg/droid-3dws-checkpoints
```

### Experiment Axes & Ablations

**Core Axes (always in the run name, config, and W&B tags):**
1. **Stage:** `ae` | `dyn`
2. **Fusion mode:** `no_fusion` (later: `early_fusion`, `joint_fusion`)
3. **Task:** `droid_cup_bowl` (later: `cloth`, `box`, `assembly`, …)
4. **Feature backbone:** `vino` | `utonia`
5. **Feature zoom:** `zoom7` (later: `zoom5`, `zoom6`, `zoom8`, …)
6. **Feature code width $k$:** `k8` (ablations: `k4`, `k8`, `k16`, `k32`)
7. **Seed:** `seed42` (multi-seed: `seed43`, `seed44`, `seed44`)

**Stage 1 (AE) Ablation Axes (defaults omitted from run name; appended only when varied):**
- **Empty-cell code:** default `fixed_empty=True` vs. `learned`
- **Loss weight $\beta$:** default `beta=1.0` vs. `0.0`, `0.5`, `2.0`
- **Target centring:** default `centered` ($t_c - \mu$) vs. `raw` ($t_c$)
- **Latent normalization:** default `unit` ($\|z_c\|_2 = 1$) vs. `unnorm`
- **Latent training noise $\sigma_{\max}$:** default `0.03` vs. `0.0`, `0.05`, `0.10`
- **Training budget / schedule:** default `ep50` (`lr=5e-4 → 2e-5`, 1-ep warmup)
- **Base AE checkpoint:** default `ae_run_a` (frozen; tracked in config)

**Stage 2 (Dynamics) Ablation Axes (for later consistency):**
- **Parent AE run ID** (exact provenance in config)
- **Future geometry conditioning:** default `pred` (`dyn_100pct`) vs. `gt`
- **Initialization:** default `init_expand` vs. `scratch`
- **Object weight $\alpha$:** default `20.0` vs. `1.0`, `5.0`, `50.0`
- **AR horizon schedule:** default `ar10` (`1,2,4,6,8,10` over 150 epochs)
- **Decode-time latent re-normalization:** default `off` vs. `on` (`--renorm-feat`)

### Run Naming & W&B Metadata
- **Pattern:** `<stage>__<fusion>__<task>__<feat>_zoom<zoom>_k<k>[__<ablation>]__seed<seed>`
- **Baseline AE run:** `ae__no_fusion__droid_cup_bowl__vino_zoom7_k8__seed42`
- **Baseline Dynamics run (later):** `dyn__no_fusion__droid_cup_bowl__vino_zoom7_k8__seed42`
- **Ablation example:** `ae__no_fusion__droid_cup_bowl__vino_zoom7_k8__noise0.10__seed42`
- **W&B metadata:** `project = feature-3dws`, `group = droid_cup_bowl/no_fusion/ae`, `job_type = train_ae`, `tags = ["droid_cup_bowl", "no_fusion", "ae", "vino", "zoom7", "k8", "baseline", "seed42"]`.