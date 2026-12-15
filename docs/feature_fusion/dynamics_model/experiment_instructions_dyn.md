# Feature Dynamics Experiment Plan (Stage 2)

## Data

- **Split:** 153 whole episodes for training (16,718 frames) and 17 whole episodes for validation (1,915 frames). There is no separate test set. Each episode stays entirely in one split.
- **Note:** This is **not** the same dataset the original 3DWS paper trained on; here it is DROID AUTOLab cup-in-bowl, `droid_cup_bowl`.
- **Precomputed VINO features:** `https://huggingface.co/datasets/research-cvg/droid-cup-in-bowl-point-features` (zoom 7, $D = 768$), used both during Stage-1 latent export and for periodic 768-D decoded validation / PCA rollout videos.
- **Encoded $8 + k$ latents (input to Stage 2):** Exported once from the frozen parent Stage-1 autoencoder (`ae__no_fusion__droid_cup_bowl__vino_zoom7_k8__seed42/checkpoints/best.pth`), storing 4 geometry + 4 colour + $k = 8$ unit-normalized feature channels per voxel on the $64 \times 64 \times 32$ grid ($131{,}072$ cells total; ~5,160 occupied per frame, ~96.1% empty with constant unit vector $e_{\text{empty}} = (1, \dots, 1)/\sqrt{8}$), alongside robot actions and `obj_occ` object masks.
- **Validation windows (`val/`):** **160 fixed windows** of length $8 + 11 = 19$ frames ($n_{\text{hist}} = 8$ observed frames + $H = 11$ future frames), chosen once at startup, spread evenly across all 17 validation episodes and evenly across each episode's valid start frames. Evaluated with a fixed RNG seed (`val_seed = seed`) for deterministic slot-9 noise so every epoch is scored on the exact same 160 rollouts.
- **Training-subset eval windows (`train_eval/`):** **64 fixed windows** (chosen once at startup by sampling 64 evenly spaced episodes from the 153 training episodes—1 window per sampled episode, length $8 + 11$) evaluated with the **exact same clean validation pass** every 5 epochs to measure true generalization vs. overfitting (see *Why `train/loss` and `latent_mse/feat` cannot be compared directly* below).
- **Voxel region masks for validation:** `obj_occ` is loaded from the exported latent `.h5` files (which save compacted latents `z_bg`, `z_mask`, `z_off`, `z_vals` alongside `obj_occ`, `action`, `K`, `E`—**no** occupied-voxel mask is stored in `.h5`, and `z_mask` marks non-mode cells across all 16 geo+col+feat channels rather than feature occupancy). GT feature-occupied masks (`feat_occ`) are loaded directly from `PointFeatures.frame(ep_id, t)` (via `LatentSeqDataset(..., return_meta=True)` exposing `ep_id` and `start_frame`) across $s_0$ (last observed frame) and each target future frame $t = s_0 + h$ ($h \in \{1, \dots, 11\}$). Decoded 768-D `/object` metrics intersect `obj_occ & feat_occ` because `obj_occ` is rasterized from `AlohaPackedPCDataset` while VINO features live on `PointFeatures` cells.

---

## Dynamics Training & Validation

- **Architecture & warm-start:** Frozen geometry/colour dynamics model (`dyn_100pct`, 8 channels) predicts next-frame geometry/colour and feeds it into slot 9 of the separate 16-channel feature dynamics model (`CoarseDynamics3D`). The feature model is warm-started via `--init-expand` (all matching weights copied from `dyn_100pct`; newly added feature slices in `enc0.0`, `lat`, `out` randomly initialized) and trained end-to-end with loss on the 8 feature channels only (`cw = [0..0, 1..1]`). Note that `out[:8]` receives zero *loss* gradient, though decoupled `AdamW(weight_decay=1e-4)` still decays those unused weights (so `out[:8]` is excluded from `opt/backbone_drift`).
- **Epochs & curriculum:** 86 epochs (`500` batches/epoch, batch size `4` windows drawn without replacement = 2,000 windows/epoch). `max_ar` follows `1, 2, 4, 6, 8, 10` starting at epochs `0, 10, 20, 30, 40, 50` (predicted horizon $H = 1 + \text{max\_ar}$ grows from **2 to 11**).
- **Optimisation & noise:** AdamW with constant `lr = 8e-5`, `weight_decay = 1e-4`, `bfloat16` autocast (fp32 loss), gradient norm clip `10.0`.
  - **Training noise:** Each of the 8 history frames gets independent Gaussian noise $\sigma_m \sim \mathcal{U}[0, 0.4]$ (passed as noise conditioning) for the feature model, while frozen `dyn_100pct` reads **clean** geo/col history with conditioning `0.1`. Because `CoarseDynamics3D` takes a single scalar noise level per frame, slot 9 passes conditioning `1.0` even though its 8 geo/col channels are clean predictions from `dyn_100pct` and only the $k$ feature channels hold fresh $\mathcal{N}(0, 1)$ noise.
  - **Validation noise:** History is kept clean, with all 8 history conditioning levels set to `0.1`. Slot 9 feature channels get deterministic $\mathcal{N}(0, 1)$ noise with conditioning `1.0`, using **separate `torch.Generator`s** for `geo` vs. `feat` seeded from `val_seed` so any RNG change in feature evaluation cannot perturb frozen `dyn_100pct`'s rollout.
  - **Autoregressive feedback:** Predicted latents are detached (`.detach()`, 1-step truncated gradients, no full BPTT) and fed back into the history **without** re-normalization.
- **Loss & averaging:**
  - Per frame $h$, object voxels (`obj_occ`) receive weight $w_c = 20$ and all other voxels (including empty ones) receive $w_c = 1$:
    $$W = \sum_c w_c, \qquad \ell = \frac{\sum_c w_c \, \lVert \hat z_c - z_c \rVert_2^2}{k W}.$$
  - Within each batch of 4 windows, step losses are pooled by total voxel weight $W_{b,i,h}$ into $L_{b,h}$, and combined across rollout steps with discount $\gamma = 0.95$:
    $$X_b = \sum_{h=1}^{H} 0.95^{h-1} L_{b,h}.$$
- **Why `train/loss` and `latent_mse/feat` cannot be compared directly (and how we check overfitting):**
  - `train/loss` is **object-weighted** ($w_c = 20$ on `obj_occ`), uses **noisy history** ($\sigma \in [0, 0.4]$), and is a **discounted sum** over the *current curriculum* horizon $H \in \{2, 3, 5, 7, 9, 11\}$ (so it jumps upward whenever `max_ar` increases).
  - `latent_mse/feat` is **unweighted** ($w_c = 1$ across all 131k voxels, ~96% empty), uses **clean history**, and is an **average** over the *final* horizon $H = 11$.
  - Because these two numbers measure different quantities on different scales, a rising gap between `train/loss` and `latent_mse/feat` does **not** tell you whether the model is overfitting.
  - **Solution:** Every 5 epochs, run the **exact same validation pass** ($H = 11$, clean history, same region breakdowns and weight-pooled `feat_weighted`, plus decoded `cos_centred`) on the fixed sample of **64 training windows**, logged under `train_eval/...` (plotting `train_eval/feat_weighted`, `train_eval/feat_{moving,object}`, and `train_eval/cos_centred_moving` in W&B, with full splits saved to `metrics.jsonl`). Comparing `train_eval/*` directly against validation gives an apples-to-apples overfitting signal on the 153 episodes.
- **Periodic decoded 768-D validation:** Every **5 epochs** (and once on `best.pth` at the end of training), decode the predicted 8 feature channels through the frozen Stage-1 AE decoder at the GT occupied cells (`feat_occ`) to score end-to-end VINO semantic quality (`cos_centred`, `cos`, `dec_l2`, `dec_loss`, plus raw vs. re-normalized decoding).
- **Checkpointing:** Save **only `best.pth`** (selected by **lowest `latent_mse/feat_weighted`**, with $w_c = 20$ on `obj_occ` and $w_c = 1$ elsewhere—pooled across the 160 windows by total voxel weight $W_{i,h}$ per step, matching training's $L_{b,h}$, and averaged over the full $H = 11$ rollout) and **`latest.pth`** (last epoch, with `best_val_weighted` updated before saving).
  - *Why not `latent_mse/feat`?* Because ~96% of the grid is empty, unweighted `latent_mse/feat` is dominated by predicting the constant empty code. Selecting on `latent_mse/feat_weighted` prioritizes accurate object forecasting while keeping the selection criterion fast to compute every epoch (note that `obj_occ` upweights cup/bowl, while moving robot-arm/gripper voxels stay at $w_c = 1$).

---

## Metric Reference & How to Read Them

All full region, horizon, norm-std, decoded-loss, and baseline breakdowns are written locally to `metrics.jsonl` and `horizon_val.json`. To keep W&B clean and readable, W&B uses topic-prefixed keys (`train/`, `train_eval/`, `latent_mse/`, `horizon/`, `latent_health/`, `decoded/`, `opt/`, `step/`) and logs only the ~45 high-signal curves listed below.

### A. Spatial & Semantic Region Breakdown (Latent Space, $k = 8$)

Your latent grid has $131{,}072$ voxels, of which only ~5,160 (~3.9%) are occupied per frame—meaning **~96% of unweighted grid MSE is empty space** predicting a constant vector. Breaking latent MSE down by spatial region separates genuine motion forecasting from trivial background copying:

- **`latent_mse/feat` (whole grid, unweighted — every epoch):** Mean squared error averaged equally over all $131{,}072$ voxels and all $H = 11$ steps. Kept for backward compatibility with upstream 3DWS, **not** reliable on its own to judge motion quality.
- **`latent_mse/feat_weighted` (object-weighted — every epoch, `best.pth` criterion):** Same weighting as training ($w_c = 20$ on `obj_occ`, $w_c = 1$ elsewhere), pooled across windows by total voxel weight $W_{i,h}$ per step and averaged over $H = 11$. Directly aligns checkpoint selection with the training objective (matching `train_eval/feat_weighted` identically).
- **Region-specific latent MSE (every epoch):**
  - **`latent_mse/all`:** All GT-occupied voxels (`feat_occ`) at target frame $t$. Measures overall scene feature accuracy without empty-space dilution.
  - **`latent_mse/moving`:** GT-occupied voxels at $t$ that were empty at $s_0$ **or** belong to `obj_occ` at $s_0$ or $t$. **Key motion metric**—checks whether the model actually transports semantic features when the gripper and cup move.
  - **`latent_mse/static`:** All other GT-occupied voxels at $t$ (mostly table/background that stayed occupied). Should stay very low; rising static error means the model is corrupting stationary background over the rollout.
  - **`latent_mse/object`:** Strictly `obj_occ & feat_occ` voxels at target frame $t$ (cup/bowl/manipulated objects). Isolates the highest-value task voxels from moving robot-arm voxels.
  - **`latent_mse/newly_occupied`:** Voxels occupied at $t$ that were empty at $s_0$. Isolates true *transport/creation* of semantic features into newly filled space (where the persistence baseline only has the constant empty vector).
  - **`latent_mse/vacated`:** Voxels occupied at $s_0$ that become empty at $t$. Checks whether the model cleanly *erases* stale features back to the target empty vector $z_{\text{gt}}$ ($= e_{\text{empty}}$ when `fixed_empty=True`, while still working for `fixed_empty=False` ablations) instead of leaving "ghost trails" behind the moving arm or cup—which also corrupts adjacent occupied cells through the Stage-1 decoder's $3 \times 3 \times 3$ convolutions.
  - **`latent_mse/empty_static`:** Voxels empty at both $s_0$ and $t$. Verifies background empty-space stability (preventing neighbor-cell drift into the $3 \times 3 \times 3$ decoder) in consistent MSE units without drowning out occupied metrics.

### B. Temporal Horizon & Rollout Stability (Autoregressive Behavior)

> **Reminder when reading these curves:** *Autoregressive models fail via compounding error across steps $h = 1 \dots 11$.* A model can look great at $h = 1$ (from clean observed history) and still collapse by $h = 11$ after 10 steps of feeding its own predictions back in.

- **`horizon/h1_{moving,object}` (every epoch; `all` in `metrics.jsonl`):** Accuracy at step $h = 1$ (clean history, no autoregressive feedback yet). Measures pure single-step prediction quality.
- **`horizon/h6_{moving,object}` (every epoch; `all` in `metrics.jsonl`):** Mid-rollout accuracy at step $h = 6$ (5 feedback steps).
- **`horizon/h11_{moving,object}` (every epoch; `all` in `metrics.jsonl`):** Final-step accuracy at $h = 11$ (10 feedback steps). Shows how well semantics survive a full **0.73 s** rollout ($11 / 15\text{ Hz} = 0.73\text{ s}$; 10 steps $= 0.67\text{ s}$).
- **Full horizon profile $E_h$ for $h = 1 \dots 11$ (`best.pth`, logged in `horizon_val.json`, `horizon/table`, and `plots/horizon_profile.png`):** Per-step latent MSE and decoded `cos_centred` plotted against step $h \in \{1, \dots, 11\}$ to see whether error grows linearly, flattens out, or blows up exponentially.

### C. Latent Geometry, Direction & Norm Health

> **Simple intuition:** Think of every voxel's target latent $z_c$ as an **arrow of length 1** pointing in a specific direction (which encodes that voxel's VINO feature) and every voxel's predicted latent $\hat{z}_c$ as an arrow of any length pointing in some direction.
>
> Plain MSE only measures the distance between the tips of your predicted arrow and the target arrow, which mixes together two different kinds of mistakes:
> 1. **Wrong direction** — the arrow points the wrong way (the model predicted the wrong semantic feature).
> 2. **Wrong length** — the arrow points the *right* way, but is too short (e.g., shrunk toward 0 because MSE rewards "playing it safe" when uncertain) or too long (drifting over 10 feedback steps).

Because predicted latents are fed back **without** re-normalization during rollouts—while the frozen Stage-1 decoder was only trained on unit-length arrows (+ tiny noise $\sigma \le 0.03$)—monitoring both direction and length is essential:

- **Latent cosine similarity `latent_health/cos_{all,moving,static,object}` (every epoch, zero-norm safe with `eps = 1e-8`):** $\cos(\hat z_c, z_c) \in [-1, 1]$ (higher is better). Measures **pure direction accuracy**, completely ignoring whether the arrow shrunk or stretched. *(Note: re-normalized latent MSE is omitted because for unit targets $\|z_c\|_2 = 1$ it is algebraically redundant with cosine—$\frac{2}{k}(1 - \cos)$—and under MSE uncertainty shrinkage $r^* = \cos$, re-normalized latent MSE is strictly higher than raw MSE.)*
- **Predicted latent norm drift `latent_health/norm_h1_moving`, `latent_health/norm_h11_{moving,occupied,empty}` (every epoch in W&B; full `norm_mean` and `norm_std` for `h1, h11` $\times$ `{occupied, moving, empty}` in `metrics.jsonl`):** Tracks the average length $\lVert \hat z_c \rVert_2$ of predicted arrows (ideal mean $= 1.0$).
  - Mean $\ll 1.0$ (especially on `/moving` at $h = 11$): the model is hedging / blurring uncertain futures toward zero.
  - Mean $> 1.0$ growing from $h = 1$ to $h = 11$: autoregressive feedback is amplifying norms and pushing latents out-of-distribution for the Stage-1 decoder.

*(W&B plotting note: `latent_health/cos_*` in $[-1, 1]$ and `latent_health/norm_*` around $1.0$ are placed on separate charts so mixed Y-axis scales do not flatten the curves.)*

### D. Decoded 768-D Semantic Feature Quality (Frozen Stage-1 AE, Every 5 Epochs & Final `best.pth`)

Latent MSE alone does not guarantee accurate 768-D VINO features because the Stage-1 decoder is nonlinear and aggregates $3 \times 3 \times 3$ spatial neighborhoods. Every 5 epochs (and on `best.pth` at the end of training), we decode predicted latents at GT occupied cells (`feat_occ`) and compare against the true VINO features:

- **Centred cosine similarity `decoded/cos_centred`, `decoded/cos_centred_{moving,static,object,newly_occupied}`, plus `decoded/cos_centred_h11_moving` (every 5 epochs in W&B; per-step `h=1, h=11` across all splits saved in `metrics.jsonl` and `horizon_val.json`):** $\cos(\hat g_c, t_c - \mu) \in [-1, 1]$ (higher is better). **Primary end-to-end semantic metric**, matching Stage 1's root key convention ([training_ae.md](file:///Users/baudoincoispeau/Documents/ETHZ/MA3/MR/3D-world-simulator/docs/feature_fusion/autoencoder/training_ae.md)). Subtracting the dataset mean $\mu$ removes the shared background direction present in all VINO features, so this measures whether the model actually recovers *what makes each voxel semantically distinct* (cup vs. bowl vs. gripper vs. table).
- **Raw VINO cosine similarity `decoded/cos_moving` and `decoded/cos_mean_baseline` (every 5 epochs in W&B; full splits in `metrics.jsonl`):** $\cos(u(\hat g_c + \mu), t_c)$. Measures alignment with the original VINO direction after adding $\mu$ back; always read alongside `decoded/cos_mean_baseline` (predicting constant $u(\mu)$).
- **Decoded magnitude error `decoded/dec_l2_{all,moving,object}` (every 5 epochs in W&B; `dec_loss = 1 - cos_centred + beta * dec_l2` saved in `metrics.jsonl`):** $\lVert \hat g_c - g_c \rVert_2^2$.
  - *Simple explanation:* The decoder predicts the *deviation* $\hat g_c$ from the average scene feature $\mu$, and we reconstruct the final VINO vector as $\hat t_c = u(\hat g_c + \mu)$. If $\hat g_c$ points in the right direction (`cos_centred` looks decent) but shrinks to a tiny length (high `dec_l2`), then adding $\mu$ overwhelms $\hat g_c$ and pulls the final prediction back toward the generic dataset average.
- **Raw vs. re-normalized latent decoding `decoded/cos_centred_renorm_{moving,object}` (every 5 epochs in W&B; `all` in `metrics.jsonl`):** Scores decoded `cos_centred` when rescaling $\hat z_c \leftarrow \hat z_c / \lVert \hat z_c \rVert_2$ right before passing it to the Stage-1 decoder (without changing the rollout itself).
  - *Simple explanation:* Directly tests whether fixing arrow-length drift at decode time gives a free semantic quality boost, since the frozen Stage-1 decoder expects unit-norm inputs.

### E. Baselines & Ceilings

Always anchor dynamics predictions between a **floor** (doing nothing) and a **ceiling** (perfect dynamics). Because these baselines/ceilings are static across epochs, they are **computed once at startup, cached in memory, and re-emitted on every logged epoch payload** where they are overlaid so W&B renders clean horizontal reference lines across epochs 0–85 (full 5-split values are recorded in `horizon_val.json`, `metrics.jsonl` and the `final/results` W&B table; they are not written to `run.summary`, since they are constants of the dataset, not of the run):

- **Persistence baseline (`latent_mse/persist_{moving,object,feat_weighted}`, `horizon/persist_h{1,6,11}_{moving,object}`, `latent_health/persist_cos_{moving,object}`, `decoded/persist_cos_centred_{moving,object}`, `decoded/persist_cos_moving`, `decoded/persist_dec_l2_{moving,object}`; full splits in `metrics.jsonl` / `horizon_val.json`):** Copies the last observed frame $s_0$ across all $h = 1 \dots 11$, evaluated on the exact same subsets. If the model does not beat `persist` on `/moving` and `/object`, it is doing worse than assuming the scene is frozen.
- **Autoencoder ceiling (`decoded/ae_recon_cos_centred_{moving,object}`, `decoded/ae_recon_cos_moving`, `decoded/ae_recon_dec_l2_{moving,object}`; full splits in `horizon_val.json`):** Decodes the ground-truth encoded latents $z_t$ through the frozen Stage-1 decoder. This is the highest decoded cosine achievable even with *zero* dynamics error.
- **Mean-feature baseline (`decoded/cos_mean_baseline`):** Predicting constant $u(\mu)$ for every occupied voxel (reference floor for raw `decoded/cos_moving`).

### F. Overfitting, Backbone Drift & Geometry Sanity

- **Apples-to-apples overfitting check (`train_eval/*`, every 5 epochs):** Clean $H = 11$ rollout metrics (`train_eval/feat_weighted`, `train_eval/feat_{moving,object}`, `train_eval/cos_centred_moving` in W&B; full splits in `metrics.jsonl`) on the 64 fixed training windows, plotted directly against `latent_mse/*` and `decoded/*`.
- **Backbone weight drift `opt/backbone_drift` (every epoch):** Relative L2 distance $\lVert \theta_{\text{backbone}} - \theta_{\text{init}} \rVert_2 / \lVert \theta_{\text{init}} \rVert_2$ of the copied `dyn_100pct` parameters from their `--init-expand` initialization, **excluding the unused `out[:8]` slice** (so decoupled AdamW weight decay on dead outputs does not pollute drift). Monitors whether the constant `lr = 8e-5` is gently adapting the pretrained motion circuits or drifting too aggressively on 153 episodes.
- **Frozen `dyn_100pct` sanity checks (`val/geo`, `val/col`, `val/geo_last`, `val/col_last`):** Verified every epoch via a programmatic invariance assertion (`abs(val - ep0) < 1e-6`), saved to `metrics.jsonl`, and logged once to `wandb.run.summary` (not plotted as flat epoch curves).
- **Oracle-geometry upper bound (final `best.pth` eval only):** Normally, slot 9 receives `dyn_100pct`'s predicted next-frame geo/col. After training, one extra validation pass on `best.pth` feeds the **ground-truth** geo/col into slot 9 instead. With perfect geometry, any remaining error comes from the feature dynamics model alone. This is the best score it could reach. The gap to the normal eval is the error added by `dyn_100pct`'s geometry drift. Both results go in `horizon_val.json`.

---

## W&B Logging & Panel Layout

- W&B instance: `bcoispeau-ethz/feature-3dws`

Log ~45 clean topic-prefixed native scalars using `wandb.define_metric` (`train/*`, `train_eval/*`, `latent_mse/*`, `horizon/*`, `latent_health/*`, `decoded/*`, `opt/*` against `epoch`; `step/*` against `global_step`), paired with a dedicated Saved View (`Dynamics Feature Fusion`) filtered to `stage == "dyn"` (or `group == droid_cup_bowl/no_fusion/dyn`) so Stage-1 AE and Stage-2 Dyn runs do not collide. Full ~120-metric breakdowns remain in `metrics.jsonl` and `horizon_val.json`.

### W&B Section Order
1. **Overview** *(open, 8 focused same-scale panels)*
2. **Final results (best vs baselines)** *(open, 6 bar charts + `final/results` table)*
3. **Horizon Profile & Qualitative PCA Rollout Videos (`horizon_and_rollouts`, open)**
4. **Detailed Diagnostics** *(collapsed by default, 9 panels)*
5. **System Logs** *(collapsed by default — explicit W&B built-in hardware metric panels)*

### 1. Overview (open)
| Panel | Lines | X-axis |
|---|---|---|
| `train_loss` | `train/loss` | `epoch` |
| `overfitting_weighted_mse` | `train_eval/feat_weighted`, `latent_mse/feat_weighted` *(checkpoint criterion)*, `latent_mse/persist_feat_weighted` | `epoch` |
| `latent_mse_vs_persist` | `latent_mse/moving`, `latent_mse/persist_moving`, `latent_mse/object`, `latent_mse/persist_object` | `epoch` |
| `horizon_decay_moving` | `horizon/h1_moving`, `horizon/h6_moving`, `horizon/h11_moving`, `horizon/persist_h{1,6,11}_moving` | `epoch` |
| `horizon_decay_object` | `horizon/h1_object`, `horizon/h6_object`, `horizon/h11_object`, `horizon/persist_h{1,6,11}_object` | `epoch` |
| `decoded_cos_centred_vs_baselines` *(every 5 ep)* | `decoded/cos_centred_moving`, `train_eval/cos_centred_moving`, `decoded/persist_cos_centred_moving`, `decoded/ae_recon_cos_centred_moving` | `epoch` |
| `latent_direction` | `latent_health/cos_all`, `latent_health/cos_moving`, `latent_health/cos_static`, `latent_health/cos_object`, `latent_health/persist_cos_{moving,object}` | `epoch` |
| `latent_norm_mean` | `latent_health/norm_h1_moving`, `latent_health/norm_h11_moving`, `latent_health/norm_h11_occupied`, `latent_health/norm_h11_empty` | `epoch` |

### Final results (best vs baselines, open)
The `best/*` and `baseline/*` summary scalars have no epoch history, so they cannot be line plots. At the end of training they are also logged once as bar charts (`wandb.plot.bar`, one bar per variant) and as one long-format table `final/results` (`metric`, `variant`, `value`). Every line plot with more than one metric has W&B's "Color metrics" option turned on.

| Chart | Bars |
|---|---|
| `final/latent_mse_{moving,object}` | `persist`, `pred`, `pred_renorm`, `oracle_geo` |
| `final/cos_centred_{moving,object}` | `persist`, `pred`, `pred_renorm`, `oracle_geo`, `ae_recon` |
| `final/{feat_weighted,feat}` | `pred`, `pred_renorm`, `oracle_geo` |

### 2. Horizon Profile & Qualitative PCA Rollout Videos (`horizon_and_rollouts`, open)

- **Horizon profile (`best.pth`, logged as `horizon/table`, `plots/horizon_profile` image, `plots/training_overview` image, and `horizon_val.json`, with explicit `wr.MediaBrowser` panels in the Saved View):**
  - Plots per-step latent MSE and decoded `cos_centred` vs. horizon $h \in \{1, \dots, 11\}$ across `/all`, `/moving`, `/object`, and `/static`, comparing:
    1. Learned dynamics rollout (`pred`),
    2. Re-normalized decode (`pred_renorm`),
    3. Persistence baseline (`persist`),
    4. Frozen AE ceiling (`ae_recon`), and
    5. Oracle-geometry upper bound (`oracle_geo`, GT geo/col in slot 9).
- **Offline final evaluation — Qualitative PCA RGB rollout videos (`best.pth` only):**
  - Render side-by-side 3D point-cloud videos coloured by the top-3 training-fitted VINO PCA components (reusing the train-only PCA basis from `stats.npz`, no leakage) across $h = 1 \dots 11$ for a fixed set of representative validation rollout windows (e.g., 4–6 active cup/gripper motion windows):
    - **Occupancy grid:** Panel 3 (`pred`) is decoded on **GT occupied cells** (`feat_occ`) for feature-isolated comparison across all 4 panels (matching offline quantitative evaluation), with an optional secondary render on `dyn_100pct`'s predicted occupied cells for end-to-end rollout inspection.
    - **Fixed PCA-to-RGB colour scale:** Project the top-3 PCA components using a single fixed colour normalization shared identically across all 4 panels ($\pm 2\sqrt{\lambda_{1..3}}$ from training `stats.npz`), never per-panel autoscaling, so feature shrinkage or collapse remains visible.
    - **Panel 1:** Ground-truth VINO features
    - **Panel 2:** Stage-1 AE reconstruction ceiling (`ae_recon`)
    - **Panel 3:** Stage-2 Dynamics rollout prediction (`pred`)
    - **Panel 4:** Persistence baseline (`persist`, frame $s_0$ frozen)
  - Save `.mp4` videos under `eval/videos/` and log them once to W&B (`eval/videos/*`) with an explicit `wr.MediaBrowser` panel in `horizon_and_rollouts`.

### 3. Detailed Diagnostics (collapsed by default)
| Panel | Lines | X-axis |
|---|---|---|
| `latent_mse_regions` | `latent_mse/feat_weighted`, `latent_mse/feat`, `latent_mse/all`, `latent_mse/moving`, `latent_mse/static`, `latent_mse/object`, `latent_mse/newly_occupied`, `latent_mse/vacated`, `latent_mse/empty_static` | `epoch` |
| `overfitting_motion` | `train_eval/feat_moving`, `latent_mse/moving`, `train_eval/feat_object`, `latent_mse/object`, `latent_mse/persist_{moving,object}` | `epoch` |
| `decoded_cos_centred_regions` *(every 5 ep)* | `decoded/cos_centred`, `decoded/cos_centred_moving`, `decoded/cos_centred_static`, `decoded/cos_centred_object`, `decoded/cos_centred_newly_occupied`, `decoded/cos_centred_h11_moving` | `epoch` |
| `decoded_raw_vs_renorm` *(every 5 ep)* | `decoded/cos_centred_moving`, `decoded/cos_centred_renorm_moving`, `decoded/cos_centred_object`, `decoded/cos_centred_renorm_object`, `decoded/{persist,ae_recon}_cos_centred_{moving,object}` | `epoch` |
| `decoded_cos_raw` *(every 5 ep)* | `decoded/cos_moving`, `decoded/persist_cos_moving`, `decoded/ae_recon_cos_moving`, `decoded/cos_mean_baseline` | `epoch` |
| `decoded_l2` *(every 5 ep)* | `decoded/dec_l2_all`, `decoded/dec_l2_moving`, `decoded/dec_l2_object`, `decoded/{persist,ae_recon}_dec_l2_{moving,object}` | `epoch` |
| `backbone_drift` | `opt/backbone_drift` | `epoch` |
| `curriculum` | `opt/max_ar` | `epoch` |
| `lr` | `step/lr` *(logged every 50 steps when schedule varies; once/epoch or omitted for constant baseline)* | `global_step` |

### 4. System Logs (collapsed by default)
- Explicit W&B built-in hardware metric panels (`system.gpu.0.gpu`, `system.gpu.0.memoryAllocated`, `system.cpu`, `system.memory`).

### Summary-Only & Local-Only Metrics (not logged as epoch curves)
- **`wandb.run.summary` + `metrics.jsonl`:** Frozen `dyn_100pct` sanity checks (`val/geo`, `val/col`, `val/geo_last`, `val/col_last`, asserted invariant each epoch) and the `best/*` scalars of `best.pth` (also drawn as the `final/*` bar charts). Full 5-split static `persist` / `ae_recon` values go to `metrics.jsonl`, `horizon_val.json` and the `final/results` table.
- **`metrics.jsonl` / `horizon_val.json` only:** `norm_std_{h1,h11}/{occupied,moving,empty}`, `dec_loss/{all,moving,object}`, `horizon/{h1,h6,h11}/all`, `cos_centred_renorm/all`, full region splits for `train_eval`, `decoded/cos`, `persist`, and per-step `h = 1 \dots 11` curves.

---

## Checkpointing & Hugging Face Storage

- Save **only `best.pth`** (lowest `latent_mse/feat_weighted` with $w_c = 20$ on `obj_occ`) and **`latest.pth`** (locally and on Hugging Face).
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
            │       ├── config.yaml
            │       ├── metrics.jsonl
            │       ├── pca_val.json
            │       ├── checkpoints/
            │       │   ├── best.pth
            │       │   └── latest.pth
            │       └── plots/
            └── dyn/
                └── dyn__no_fusion__droid_cup_bowl__vino_zoom7_k8__seed42/
                    ├── config.yaml                                # Exact resolved config + parent AE run ID + git SHA + W&B run ID/URL
                    ├── metrics.jsonl                              # Per-epoch latent, decoded (every 5 ep), train_eval & opt scalars
                    ├── horizon_val.json                           # Full h=1..11 breakdown on best.pth (pred, renorm, persist, ae_recon, oracle_geo)
                    ├── checkpoints/
                    │   ├── best.pth                               # Lowest latent_mse/feat_weighted (w_c=20 on obj_occ)
                    │   └── latest.pth
                    ├── plots/                                     # Exported training overview & horizon_profile.png figures
                    └── eval/
                        └── videos/                                # Qualitative side-by-side PCA RGB rollout videos on best.pth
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
    │   │   ├── ae.yaml                        # Stage 1 defaults
    │   │   └── dyn.yaml                       # Stage 2 defaults (86 ep, ar=[1,2,4,6,8,10], alpha=20, lr=8e-5, hist_noise=0.4, ...)
    │   ├── axes/                              # Reusable building blocks — one file per axis value
    │   │   ├── tasks/
    │   │   │   └── droid_cup_bowl.yaml        # task, dataset subfolder, split/bounds metadata
    │   │   ├── features/
    │   │   │   └── vino_zoom7.yaml            # feature_model=vino, zoom=7, stats path
    │   │   └── fusion/
    │   │       └── no_fusion.yaml             # fusion=no_fusion, frozen_base=true, base_ae=ae_run_a, base_dyn=dyn_100pct
    │   └── runs/                              # Thin experiment cards composing axes + any ablations
    │       ├── ae/
    │       │   └── ae__no_fusion__droid_cup_bowl__vino_zoom7_k8__seed42.yaml
    │       └── dyn/
    │           └── dyn__no_fusion__droid_cup_bowl__vino_zoom7_k8__seed42.yaml
    ├── jobs/
    │   ├── env.sh                             # Cluster paths ($SCRATCH, $DATA, $FEAT, $BASE_CKPT, W&B, HF)
    │   ├── run_stats.sbatch                   # One-time CPU job per (task, feature_model, zoom) -> stats.npz + HF upload
    │   ├── run_ae.sbatch                      # Stage-1 GPU job: train_ae (+ PCA + plots) -> export_latents -> upload_hf
    │   └── run_dyn.sbatch                     # Stage-2 GPU job: train_dyn (+ decoded eval + horizon + PCA videos + plots) -> upload_hf
    └── scripts/
        ├── config_utils.py                    # Recursive YAML `extends:` loader, CLI overrides, run naming, saves resolved config.yaml
        ├── feature_stats.py                   # Train-only mu + top-128 PCA components + integrity/alignment checks
        ├── pca_eval.py                        # Stage-1 matched PCA k=1..128 evaluator
        ├── train_ae.py                        # Stage-1 AE training
        ├── train_dyn.py                       # Stage-2 feature dynamics training (best/latest ckpt, region splits, norm health, periodic AE decode, train_eval)
        ├── eval_dyn_videos.py                 # Final qualitative side-by-side PCA RGB rollout video renderer on best.pth
        ├── wandb_utils.py                     # define_metric (epoch vs global_step) + Workspace View helpers (AE & Dyn)
        ├── plot_ae.py                         # Stage-1 overview & pca_vs_ae matplotlib figures
        ├── plot_dyn.py                        # Stage-2 overview & horizon_profile matplotlib figures
        └── upload_hf.py                       # Structured upload to research-cvg/droid-3dws-checkpoints
```

### Experiment Axes & Ablations

**Core Axes (always in the run name, config, and W&B tags):**
1. **Stage:** `ae` | `dyn`
2. **Fusion mode:** `no_fusion` (later: `early_fusion`, `joint_fusion`)
3. **Task:** `droid_cup_bowl` (later: `cloth`, `box`, `assembly`, …)
4. **Feature backbone:** `vino` | `utonia`
5. **Feature zoom:** `zoom7` (later: `zoom5`, `zoom6`, `zoom8`, …)
6. **Feature code width $k$:** `k8` (ablations: `k4`, `k16`, `k32`)
7. **Seed:** `seed42` (multi-seed: `seed43`, `seed44`)

**Stage 2 (Dynamics) Ablation Axes (defaults omitted from run name; appended only when varied):**
- **Parent AE run ID:** default matched baseline AE (exact run ID & checkpoint path always tracked in `config.yaml`; appended when comparing AE ablations, e.g. `ae_noise0.10`)
- **Future geometry conditioning:** default `pred` (frozen `dyn_100pct`) vs. `gt` (oracle upper bound)
- **Initialization:** default `init_expand` (warm-start from `dyn_100pct`) vs. `scratch`
- **Object weight $\alpha$:** default `20.0` vs. `1.0`, `5.0`, `50.0`
- **AR horizon schedule:** default `ar10` (`1,2,4,6,8,10` at epochs `0,10,20,30,40,50` over 86 epochs) vs. `ar5`, `ar10_slow`, `no_curr`
- **History training noise $\sigma_{\max}$:** default `0.4` (with val conditioning `0.1`) vs. `0.0`, `0.2`, `0.6`
- **Rollout latent re-normalization:** default `off` vs. `feedback` (re-normalize $\hat z$ to unit norm before feeding back into history) vs. `decode_only`
- **Discount factor $\gamma$:** default `0.95` vs. `1.0`
- **LR schedule:** default `const` (`8e-5`) vs. `cosine` (e.g. `8e-5 -> 1e-5`)
- **Base dynamics checkpoint:** default `dyn_100pct` (frozen; tracked in config)

### Run Naming & W&B Metadata
- **Pattern:** `<stage>__<fusion>__<task>__<feat>_zoom<zoom>_k<k>[__<ablation>]__seed<seed>`
- **Baseline Dynamics run:** `dyn__no_fusion__droid_cup_bowl__vino_zoom7_k8__seed42`
- **Ablation examples:**
  - `dyn__no_fusion__droid_cup_bowl__vino_zoom7_k8__alpha50__seed42`
  - `dyn__no_fusion__droid_cup_bowl__vino_zoom7_k8__renorm_feedback__seed42`
- **W&B metadata:** `project = feature-3dws`, `group = droid_cup_bowl/no_fusion/dyn`, `job_type = train_dyn`, `tags = ["droid_cup_bowl", "no_fusion", "dyn", "vino", "zoom7", "k8", "baseline", "seed42"]`.
