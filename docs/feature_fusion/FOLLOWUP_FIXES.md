# Follow-up Fixes & Retraining Checklist

Action items from the audit of `DESIGN.md` and `TRAINING.MD` that require code edits, diagram regeneration, external W&B lookups, or new training/evaluation runs (everything beyond editing `DESIGN.md` and `TRAINING.MD`).

---

## 1. Empty-cell constant latent code (`fixed_empty=True`) — commit + retrain

**Why it matters:**  
In the original `vino7_k8` run, empty voxels (~96% of the $64 \times 64 \times 32$ grid) passed through `FeatureEncoderBranch.head`'s `GroupNorm` with zero input. Because `GroupNorm` statistics depend on the occupied voxels in each frame, the empty-cell latent vector drifted from frame to frame. The dynamics model then wasted capacity predicting background drift, and the $3 \times 3 \times 3$ conv feature decoder is sensitive to empty neighbours.

**Current state:**
- The fix (`fixed_empty=True`, setting all empty cells to $(1, \dots, 1)/\sqrt{k}$) is already implemented in the uncommitted working tree (`models/feature_branch.py`, `models/occupancy_vae.py`, `models/build.py`, `scripts/train_feature_ae.py`, `scripts/train_vae.py`, `tests/test_feature_branch.py`).
- `vino7_k8` and `fdyn_vino7_k8` were trained **before** this change.

**What to do:**
1. Run `pytest -q tests/test_feature_branch.py` and commit the `fixed_empty` changes.
2. Start a **new** Stage 1 AE run (cannot `--resume` old checkpoints; use a new `NAME`, e.g., `vino7_k8_fe`):
   ```bash
   sbatch --export=ALL,NAME=vino7_k8_fe,K=8 jobs/euler/05_train_feature_ae.sbatch
   ```
3. Re-export latents (`06_export.sbatch`), retrain feature dynamics (`07_train_feature_dynamics.sbatch`), and re-run evaluation (`08_eval.sbatch`).
4. Update `docs/feature_fusion/IMPLEMENTATION.md` (lines 69–70, which still describe the old zero-input empty-cell behaviour) and update `TRAINING.MD` with the new run's metrics once trained.

---

## 2. Fill in `/moving` and centred step-10 rollout numbers in `TRAINING.MD`

**Why it matters:**  
`TRAINING.MD` currently reports only raw cosine over `/all` voxels (`feat_cos_pred/all = 0.871` vs `feat_cos_persist_latent/all = 0.779`). Adding centred cosines and the `/moving` breakdown gives a complete picture of how well dynamics predicts actual motion rather than static background.

**What to do:**
1. From W&B run `d033bac9` (or `$EVAL/dyn_vino7_k8/summary.md` / `vino7_k8.json` on Euler), record step-10 values for:
   - `feat_cos_centred_pred/all` vs `feat_cos_centred_persist_latent/all` vs `feat_cos_centred_ae_recon/all`
   - `feat_cos_pred/moving` vs `feat_cos_persist_latent/moving` vs `feat_cos_ae_recon/moving`
   - `feat_cos_centred_pred/moving` vs `feat_cos_centred_persist_latent/moving` vs `feat_cos_centred_ae_recon/moving`
2. Paste them into the final section of `docs/feature_fusion/TRAINING.MD` (replacing the placeholder note).
3. *(Optional ablation)* Check whether passing `--renorm-feat` to `scripts/eval_feature_dynamics.py` (in `jobs/euler/08_eval.sbatch`) improves decoded cosine by rescaling predicted feature channels back to unit length before decoding, as the decoder saw during training.

---

## 3. Fix diagram script & regenerate `feature_fusion_scheme.png`

**File:** `docs/feature_fusion/make_feature_fusion_scheme.py`  
**Issues:**
- Line 68 / Line 113 write `$g = F - \mu$` where $F$ is the unnormalised per-cell mean, omitting the re-normalisation $t = F / \lVert F \rVert$.
- The diagram does not show that the feature branch input is the centred direction $g = t - \mu$ (not raw $F$) or the `fixed_empty` constant code in empty cells.

**What to do:**
1. Update the box labels in `docs/feature_fusion/make_feature_fusion_scheme.py`.
2. Regenerate the image:
   ```bash
   python docs/feature_fusion/make_feature_fusion_scheme.py docs/feature_fusion/feature_fusion_scheme.png
   ```

---

## 4. Two-model Option B rollout support in `WorldModel` (only if needed for interactive demo / inference)

**File:** `models/world_model.py`  
**Current state:**
- `WorldModel.decode_features()` (lines 196–206) already decodes VINO/Utonia features at predicted-occupied cells.
- `WorldModel.step()` (lines 169–180) only runs a **single** `CoarseDynamics3D` (`self.dyn`). It does not yet support Option B's two-model joint rollout (frozen 8-channel `geo` model + separate `8 + k`-channel `fdyn` model, as implemented in `scripts/train_feature_dynamics.py:joint_predict`).

**What to do (when wiring Option B into the interactive demo or downstream rollout code):**
1. Allow `WorldModel.__init__` to load an optional `feature_dynamics.pth` checkpoint alongside `dynamics.pth`.
2. In `WorldModel.step()`, when `self.fdyn` is present, call the `joint_predict` logic (predict geometry+colour with `self.dyn`, feed it into `self.fdyn`'s future slot with $\mathcal{N}(0, 1)$ in the feature channels, and concatenate the outputs).

---

## 5. Minor doc housekeeping

- Update `docs/feature_fusion/README.md` to list `TRAINING.MD` (and consider renaming `TRAINING.MD` → `TRAINING.md` to match the lowercase `.md` naming of the other docs in that folder).
