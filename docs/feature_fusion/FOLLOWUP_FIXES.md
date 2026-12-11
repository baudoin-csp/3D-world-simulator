# Follow-up Fixes & Retraining Checklist

Remaining items from the audit of `DESIGN.md` and `TRAINING.MD` that require Euler training/evaluation runs or minor doc housekeeping.

---

## 1. Retrain with `fixed_empty=True` on Euler

**Why it matters:**  
In the original `vino7_k8` run, empty voxels (~96% of the $64 \times 64 \times 32$ grid) passed through `FeatureEncoderBranch.head`'s `GroupNorm` with zero input. Because `GroupNorm` statistics depend on the occupied voxels in each frame, the empty-cell latent vector drifted from frame to frame. The dynamics model then wasted capacity predicting background drift, and the $3 \times 3 \times 3$ conv feature decoder is sensitive to empty neighbours.

**Current state:**
- `fixed_empty=True` (setting all empty cells to $(1, \dots, 1)/\sqrt{k}$) is already committed on `feature-branch` (`a88b89a`).
- `vino7_k8` and `fdyn_vino7_k8` were trained **before** this change.

**What to do:**
1. Pull `feature-branch` on Euler and run `pytest -q tests/test_feature_branch.py`.
2. Start a **new** Stage 1 AE run (cannot `--resume` old checkpoints; use a new `NAME`, e.g., `vino7_k8_fe`):
   ```bash
   sbatch --export=ALL,NAME=vino7_k8_fe,K=8 jobs/euler/05_train_feature_ae.sbatch
   ```
3. Re-export latents (`06_export.sbatch`), retrain feature dynamics (`07_train_feature_dynamics.sbatch`), and re-run evaluation (`08_eval.sbatch`).
4. Update `docs/feature_fusion/IMPLEMENTATION.md` (lines 69–70, which still describe the old zero-input empty-cell behaviour) and update `TRAINING.MD` with the new run's metrics once trained.

---

## 2. Optional evaluation ablation (`--renorm-feat`)

- Check whether passing `--renorm-feat` to `scripts/eval_feature_dynamics.py` (in `jobs/euler/08_eval.sbatch`) improves decoded cosine by rescaling predicted feature channels back to unit length before decoding, as the decoder saw during training.

---

## 3. Minor doc housekeeping

- Update `docs/feature_fusion/README.md` to list `TRAINING.MD` (and consider renaming `TRAINING.MD` → `TRAINING.md` to match the lowercase `.md` naming of the other docs in that folder).
