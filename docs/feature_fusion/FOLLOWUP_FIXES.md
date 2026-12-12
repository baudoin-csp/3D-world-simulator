# Follow-up Fixes & Retraining Checklist

Remaining items from the audit of `DESIGN.md` and `TRAINING.MD` that require Euler training/evaluation runs or minor doc housekeeping.

---

## 1. Finish the `vino7_k8_fixed_empty` pipeline on Euler (Stages 5–7)

**Why it matters:**  
In the original `vino7_k8` run, empty voxels (~96% of the $64 \times 64 \times 32$ grid) passed through `FeatureEncoderBranch.head`'s `GroupNorm` with zero input, causing frame-to-frame empty-cell drift.

**Current state:**
- `fixed_empty=True` is committed on `feature-branch` (`a88b89a`).
- **Stage 1 AE (`vino7_k8_fixed_empty`) is already finished** on Euler (W&B run `69dea11a`, `/cluster/scratch/bcoispeau/feature3dws/runs/vino7_k8_fixed_empty`): 40 epochs, `val/loss = 0.2737`, `val/cos = 0.923`, `val/cos_centred = 0.874`.
- **Stages 5–7 (export latents, feature dynamics, evaluation) have not been logged yet.**

**What to do on Euler:**
1. Pull `feature-branch` (to pick up the improved fixed-horizon all-episode dynamics validation) and verify `$RUNS/vino7_k8_fixed_empty/checkpoints/best.pth` is still on `$SCRATCH` (watch the 15-day scratch purge).
2. Export latents (if `$LAT/vino7_k8_fixed_empty/{train,val}` does not already exist):
   ```bash
   E=$(sbatch --parsable --export=ALL,NAME=vino7_k8_fixed_empty jobs/euler/06_export.sbatch)
   ```
3. Train feature dynamics (chained after export):
   ```bash
   D=$(sbatch --parsable --dependency=afterok:$E --export=ALL,NAME=fdyn_vino7_k8_fixed_empty,LATENTS=vino7_k8_fixed_empty jobs/euler/07_train_feature_dynamics.sbatch)
   ```
4. Evaluate (chained after dynamics):
   ```bash
   sbatch --dependency=afterok:$D --export=ALL,FEATRUN=vino7_k8_fixed_empty jobs/euler/08_eval.sbatch
   ```
5. Update `docs/feature_fusion/IMPLEMENTATION.md` (lines 69–70, old empty-cell description) and `TRAINING.MD` with the new run's metrics once done.

---

## 2. Optional evaluation ablation (`--renorm-feat`)

- Check whether passing `--renorm-feat` to `scripts/eval_feature_dynamics.py` (in `jobs/euler/08_eval.sbatch`) improves decoded cosine by rescaling predicted feature channels back to unit length before decoding, as the decoder saw during training.

---

## 3. Minor doc housekeeping

- Update `docs/feature_fusion/README.md` to list `TRAINING.MD` (and consider renaming `TRAINING.MD` → `TRAINING.md` to match the lowercase `.md` naming of the other docs in that folder).
