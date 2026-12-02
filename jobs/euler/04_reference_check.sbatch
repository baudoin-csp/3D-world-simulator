#!/bin/bash
#SBATCH --job-name=f3d-refcheck
#SBATCH --account=ls_polle
#SBATCH --gpus=a100-pcie-40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --time=04:00:00
#SBATCH --output=/cluster/home/bcoispeau/jobs/logs/%x-%j.out
# Step 1: the colleague's checkpoints with this code. AE metrics of best and latest; validation latents of both; the
# dynamics model on each, to find the AE file its training latents came from.
set -euo pipefail
source "${REPO:-$HOME/feature-3dws}/jobs/euler/env.sh"
nvidia-smi
python -m pytest -q tests/test_feature_branch.py -p no:cacheprovider   # includes the GPU-only gradient test
AE=$CK/ae_run_a/run/checkpoints DYN=$CK/dyn_100pct/run/checkpoints
python scripts/eval_feature_ae.py --task $TASK --data-root "$DATA" --out "$EVAL/ref_ae" \
    --run ref_latest=$AE/latest.pth --run ref_best=$AE/best.pth --wandb-group ref-check
for f in latest best; do
  python scripts/export_latents.py --vae-ckpt $AE/$f.pth --packed-dir "$DATA/droid_autolab_cup_in_bowl/val" --out-dir "$LAT/ref_$f/val"
done
python scripts/eval_feature_dynamics.py --task $TASK --out "$EVAL/ref_dyn" --wandb-group ref-check \
    --model dyn_on_latest=$LAT/ref_latest/val,$DYN/latest.pth,$AE/latest.pth \
    --model dyn_on_best=$LAT/ref_best/val,$DYN/latest.pth,$AE/best.pth
