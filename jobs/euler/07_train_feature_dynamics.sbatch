#!/bin/bash
#SBATCH --job-name=f3d-fdyn
#SBATCH --account=ls_polle
#SBATCH --gpus=a100-pcie-40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --time=24:00:00
#SBATCH --output=/cluster/home/bcoispeau/jobs/logs/%x-%j.out
# Feature dynamics model next to the frozen dyn_100pct, on the latents of feature run LATENTS.
#   sbatch --export=ALL,NAME=fdyn_vino7_k8,LATENTS=vino7_k8 jobs/euler/07_train_feature_dynamics.sbatch
set -euo pipefail
source "${REPO:-$HOME/feature-3dws}/jobs/euler/env.sh"
NAME=${NAME:?} LATENTS=${LATENTS:?} EPOCHS=${EPOCHS:-150} SEED=${SEED:-0}
GEO=${GEO:-$CK/dyn_100pct/run/checkpoints/latest.pth}
START=(--init-expand "$GEO")
[ "${RESUME:-0}" = 1 ] && START=(--resume "$RUNS/$NAME/checkpoints/latest.pth")
nvidia-smi
python scripts/train_feature_dynamics.py --latent-dir "$LAT/$LATENTS/train" --val-latent-dir "$LAT/$LATENTS/val" \
    --geo-model "$GEO" --out-dir "$RUNS/$NAME" --n-history 8 --ar-schedule 1 2 4 6 8 10 \
    --ar-schedule-epochs 10 20 30 40 50 $EPOCHS --iters 500 --val-iters 40 --seed $SEED "${START[@]}" \
    --wandb-group feature-dynamics --wandb-tags $NAME
