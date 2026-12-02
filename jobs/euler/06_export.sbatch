#!/bin/bash
#SBATCH --job-name=f3d-export
#SBATCH --account=ls_polle
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --time=12:00:00
#SBATCH --output=/cluster/home/bcoispeau/jobs/logs/%x-%j.out
# Latent sequences of every train and val episode with a frozen autoencoder: NAME=<run> (CKPT defaults to its best.pth).
set -euo pipefail
source "${REPO:-$HOME/feature-3dws}/jobs/euler/env.sh"
NAME=${NAME:?} CKPT=${CKPT:-$RUNS/$NAME/checkpoints/best.pth}
for s in train val; do
  python scripts/export_latents.py --vae-ckpt "$CKPT" --packed-dir "$DATA/droid_autolab_cup_in_bowl/$s" \
      --out-dir "$LAT/$NAME/$s" --features-root "$FEAT"
done
