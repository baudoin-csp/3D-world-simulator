#!/bin/bash
#SBATCH --job-name=f3d-ae
#SBATCH --account=ls_polle
#SBATCH --gpus=1
#SBATCH --gres=gpumem:40g
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --time=24:00:00
#SBATCH --output=/cluster/home/bcoispeau/jobs/logs/%x-%j.out
# Fine-tune from the step-1 autoencoder. NAME=control K=0 for the control; NAME=vino7_k8 K=8 for the feature model.
#   sbatch --export=ALL,NAME=control,K=0 jobs/euler/05_train_ae.sbatch
#   sbatch --export=ALL,NAME=vino7_k8,K=8,LAMBDA=1.0 jobs/euler/05_train_ae.sbatch
# A job that hits the time limit is continued with RESUME=1 (same NAME).
set -euo pipefail
source "$REPO/jobs/euler/env.sh"
NAME=${NAME:?} K=${K:-0} LAMBDA=${LAMBDA:-1.0} BETA=${BETA:-1.0} EPOCHS=${EPOCHS:-60} INIT=${INIT:-$CK/ae_run_a/run/checkpoints/latest.pth}
MODEL=${MODEL:-vino} ZOOM=${ZOOM:-7} SEED=${SEED:-0}
OUT=$RUNS/$NAME
EXTRA=()
if [ "$K" -gt 0 ]; then
  EXTRA+=(--feat-k $K --features-root "$FEAT" --feature-model $MODEL --feature-zoom $ZOOM --feature-stats "$STATS/${MODEL}${ZOOM}.npz"
          --lambda-feat $LAMBDA --beta-feat $BETA --lr-new 5e-4)
fi
if [ "${RESUME:-0}" = 1 ]; then EXTRA+=(--resume "$OUT/checkpoints/latest.pth"); else EXTRA+=(--init-from "$INIT"); fi
nvidia-smi
python scripts/train_vae.py --task $TASK --data-root "$DATA" --out-dir "$OUT" --recipe full \
    --n-epochs $EPOCHS --iters 500 --val-iters 40 --val-interval 5 --save-interval 10 \
    --phase-a 0 --phase-b 0 --wrist-start 0 --bg-init-eps 16 --lr 5e-5 --min-lr 1e-5 --warmup 2 --seed $SEED \
    --wandb-group $([ "$K" -gt 0 ] && echo feat-ae || echo control) --wandb-tags $NAME "${EXTRA[@]}"
