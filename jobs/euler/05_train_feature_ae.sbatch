#!/bin/bash
#SBATCH --job-name=f3d-featae
#SBATCH --account=ls_polle
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=6G
#SBATCH --time=04:00:00
#SBATCH --output=/cluster/home/bcoispeau/jobs/logs/%x-%j.out
# Feature branch only, on top of the frozen step-1 autoencoder. NAME, K (default vino7_k8, 8); INIT: the step-1 file.
#   sbatch --export=ALL,NAME=vino7_k8,K=8 jobs/euler/05_train_feature_ae.sbatch
# 4-hour jobs start much sooner on ls_polle; a job that hits the limit is continued with RESUME=1 (same NAME).
set -euo pipefail
source "${REPO:-$HOME/feature-3dws}/jobs/euler/env.sh"
NAME=${NAME:-vino7_k8} K=${K:-8} BETA=${BETA:-1.0} EPOCHS=${EPOCHS:-40} ITERS=${ITERS:-1000} SEED=${SEED:-0}
MODEL=${MODEL:-vino} ZOOM=${ZOOM:-7} INIT=${INIT:-$CK/ae_run_a/run/checkpoints/latest.pth}
EXTRA=()
[ "${RESUME:-0}" = 1 ] && EXTRA+=(--resume "$RUNS/$NAME/checkpoints/latest.pth")
nvidia-smi
python scripts/train_feature_ae.py --init-from "$INIT" --task $TASK --split-root "$DATA/droid_autolab_cup_in_bowl" \
    --features-root "$FEAT" --feature-model $MODEL --feature-zoom $ZOOM --feature-stats "$STATS/${MODEL}${ZOOM}.npz" \
    --feat-k $K --beta-feat $BETA --out-dir "$RUNS/$NAME" --n-epochs $EPOCHS --iters $ITERS --batch-size 8 \
    --num-workers 10 --seed $SEED --wandb-group feature-ae --wandb-tags $NAME "${EXTRA[@]}"
