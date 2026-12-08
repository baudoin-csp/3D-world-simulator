#!/bin/bash
#SBATCH --job-name=f3d-eval
#SBATCH --account=ls_polle
#SBATCH --gpus=a100-pcie-40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --time=04:00:00
#SBATCH --output=/cluster/home/bcoispeau/jobs/logs/%x-%j.out
# Questions 1-6 on the fixed validation frames: the reference and the feature model (AE, then dynamics).
set -euo pipefail
source "${REPO:-$HOME/feature-3dws}/jobs/euler/env.sh"
FEATRUN=${FEATRUN:-vino7_k8} MODEL=${MODEL:-vino} ZOOM=${ZOOM:-7}
AE=$CK/ae_run_a/run/checkpoints DYN=$CK/dyn_100pct/run/checkpoints
python scripts/eval_feature_ae.py --task $TASK --data-root "$DATA" --features-root "$FEAT" \
    --feature-stats "$STATS/${MODEL}${ZOOM}.npz" --out "$EVAL/ae_$FEATRUN" --wandb-group eval \
    --run reference=$AE/latest.pth --run $FEATRUN=$RUNS/$FEATRUN/checkpoints/best.pth
python scripts/eval_feature_dynamics.py --task $TASK --features-root "$FEAT" --out "$EVAL/dyn_$FEATRUN" --wandb-group eval \
    --model reference=$LAT/ref_latest/val,$DYN/latest.pth,$AE/latest.pth \
    --model $FEATRUN=$LAT/$FEATRUN/val,$DYN/latest.pth,$RUNS/$FEATRUN/checkpoints/best.pth,$RUNS/fdyn_$FEATRUN/checkpoints/best.pth
