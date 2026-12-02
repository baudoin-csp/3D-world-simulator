#!/bin/bash
#SBATCH --job-name=f3d-dyn
#SBATCH --account=ls_polle
#SBATCH --gpus=1
#SBATCH --gres=gpumem:24g
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --time=24:00:00
#SBATCH --output=/cluster/home/bcoispeau/jobs/logs/%x-%j.out
# Dynamics on the latents of run LATENTS. Warm start from dyn_100pct: --init for 8 channels, --init-expand for 8 + k.
#   sbatch --export=ALL,NAME=dyn_control,LATENTS=control jobs/euler/07_train_dynamics.sbatch
#   sbatch --export=ALL,NAME=dyn_vino7_k8,LATENTS=vino7_k8,WF=0.3 jobs/euler/07_train_dynamics.sbatch
set -euo pipefail
source "$REPO/jobs/euler/env.sh"
NAME=${NAME:?} LATENTS=${LATENTS:?} WF=${WF:-0.3} EPOCHS=${EPOCHS:-150} SEED=${SEED:-0}
INIT=${INIT:-$CK/dyn_100pct/run/checkpoints/latest.pth}
OUT=$RUNS/$NAME
C=$(python -c "import h5py,glob; f=h5py.File(sorted(glob.glob('$LAT/$LATENTS/train/*.h5'))[0]); print(int(f.attrs['z_shape'][0]))")
if [ "${RESUME:-0}" = 1 ]; then START=(--resume "$OUT/checkpoints/latest.pth")
elif [ "$C" -gt 8 ]; then START=(--init-expand "$INIT"); else START=(--init "$INIT"); fi
nvidia-smi
python scripts/train_dynamics.py --latent-dir "$LAT/$LATENTS/train" --val-latent-dir "$LAT/$LATENTS/val" --out-dir "$OUT" \
    --n-history 8 --ar-schedule 1 2 4 6 8 10 --ar-schedule-epochs 10 20 30 40 50 $EPOCHS --iters 500 --val-iters 40 \
    --lr 8e-5 --group-weights 1 1 $WF --seed $SEED "${START[@]}" --wandb-group dynamics --wandb-tags $NAME
