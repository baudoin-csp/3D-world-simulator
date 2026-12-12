#!/usr/bin/env bash
# Shared cluster environment for feature_fusion jobs (strictly isolated under $SCRATCH/feature_fusion).

module load stack/2024-06 gcc/12.2.0 cuda/12.8.0 2>/dev/null || true
module load eth_proxy 2>/dev/null || true

export REPO=${REPO:-$HOME/3D-world-simulator}
export VENV=${VENV:-$HOME/venvs/feature3dws}

# Read-only input roots
export DATA=${DATA:-$SCRATCH/data_e17}
export FEAT=${FEAT:-$SCRATCH/droid-cup-in-bowl-point-features}
export BASE_CKPT=${BASE_CKPT:-$SCRATCH/droid-3dws-checkpoints}

# Isolated output & cache roots
export EXP_ROOT=${EXP_ROOT:-$SCRATCH/feature_fusion}
export LAT=${LAT:-$EXP_ROOT/latents}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$SCRATCH/hf_home/hub}

# W&B & Matplotlib configuration
export WANDB_PROJECT=${WANDB_PROJECT:-feature-3dws}
export WANDB_ENTITY=${WANDB_ENTITY:-bcoispeau-ethz}
export WANDB_DIR=${WANDB_DIR:-$EXP_ROOT/wandb}
export MPLCONFIGDIR=${MPLCONFIGDIR:-$EXP_ROOT/.matplotlib}

export PYTHONPATH="$REPO:${PYTHONPATH:-}"

mkdir -p "$EXP_ROOT" "$LAT" "$WANDB_DIR" "$MPLCONFIGDIR" "$HOME/jobs/logs/feature_fusion"

if [[ -f "$VENV/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$VENV/bin/activate"
fi

cd "$REPO"
