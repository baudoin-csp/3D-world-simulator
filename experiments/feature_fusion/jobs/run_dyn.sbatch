#!/usr/bin/env bash
#SBATCH --job-name=ff-dyn
#SBATCH --account=ls_polle
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=8G
#SBATCH --time=24:00:00
#SBATCH --output=/cluster/home/bcoispeau/jobs/logs/feature_fusion/%x-%j.out

set -euo pipefail

source "${REPO:-$HOME/3D-world-simulator}/experiments/feature_fusion/jobs/env.sh"

CONFIG=${CONFIG:-experiments/feature_fusion/configs/runs/dyn/dyn__no_fusion__droid_cup_bowl__vino_zoom7_k8__seed42.yaml}

SET_ARGS=()
if [[ -n "${OVERRIDES:-}" ]]; then
    read -r -a _ovr <<< "$OVERRIDES"
    SET_ARGS=(--set "${_ovr[@]}")
fi

RUN_NAME=$(python experiments/feature_fusion/scripts/config_utils.py --config "$CONFIG" ${SET_ARGS[@]+"${SET_ARGS[@]}"} --query run_name)
REL_EXP_DIR=$(python experiments/feature_fusion/scripts/config_utils.py --config "$CONFIG" ${SET_ARGS[@]+"${SET_ARGS[@]}"} --query rel_exp_dir)
PARENT_AE_RUN=$(python experiments/feature_fusion/scripts/config_utils.py --config "$CONFIG" ${SET_ARGS[@]+"${SET_ARGS[@]}"} --query parent_ae_run)
REL_PARENT_AE_DIR=$(python experiments/feature_fusion/scripts/config_utils.py --config "$CONFIG" ${SET_ARGS[@]+"${SET_ARGS[@]}"} --query rel_parent_ae_dir)
DATASET=$(python experiments/feature_fusion/scripts/config_utils.py --config "$CONFIG" ${SET_ARGS[@]+"${SET_ARGS[@]}"} --query dataset)
RUN_DIR="$EXP_ROOT/$REL_EXP_DIR"

AE_CKPT=${PARENT_AE_CKPT:-$EXP_ROOT/$REL_PARENT_AE_DIR/checkpoints/best.pth}
if [[ ! -f "$AE_CKPT" ]]; then
    echo "[ff-dyn] ERROR: parent AE checkpoint not found: $AE_CKPT" >&2
    exit 1
fi

if [[ "${SKIP_EXPORT:-0}" != "1" ]]; then
    for s in train val; do
        if ! compgen -G "$LAT/$PARENT_AE_RUN/$s/episode_*_latents.h5" > /dev/null; then
            echo "[ff-dyn] exporting missing $s latents for $PARENT_AE_RUN..."
            python scripts/export_latents.py \
                --vae-ckpt "$AE_CKPT" \
                --packed-dir "$DATA/$DATASET/$s" \
                --out-dir "$LAT/$PARENT_AE_RUN/$s" \
                --features-root "$FEAT"
        fi
    done
fi

EXTRA_ARGS=()
if [[ -n "${PARENT_AE_CKPT:-}" ]]; then
    EXTRA_ARGS+=(--parent-ae-ckpt "$PARENT_AE_CKPT")
fi
if [[ "${EVAL_ONLY:-0}" == "1" ]]; then
    # Early stop: skip remaining epochs, run final best.pth eval/videos/plots (+ HF upload) in the same run dir.
    if [[ ! -f "$RUN_DIR/checkpoints/latest.pth" || ! -f "$RUN_DIR/checkpoints/best.pth" ]]; then
        echo "[ff-dyn] ERROR: EVAL_ONLY=1 needs latest.pth and best.pth in $RUN_DIR/checkpoints" >&2
        exit 1
    fi
    EXTRA_ARGS+=(--resume "$RUN_DIR/checkpoints/latest.pth" --eval-only)
elif [[ "${RESUME:-0}" == "1" && -f "$RUN_DIR/checkpoints/latest.pth" ]]; then
    EXTRA_ARGS+=(--resume "$RUN_DIR/checkpoints/latest.pth")
fi

echo "[ff-dyn] RUN_NAME=$RUN_NAME"
echo "[ff-dyn] RUN_DIR=$RUN_DIR"
echo "[ff-dyn] PARENT_AE_RUN=$PARENT_AE_RUN"
echo "[ff-dyn] PARENT_AE_CKPT=$AE_CKPT"
nvidia-smi

python experiments/feature_fusion/scripts/train_dyn.py \
    --config "$CONFIG" \
    ${SET_ARGS[@]+"${SET_ARGS[@]}"} \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

if [[ "${SKIP_UPLOAD:-0}" != "1" ]]; then
    python experiments/feature_fusion/scripts/upload_hf.py --mode dyn --config "$CONFIG" ${SET_ARGS[@]+"${SET_ARGS[@]}"}
fi
