#!/usr/bin/env bash
#SBATCH --job-name=ff-ae
#SBATCH --account=ls_polle
#SBATCH --gpus=rtx_4090:1
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=8G
#SBATCH --time=12:00:00
#SBATCH --output=/cluster/home/bcoispeau/jobs/logs/feature_fusion/%x-%j.out

set -euo pipefail

source "${REPO:-$HOME/3D-world-simulator}/experiments/feature_fusion/jobs/env.sh"

CONFIG=${CONFIG:-experiments/feature_fusion/configs/runs/ae/ae__no_fusion__droid_cup_bowl__vino_zoom7_k8__seed42.yaml}

SET_ARGS=()
if [[ -n "${OVERRIDES:-}" ]]; then
    read -r -a _ovr <<< "$OVERRIDES"
    SET_ARGS=(--set "${_ovr[@]}")
fi

RUN_NAME=$(python experiments/feature_fusion/scripts/config_utils.py --config "$CONFIG" ${SET_ARGS[@]+"${SET_ARGS[@]}"} --query run_name)
REL_EXP_DIR=$(python experiments/feature_fusion/scripts/config_utils.py --config "$CONFIG" ${SET_ARGS[@]+"${SET_ARGS[@]}"} --query rel_exp_dir)
DATASET=$(python experiments/feature_fusion/scripts/config_utils.py --config "$CONFIG" ${SET_ARGS[@]+"${SET_ARGS[@]}"} --query dataset)
RUN_DIR="$EXP_ROOT/$REL_EXP_DIR"

RESUME_ARGS=()
if [[ "${RESUME:-0}" == "1" && -f "$RUN_DIR/checkpoints/latest.pth" ]]; then
    RESUME_ARGS=(--resume "$RUN_DIR/checkpoints/latest.pth")
fi

echo "[ff-ae] RUN_NAME=$RUN_NAME"
echo "[ff-ae] RUN_DIR=$RUN_DIR"
nvidia-smi

python experiments/feature_fusion/scripts/train_ae.py \
    --config "$CONFIG" \
    ${SET_ARGS[@]+"${SET_ARGS[@]}"} \
    ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"}

if [[ "${SKIP_EXPORT:-0}" != "1" ]]; then
    for s in train val; do
        python scripts/export_latents.py \
            --vae-ckpt "$RUN_DIR/checkpoints/best.pth" \
            --packed-dir "$DATA/$DATASET/$s" \
            --out-dir "$LAT/$RUN_NAME/$s" \
            --features-root "$FEAT"
    done
fi

if [[ "${SKIP_UPLOAD:-0}" != "1" ]]; then
    python experiments/feature_fusion/scripts/upload_hf.py --mode ae --config "$CONFIG" ${SET_ARGS[@]+"${SET_ARGS[@]}"}
fi
