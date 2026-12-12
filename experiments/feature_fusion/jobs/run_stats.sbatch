#!/usr/bin/env bash
#SBATCH --job-name=ff-stats
#SBATCH --account=ls_polle
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --time=02:00:00
#SBATCH --output=/cluster/home/bcoispeau/jobs/logs/feature_fusion/%x-%j.out

set -euo pipefail

source "${REPO:-$HOME/3D-world-simulator}/experiments/feature_fusion/jobs/env.sh"

CONFIG=${CONFIG:-experiments/feature_fusion/configs/runs/ae/ae__no_fusion__droid_cup_bowl__vino_zoom7_k8__seed42.yaml}

SET_ARGS=()
if [[ -n "${OVERRIDES:-}" ]]; then
    read -r -a _ovr <<< "$OVERRIDES"
    SET_ARGS=(--set "${_ovr[@]}")
fi

echo "[ff-stats] CONFIG=$CONFIG"
python experiments/feature_fusion/scripts/feature_stats.py --config "$CONFIG" ${SET_ARGS[@]+"${SET_ARGS[@]}"}

if [[ "${SKIP_UPLOAD:-0}" != "1" ]]; then
    python experiments/feature_fusion/scripts/upload_hf.py --mode stats --config "$CONFIG" ${SET_ARGS[@]+"${SET_ARGS[@]}"}
fi
