#!/bin/bash
#SBATCH --job-name=f3d-featstats
#SBATCH --account=ls_polle
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --time=06:00:00
#SBATCH --output=/cluster/home/bcoispeau/jobs/logs/%x-%j.out
# Mean target, PCA spectrum, references, integrity and alignment of the features with the 3DWS episodes. CPU only.
set -euo pipefail
source "${REPO:-$HOME/feature-3dws}/jobs/euler/env.sh"
MODEL=${MODEL:-vino} ZOOM=${ZOOM:-7}
python scripts/feature_stats.py --features-root "$FEAT" --feature-model $MODEL --feature-zoom $ZOOM --task $TASK \
    --data-root "$DATA" --out "$STATS/${MODEL}${ZOOM}.npz" --frames-per-episode 12 --check-alignment --align-frames 4
