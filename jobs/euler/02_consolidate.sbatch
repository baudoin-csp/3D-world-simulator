#!/bin/bash
#SBATCH --job-name=f3d-consolidate
#SBATCH --account=ls_polle
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4G
#SBATCH --time=08:00:00
#SBATCH --output=/cluster/home/bcoispeau/jobs/logs/%x-%j.out
# Self-contained episodes for this code base (e17a08a) from the downloaded data (built at 9152640). Nothing in SRC_DATA changes.
set -euo pipefail
source "${REPO:-$HOME/feature-3dws}/jobs/euler/env.sh"
python scripts/consolidate_droid.py --root "$SRC_DATA" --out "$DATA/droid_autolab_cup_in_bowl" --workers 16 --verify
