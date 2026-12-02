#!/bin/bash
#SBATCH --job-name=f3d-download
#SBATCH --account=ls_polle
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --time=08:00:00
#SBATCH --output=/cluster/home/bcoispeau/jobs/logs/%x-%j.out
# Features (points + VINO zoom 7, about 115 GB) and the two starting checkpoints. Needs your HF token in the environment.
# $SCRATCH files older than 15 days are purged: download close to use.
set -euo pipefail
source "${REPO:-$HOME/feature-3dws}/jobs/euler/env.sh"
python - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download("research-cvg/droid-cup-in-bowl-point-features", repo_type="dataset", local_dir=os.environ["FEAT"],
                  allow_patterns=["points/*", "vino/zoom_7/*", "*.json", "*.md"], max_workers=8)
snapshot_download("research-cvg/droid-3dws-checkpoints", local_dir=os.environ["CK"],
                  allow_patterns=["ae_run_a/*", "dyn_100pct/*"], max_workers=4)
PY
du -sh "$FEAT"/* "$CK"/*
