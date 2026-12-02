# Shared settings of the Euler jobs. Source it at the top of every job: `source jobs/euler/env.sh`.
# Nothing secret lives here: the W&B key and the Hugging Face token come from your own environment (~/.bashrc or
# `wandb login --host ...`, `huggingface-cli login`), never from the repository.
module load stack/2024-06 cuda/12.1.1 2>/dev/null || true   # check with `module spider cuda` once

export REPO=${REPO:-$HOME/feature-3dws}                       # this repository (code in $HOME)
export VENV=${VENV:-$SCRATCH/venvs/feature3dws}               # python env with torch, spconv, gsplat (00_setup.sh)
export DATA=${DATA:-$SCRATCH/data_e17}                        # consolidated 3DWS data: $DATA/droid_autolab_cup_in_bowl/{train,val}
export SRC_DATA=${SRC_DATA:-$SCRATCH/darius_droid_autolab_cup_in_bowl}   # the data as downloaded (built at upstream 9152640)
export FEAT=${FEAT:-$SCRATCH/droid-cup-in-bowl-point-features}           # points/, vino/zoom_7/, (utonia/...)
export CK=${CK:-$SCRATCH/droid-3dws-checkpoints}              # ae_run_a/, dyn_100pct/ from research-cvg/droid-3dws-checkpoints
export STATS=${STATS:-$SCRATCH/feature3dws/stats}             # feature_stats outputs
export RUNS=${RUNS:-$SCRATCH/feature3dws/runs}                # training runs (checkpoints, metrics.jsonl)
export LAT=${LAT:-$SCRATCH/feature3dws/latents}               # exported latent sequences
export EVAL=${EVAL:-$SCRATCH/feature3dws/eval}                # evaluation outputs
export TASK=droid_cup_bowl
export HF_HOME=${HF_HOME:-$SCRATCH/hf_home}
export WANDB_PROJECT=feature-3dws WANDB_ENTITY=bcoispeau-ethz
export WANDB_DIR=${WANDB_DIR:-$SCRATCH/feature3dws/wandb}
# The CoreWeave-hosted W&B instance: set WANDB_BASE_URL (its API host) and WANDB_API_KEY in ~/.bashrc, not here.
[ -n "${WANDB_BASE_URL:-}" ] || echo "[env] WANDB_BASE_URL is not set: runs would go to wandb.ai (or set WANDB_MODE=disabled)" >&2

mkdir -p "$STATS" "$RUNS" "$LAT" "$EVAL" "$WANDB_DIR"
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"
cd "$REPO"
