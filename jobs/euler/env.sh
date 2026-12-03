# Shared settings of the Euler jobs. Source it at the top of every job: `source jobs/euler/env.sh`.
# Nothing secret lives here: the W&B key and the Hugging Face token come from your own environment (~/.bashrc or
# `wandb login --host ...`, `huggingface-cli login`), never from the repository.
module load stack/2024-06 gcc/12.2.0 cuda/12.8.0 2>/dev/null || true   # nvcc 12.8 for gsplat's first-use build (torch cu128)
module load eth_proxy 2>/dev/null || true   # compute nodes reach the internet (HF, W&B) only through the ETH proxy

export REPO=${REPO:-$HOME/feature-3dws}                       # this repository (code in $HOME)
export VENV=${VENV:-$HOME/venvs/feature3dws}                  # python env (00_setup.sh); in $HOME, safe from the scratch purge
export DATA=${DATA:-$SCRATCH/data_e17}                        # consolidated 3DWS data: $DATA/droid_autolab_cup_in_bowl/{train,val}
export SRC_DATA=${SRC_DATA:-$SCRATCH/darius_droid_autolab_cup_in_bowl}   # the data as downloaded (built at upstream 9152640)
export FEAT=${FEAT:-$SCRATCH/droid-cup-in-bowl-point-features}           # points/, vino/zoom_7/, (utonia/...)
export CK=${CK:-$SCRATCH/droid-3dws-checkpoints}              # ae_run_a/, dyn_100pct/ from research-cvg/droid-3dws-checkpoints
export STATS=${STATS:-$SCRATCH/feature3dws/stats}             # feature_stats outputs
export RUNS=${RUNS:-$SCRATCH/feature3dws/runs}                # training runs (checkpoints, metrics.jsonl)
export LAT=${LAT:-$SCRATCH/feature3dws/latents}               # exported latent sequences
export EVAL=${EVAL:-$SCRATCH/feature3dws/eval}                # evaluation outputs
export TASK=droid_cup_bowl
export HF_HUB_CACHE=${HF_HUB_CACHE:-$SCRATCH/hf_home/hub}           # downloads cache; the token stays in ~/.cache/huggingface
export WANDB_PROJECT=feature-3dws WANDB_ENTITY=bcoispeau-ethz
export WANDB_DIR=${WANDB_DIR:-$SCRATCH/feature3dws/wandb}
# W&B host (api.forge.coreweave.com) and key come from your wandb settings and ~/.netrc, not from here.

mkdir -p "$STATS" "$RUNS" "$LAT" "$EVAL" "$WANDB_DIR"
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"
cd "$REPO"
