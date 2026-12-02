#!/bin/bash
# One-time setup, on a login node (installs only, no compute). Run by hand: bash jobs/euler/00_setup.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
export UV_CACHE_DIR=$SCRATCH/.uv-cache
uv venv --python 3.11 "$VENV"
source "$VENV/bin/activate"
uv pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install spconv-cu121 gsplat lpips h5py av opencv-python-headless scipy wandb huggingface_hub pytest
python -c "import torch, spconv.pytorch, gsplat, lpips; print(torch.__version__, torch.version.cuda)"
