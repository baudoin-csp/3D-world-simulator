#!/bin/bash
# One-time setup, on a login node (installs only, no compute): bash jobs/euler/00_setup.sh
# Upstream's environment (environment.yml) with pip wheels: torch 2.11 cu128, spconv cu126, gsplat 1.5.3 (built on first
# use with the cuda/12.8.0 module). Avoid Blackwell GPUs (rtx_pro_*): the spconv wheels have no kernels for them.
set -euo pipefail
export UV_CACHE_DIR=$SCRATCH/.uv-cache
V=${VENV:-$HOME/venvs/feature3dws}
uv venv --python 3.10 "$V"
uv pip install --python "$V/bin/python" torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$V/bin/python" numpy==2.2.6 h5py==3.16.0 av opencv-python-headless==5.0.0.93 einops==0.8.2 \
    lpips==0.1.4 gsplat==1.5.3 scipy==1.15.3 spconv-cu126==2.3.8 transforms3d==0.4.2 tqdm pytest huggingface_hub wandb ninja
"$V/bin/python" -c "import torch, spconv.pytorch, lpips, h5py, av, cv2, wandb, scipy; print('OK', torch.__version__, torch.version.cuda)"
