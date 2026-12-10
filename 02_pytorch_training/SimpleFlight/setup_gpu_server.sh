#!/usr/bin/env bash
# One-time setup of SimpleFlight (PyTorch simulator, no Isaac Sim) on the IIITD GPU server.
# Run from the SimpleFlight folder, on the login shell (NOT with gpurun -- installing needs no GPU):
#     bash setup_gpu_server.sh
# Needs internet access from the server (github.com, pypi.org, download.pytorch.org).
set -euo pipefail

ENV_NAME=simpleflight
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
DEPS_DIR="$REPO_DIR/third_party_src"

# ---------------------------------------------------------------- 1. conda
if ! command -v conda >/dev/null 2>&1; then
  if [ ! -x "$HOME/miniforge3/bin/conda" ]; then
    echo ">>> Installing Miniforge (conda) into ~/miniforge3 (no sudo needed)"
    wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/miniforge.sh
    bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"
    "$HOME/miniforge3/bin/conda" init bash
  fi
  export PATH="$HOME/miniforge3/bin:$PATH"
fi
eval "$(conda shell.bash hook)"

# ---------------------------------------------------------------- 2. python env
if ! conda env list | grep -qE "^${ENV_NAME}\s"; then
  conda create -y -n "$ENV_NAME" python=3.10
fi
conda activate "$ENV_NAME"

# C++ compiler is needed to build tensordict/torchrl extensions
if ! command -v g++ >/dev/null 2>&1; then
  echo ">>> g++ not found, installing a compiler inside the conda env"
  conda install -y -c conda-forge gxx_linux-64=11 gcc_linux-64=11
fi

# ---------------------------------------------------------------- 3. PyTorch for H100
# torch 2.0.1 built with CUDA 11.8 includes sm_90 (Hopper / H100) kernels.
# Your driver (610.x) is newer than CUDA 11.8 needs, which is fine.
pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
pip install "numpy<2" "setuptools<70" wheel ninja

# ---------------------------------------------------------------- 4. tensordict + torchrl (pinned)
mkdir -p "$DEPS_DIR"
cd "$DEPS_DIR"
if [ ! -d tensordict ]; then git clone https://github.com/pytorch/tensordict.git; fi
cd tensordict
git checkout -f 37e66d1          # Aug 3 2023, version 0.1.2 (matches the README's 0.1.2+5e6205c era)
git apply "$REPO_DIR/h100_port/tensordict_skip_none.patch" 2>/dev/null || echo "(patch already applied)"
pip install -e . --no-build-isolation
cd "$DEPS_DIR"
if [ ! -d torchrl ]; then git clone https://github.com/pytorch/rl.git torchrl; fi
cd torchrl
git checkout -f e39e701          # exact commit named in the SimpleFlight README
pip install -e . --no-build-isolation

# ---------------------------------------------------------------- 5. SimpleFlight itself
cd "$REPO_DIR"
pip install "hydra-core>=1.3,<1.4" "omegaconf>=2.3,<2.4" "wandb==0.15.12" setproctitle tqdm einops \
            moviepy imageio plotly matplotlib pyyaml
pip install -e . --no-deps

# ---------------------------------------------------------------- 6. check
python -W ignore - <<'EOF'
import torch, tensordict, torchrl
print("torch", torch.__version__, "| CUDA build", torch.version.cuda, "| archs", torch.cuda.get_arch_list() if torch.cuda.is_available() else "(no GPU visible from login shell - normal, use gpurun)")
from omni_drones.envs.torch_sim import Track
from omni_drones.learning import MAPPOPolicy
print("SimpleFlight PyTorch simulator imports OK")
EOF
echo
echo "Setup done. Next:  conda activate $ENV_NAME && cd $REPO_DIR/scripts"
echo "Then follow README_H100.md (test the authors' model, then train)."
