#!/usr/bin/env bash
# One-time setup on the BRAC DGX Spark (ARM64 CPU, NVIDIA GB10 GPU, 128 GB unified memory, CUDA 13).
#
#   bash setup/setup_spark.sh            # auto: reuse the container's PyTorch if there is one, else install it
#
# Two ways to run it (both end with the same .venv inside the repo):
#  A) Recommended (NVIDIA's own playbooks use it): inside the NGC PyTorch container, with the repo and the model
#     folder mounted, e.g.
#        docker run --gpus all -it --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
#          -v "$HOME/dialect-mh:/work" -v "$HOME/dmh_models:/models" -e DMH_MODELS=/models -w /work \
#          nvcr.io/nvidia/pytorch:25.11-py3
#        bash setup/setup_spark.sh
#     The venv is created with --system-site-packages, so it uses the container's PyTorch; it lives in /work/.venv
#     and survives the container (next session: start the container again and `source .venv/bin/activate`).
#  B) No container: a plain venv; PyTorch comes from the official cu130 aarch64 wheels.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PY=${PYTHON:-python3}

have_cuda_torch() { "$PY" - <<'EOF' 2>/dev/null
import torch, sys
sys.exit(0 if torch.cuda.is_available() else 1)
EOF
}

if [ ! -d .venv ]; then
  if have_cuda_torch; then
    echo "== PyTorch with CUDA found ($("$PY" -c 'import torch; print(torch.__version__)')): venv reuses it"
    "$PY" -m venv --system-site-packages .venv
  else
    echo "== no CUDA PyTorch here: plain venv + PyTorch cu130 wheels"
    "$PY" -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu130
  fi
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip wheel
python -m pip install -r setup/requirements-spark.txt
# The NGC image ships torchao; an old torchao breaks peft's LoRA path (community report). We do not use it.
python -m pip uninstall -y torchao >/dev/null 2>&1 || true

# Qwen3.5 needs transformers 5.x. Installed next to the main stack and switched on per process with
# POC_PYLIBS=.pylibs5 (exactly how the Windows run did it). Versions = the Windows .pylibs5.
if [ ! -d .pylibs5/transformers ]; then
  python -m pip install --no-deps --target .pylibs5 \
    transformers==5.22.2 tokenizers==0.23.3 huggingface_hub==1.33.0 peft==0.21.2 safetensors==0.8.0 \
    hf_xet==1.8.0 typer==0.28.0 shellingham==1.5.4 annotated_doc==0.0.5 regex
fi

# Optional: the official BanglaT5 text normaliser (MT baselines). Without it a built-in NFKC fallback is used.
python -m pip install "git+https://github.com/csebuetnlp/normalizer" || echo "(normaliser not installed: NFKC fallback)"

[ -f .env ] || { cp .env.example .env; echo "== created .env from .env.example: add HF_TOKEN_POC=<token> (gated models)"; }
mkdir -p "${DMH_MODELS:-$HOME/dmh_models}"
python setup/check_env.py
echo "== setup done. Next: source .venv/bin/activate && bash run_all.sh smoke"
