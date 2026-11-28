#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${ROOT_DIR}/.conda-env"

# PACE conda environments otherwise include ~/.local packages, which can
# silently replace the pinned OpenVLA stack with unrelated user packages.
export PYTHONNOUSERSITE=1
export XDG_CACHE_HOME="${ROOT_DIR}/.cache"
export PIP_CACHE_DIR="${ROOT_DIR}/.cache/pip"
export HF_HOME="${ROOT_DIR}/.cache/huggingface"
export TORCH_HOME="${ROOT_DIR}/.cache/torch"
export TRITON_CACHE_DIR="${ROOT_DIR}/.cache/triton"
export MPLCONFIGDIR="${ROOT_DIR}/.cache/matplotlib"
mkdir -p \
    "${PIP_CACHE_DIR}" \
    "${HF_HOME}" \
    "${TORCH_HOME}" \
    "${TRITON_CACHE_DIR}" \
    "${MPLCONFIGDIR}"

if ! command -v conda >/dev/null 2>&1; then
    echo "conda is required but was not found." >&2
    exit 1
fi

eval "$(conda shell.bash hook)"

if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
    conda create --yes --prefix "${ENV_DIR}" python=3.10.13 pip=24.0
fi

conda activate "${ENV_DIR}"
python -m pip install --upgrade \
    pip==24.0 \
    setuptools==69.5.1 \
    wheel==0.43.0 \
    backports.tarfile==1.2.0
python -m pip install \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0
python -m pip install -r "${ROOT_DIR}/requirements/stage_a.txt"

# The evaluator imports both pinned source checkouts directly, so its behavior
# is tied to the revisions recorded by scripts/bootstrap.sh rather than an
# independently installed package copy.
python -m pip uninstall --yes openvla libero >/dev/null 2>&1 || true

# OpenVLA's pinned evaluator requests Flash Attention 2 explicitly.
MAX_JOBS="${MAX_JOBS:-8}" python -m pip install --no-build-isolation flash-attn==2.5.5

python -m pip check
python - <<'PY'
import torch
import transformers
import flash_attn
import robosuite

print(f"torch={torch.__version__}")
print(f"transformers={transformers.__version__}")
print(f"flash_attn={flash_attn.__version__}")
print(f"robosuite={robosuite.__version__}")
print(f"cuda_runtime={torch.version.cuda}")
PY
