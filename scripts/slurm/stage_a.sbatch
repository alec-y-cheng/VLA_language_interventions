#!/bin/bash
#SBATCH --job-name=vla_stage_a
#SBATCH --partition=coc-gpu
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --gres=gpu:l40s:1
#SBATCH --constraint=L40S
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:20:00
#SBATCH --output=logs/stage_a_%j.out

set -euo pipefail

ROOT_DIR=${SLURM_SUBMIT_DIR:?Submit this job from the repository root}
cd "${ROOT_DIR}"

module load cuda/12.1.1
eval "$(conda shell.bash hook)"
conda activate "${ROOT_DIR}/.conda-env"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false

# The user's ICE quota cannot hold a 15 GB checkpoint. Keep all disposable
# model/compiler caches on the allocated compute node and clean them on exit.
NODE_CACHE_ROOT=$(mktemp -d "/tmp/vla_stage_a_${SLURM_JOB_ID}.XXXXXX")
trap 'rm -rf -- "${NODE_CACHE_ROOT}"' EXIT
export XDG_CACHE_HOME="${NODE_CACHE_ROOT}"
export PIP_CACHE_DIR="${NODE_CACHE_ROOT}/pip"
export HF_HOME="${NODE_CACHE_ROOT}/huggingface"
export TORCH_HOME="${NODE_CACHE_ROOT}/torch"
export TRITON_CACHE_DIR="${NODE_CACHE_ROOT}/triton"
export CUDA_CACHE_PATH="${NODE_CACHE_ROOT}/nv/ComputeCache"
export MPLCONFIGDIR="${NODE_CACHE_ROOT}/matplotlib"
export LIBERO_CONFIG_PATH="${ROOT_DIR}/.libero"

mkdir -p \
    "${HF_HOME}" \
    "${PIP_CACHE_DIR}" \
    "${TORCH_HOME}" \
    "${TRITON_CACHE_DIR}" \
    "${CUDA_CACHE_PATH}" \
    "${MPLCONFIGDIR}" \
    "${LIBERO_CONFIG_PATH}" \
    artifacts/stage_a

python scripts/run_stage_a.py \
    --config configs/stage_a.json \
    --output-dir artifacts/stage_a
