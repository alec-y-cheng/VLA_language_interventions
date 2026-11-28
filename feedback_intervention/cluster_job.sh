#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
role="$1"
shift
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

if [[ "$role" == openvla ]]; then
    module load cuda/12.1.1
    eval "$(conda shell.bash hook)"
    conda activate "$PWD/.conda-env"
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
    cache="$(mktemp -d "/tmp/vla_feedback_${SLURM_JOB_ID}.XXXXXX")"
    trap 'rm -rf -- "$cache"' EXIT
    export HF_HOME="$cache/huggingface" XDG_CACHE_HOME="$cache" MPLCONFIGDIR="$cache/matplotlib"
    python "$@"
    exit
fi

gemma_root="${VLA_GEMMA_ROOT:-/storage/ice1/4/7/acheng324/cse6242labeling}"
module load cuda/13.0.1
eval "$(conda shell.bash hook)"
conda activate "$gemma_root/.conda-env"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MODEL_ID=google/gemma-4-26B-A4B-it MODEL_REVISION=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
export PORT=$((20000 + SLURM_JOB_ID % 20000))
export GPU_MEMORY_UTILIZATION=0.90 MAX_MODEL_LEN=8192 MAX_NUM_SEQS=1
export LABEL_CACHE_ROOT="$gemma_root/.cache" LABEL_CONFIG_ROOT="$gemma_root/.config"
export HF_HOME="$LABEL_CACHE_ROOT/huggingface"
bash "$gemma_root/scripts/serve_label_model.sh" "$MODEL_ID" >"logs/feedback_gemma-${SLURM_JOB_ID}.out" 2>&1 &
server="$!"
trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
api_base="http://127.0.0.1:$PORT/v1"
for _ in $(seq 1 180); do
    if curl --silent --fail "$api_base/models" >/dev/null; then
        python "$@" --api-base "$api_base"
        exit
    fi
    if ! kill -0 "$server" 2>/dev/null; then
        echo "Gemma exited. See logs/feedback_gemma-${SLURM_JOB_ID}.out" >&2
        exit 1
    fi
    sleep 10
done
echo "Gemma did not become available within 30 minutes." >&2
exit 1
