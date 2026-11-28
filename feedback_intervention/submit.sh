#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
mode="${1:?Expected baseline, lessons, or workflow}"
shift
subcommand="${1:-}"
runner=( "-m" "feedback_intervention.$mode.run" )
gpu=( --partition=coc-gpu --gres=gpu:l40s:1 --constraint=L40S --cpus-per-task=8 --time=04:00:00 )
role=openvla
case "$mode:$subcommand" in
    baseline:*|lessons:evaluate|workflow:evaluate) ;;
    lessons:replay)
        runner=( -m feedback_intervention.lessons.replay )
        gpu=( --partition=coc-gpu --gres=gpu:l40s:1 --constraint=L40S --cpus-per-task=4 --time=00:45:00 )
        shift
        ;;
    lessons:format-check)
        runner=( -m feedback_intervention.lessons.format_check )
        gpu=( --partition=ice-gpu --gres=gpu:l40s:1 --constraint=L40S --cpus-per-task=8 --time=01:00:00 )
        shift
        ;;
    lessons:prepare|workflow:prepare|lessons:verify-images)
        role=gemma
        gpu=( --partition=ice-gpu --gres=gpu:H200:1 --cpus-per-task=16 --time=01:00:00 )
        if [[ "$subcommand" == verify-images ]]; then
            runner=( -m feedback_intervention.lessons.verify_images )
            shift
        fi
        ;;
    *)
        echo "See feedback_intervention/$mode/README.md for runnable commands." >&2
        exit 2
        ;;
esac
mkdir -p logs
dependency=()
if [[ -n "${FEEDBACK_AFTEROK:-}" ]]; then
    if [[ ! "$FEEDBACK_AFTEROK" =~ ^[0-9]+$ ]]; then
        echo "FEEDBACK_AFTEROK must be a numeric Slurm job ID." >&2
        exit 2
    fi
    dependency=( --dependency="afterok:$FEEDBACK_AFTEROK" --kill-on-invalid-dep=yes )
fi
sbatch --parsable --account=coc --qos=coc-ice --mem=128G "${gpu[@]}" "${dependency[@]}" \
    --job-name="feedback_$mode" --output="logs/feedback_$mode-%j.out" \
    feedback_intervention/cluster_job.sh "$role" "${runner[@]}" "$@"
