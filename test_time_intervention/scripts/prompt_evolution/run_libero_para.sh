set -eo pipefail

STAGE="${1:-all}"
REPO="${REPO:-$PWD}"
SPLIT_MODE="${SPLIT_MODE:-state}"
SPLIT_SEED="${SPLIT_SEED:-0}"
RUN_DIR="${RUN_DIR:-intervention_pilot/libero_para_${SPLIT_MODE}_seed${SPLIT_SEED}}"
PARA_DIR="${PARA_DIR:-$RUN_DIR/libero_para_raw}"
PARA_REVISION="${PARA_REVISION:-main}"
CANONICAL_DIR="${CANONICAL_DIR:-}"
TRAIN_PER_TASK="${TRAIN_PER_TASK:-3}"
VAL_PER_TASK="${VAL_PER_TASK:-4}"
TEST_PER_TASK="${TEST_PER_TASK:-10}"
CLEAN_TEST_PER_TASK="${CLEAN_TEST_PER_TASK:-2}"

PY_VLA="${PY_VLA:-$REPO/venv310/bin/python}"
VLLM_BIN="${VLLM_BIN:-$REPO/venv-vllm/bin/vllm}"
PY_GEPA="${PY_GEPA:-$REPO/venv-gepa/bin/python}"
PY_PB="${PY_PB:-$REPO/venv-promptbreeder/bin/python}"
PB_DIR="${PB_DIR:-$HOME/PromptBreeder-libero}"
MODULE_VLA="${MODULE_VLA:-python/3.10.10}" 
MODULE_VLLM="${MODULE_VLLM:-python/3.12.5}"

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct-AWQ}"
REFLECTION_MODEL="${REFLECTION_MODEL:-openai/$MODEL}"   
MUTATION_MODEL="${MUTATION_MODEL:-$MODEL}"
VLLM_PORT="${VLLM_PORT:-8001}"
VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-0.30}"
VLLM_MAX_LEN="${VLLM_MAX_LEN:-8192}"       
VLLM_START_TIMEOUT="${VLLM_START_TIMEOUT:-1200}"

POSTPROCESS="${POSTPROCESS:-canonical}"      
BUDGET="${BUDGET:-570}"                       
GEPA_MINIBATCH="${GEPA_MINIBATCH:-6}"
HIDE_CANONICAL="${HIDE_CANONICAL:-1}"       
PB_GENERATIONS="${PB_GENERATIONS:-5}"
PB_POP="${PB_POP:-4}"
OPT_SEED="${OPT_SEED:-7}"
BASELINES="${BASELINES:-identity identity-canon seed seed-canon}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export MPLBACKEND=Agg 

SPLITS="$RUN_DIR/splits"
VLLM_PID=""

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

load_module() {
    [ -n "$1" ] || return 0
    if type module >/dev/null 2>&1; then
        module load "$1" || die "module load $1 failed"
    else
        log "No 'module' command; skipping module load $1"
    fi
}

port_in_use() {
    if command -v ss >/dev/null 2>&1; then
        ss -ltn 2>/dev/null | awk '{print $4}' | grep -Eq "[:.]$1\$"
    else
        "$PY_VLA" -c "import socket,sys; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try: s.bind(('127.0.0.1', int(sys.argv[1])))
except OSError: sys.exit(0)
sys.exit(1)" "$1"
    fi
}

stop_vllm() {
    if [ -n "$VLLM_PID" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
        log "Stopping vLLM server (PID $VLLM_PID)"
        kill "$VLLM_PID" 2>/dev/null || true
        wait "$VLLM_PID" 2>/dev/null || true
    fi
    unset VLLM_API_KEY OPENAI_API_KEY
}
trap stop_vllm EXIT

ensure_vllm() {
    [ -z "$VLLM_PID" ] || return 0
    [ -x "$VLLM_BIN" ] || die "vLLM not found at $VLLM_BIN (set VLLM_BIN)"
    command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found; run this on a GPU compute node"
    local port="$VLLM_PORT"
    while port_in_use "$port"; do port=$((port + 1)); done
    VLLM_PORT="$port"
    VLLM_API_KEY="$(openssl rand -hex 24)"
    export VLLM_API_KEY
    load_module "$MODULE_VLLM"
    local server_log="$RUN_DIR/vllm-server-$(date +%Y%m%d-%H%M%S).log"
    log "Starting vLLM ($MODEL) on 127.0.0.1:$VLLM_PORT; log: $server_log"
    "$VLLM_BIN" serve "$MODEL" --host 127.0.0.1 --port "$VLLM_PORT" \
        --gpu-memory-utilization "$VLLM_GPU_UTIL" --max-model-len "$VLLM_MAX_LEN" >"$server_log" 2>&1 &
    VLLM_PID=$!
    load_module "$MODULE_VLA"
    local waited=0
    until curl -fsS -H "Authorization: Bearer $VLLM_API_KEY" "http://127.0.0.1:$VLLM_PORT/v1/models" 2>/dev/null \
            | grep -q "\"$MODEL\""; do
        kill -0 "$VLLM_PID" 2>/dev/null || { tail -n 40 "$server_log" >&2; die "vLLM exited during startup"; }
        [ "$waited" -lt "$VLLM_START_TIMEOUT" ] || die "vLLM not ready after ${VLLM_START_TIMEOUT}s; see $server_log"
        sleep 10
        waited=$((waited + 10))
    done
    export OPENAI_API_KEY="$VLLM_API_KEY"
    export OPENAI_API_BASE="http://127.0.0.1:$VLLM_PORT/v1"
    log "vLLM ready after ${waited}s"
}

need_splits() {
    for split in train val test; do
        [ -s "$SPLITS/$split.jsonl" ] || die "missing $SPLITS/$split.jsonl; run the prepare stage first"
    done
}

# evaluate_condition NAME REWRITER POSTPROCESS [PROMPT_FILE]
evaluate_condition() {
    local name="$1" rewriter="$2" post="$3" prompt_file="${4:-}"
    local out="$RUN_DIR/test-$name.jsonl"
    if [ -s "$out" ]; then log "skip $name: $out exists"; return 0; fi
    local args=(--cases "$SPLITS/test.jsonl" --rewriter "$rewriter" --rewriter-postprocess "$post"
                --output "$out.partial")
    if [ "$rewriter" = openai ]; then
        ensure_vllm
        args+=(--rewriter-base-url "$OPENAI_API_BASE" --rewriter-model "$MODEL")
    fi
    [ -z "$prompt_file" ] || args+=(--rewriter-prompt-file "$prompt_file")
    log "Evaluating $name on $(wc -l <"$SPLITS/test.jsonl") test cases"
    "$PY_VLA" -m experiments.robot.libero.run_interventions evaluate "${args[@]}"
    mv "$out.partial" "$out"
}

refuse_stale() {
    local prompt="$1"; shift
    if [ -s "$prompt" ]; then return 0; fi
    for path in "$@"; do
        [ ! -e "$path" ] || die "$path exists from an unfinished run; move it aside before restarting"
    done
}

stage_prepare() {
    mkdir -p "$RUN_DIR"
    if [ ! -s "$RUN_DIR/pool.jsonl" ]; then
        local download=() canonical=()
        if [ -n "$CANONICAL_DIR" ]; then canonical=(--canonical-dir "$CANONICAL_DIR"); fi
        if [ -z "$(find "$PARA_DIR" -name '*.bddl' -print -quit 2>/dev/null)" ]; then download=(--download); fi
        log "Importing LIBERO-Para from $PARA_DIR ${download[*]}"
        "$PY_VLA" -m experiments.robot.libero.libero_para_cases import --para-dir "$PARA_DIR" "${download[@]}" "${canonical[@]}" \
            --revision "$PARA_REVISION" --output "$RUN_DIR/pool.jsonl" --rejected "$RUN_DIR/pool_rejected.jsonl" \
            | tee "$RUN_DIR/pool_report.json"
    else
        log "skip import: $RUN_DIR/pool.jsonl exists"
    fi
    if [ ! -s "$SPLITS/test.jsonl" ]; then
        "$PY_VLA" -m experiments.robot.libero.libero_para_cases split --pool "$RUN_DIR/pool.jsonl" \
            --output-dir "$SPLITS" --mode "$SPLIT_MODE" --seed "$SPLIT_SEED" \
            --train-per-task "$TRAIN_PER_TASK" --val-per-task "$VAL_PER_TASK" --test-per-task "$TEST_PER_TASK" \
            --clean-test-per-task "$CLEAN_TEST_PER_TASK"
    else
        log "skip split: $SPLITS/test.jsonl exists"
    fi
}

stage_baselines() {
    need_splits
    for name in $BASELINES; do
        case "$name" in
            identity) evaluate_condition identity identity none ;;
            identity-canon) evaluate_condition identity-canon identity canonical ;;
            seed) evaluate_condition seed openai none ;;
            seed-canon) evaluate_condition seed-canon openai canonical ;;
            *) die "unknown baseline $name" ;;
        esac
    done
}

stage_gepa() {
    need_splits
    local out="$RUN_DIR/gepa-prompt.txt"
    if [ -s "$out" ]; then log "skip gepa: $out exists"; return 0; fi
    refuse_stale "$out" "$RUN_DIR/gepa" "$RUN_DIR/gepa-evals.jsonl" "$RUN_DIR/gepa-reflection.jsonl"
    [ -x "$PY_GEPA" ] || die "GEPA environment not found at $PY_GEPA"
    ensure_vllm
    local hide=() direct=()
    if [ "$HIDE_CANONICAL" = 1 ]; then hide=(--hide-canonical); fi
    # The local Qwen is called directly (logged to gepa-reflection.jsonl); any other model goes through LiteLLM.
    if [ "$REFLECTION_MODEL" = "openai/$MODEL" ]; then
        direct=(--reflection-base-url "$OPENAI_API_BASE" --reflection-log "$RUN_DIR/gepa-reflection.jsonl")
    fi
    log "GEPA: budget $BUDGET rollouts, minibatch $GEPA_MINIBATCH, reflection $REFLECTION_MODEL"
    "$PY_GEPA" -m experiments.robot.libero.optimize_interventions \
        --worker-python "$PY_VLA" --train-cases "$SPLITS/train.jsonl" --val-cases "$SPLITS/val.jsonl" \
        --rewriter openai --rewriter-base-url "$OPENAI_API_BASE" --rewriter-model "$MODEL" \
        --rewriter-postprocess "$POSTPROCESS" "${hide[@]}" \
        --reflection-model "$REFLECTION_MODEL" "${direct[@]}" --reflection-minibatch-size "$GEPA_MINIBATCH" \
        --max-evals "$BUDGET" --optimizer-seed "$OPT_SEED" --gepa-output-dir "$RUN_DIR/gepa" \
        --eval-log "$RUN_DIR/gepa-evals.jsonl" --output "$out" | tee "$RUN_DIR/gepa-summary.json"
}

stage_pb() {
    need_splits
    local out="$RUN_DIR/pb-prompt.txt"
    if [ -s "$out" ]; then log "skip pb: $out exists"; return 0; fi
    refuse_stale "$out" "$RUN_DIR/pb-evals.jsonl" "$RUN_DIR/pb-mutations.jsonl"
    [ -x "$PY_PB" ] || die "PromptBreeder environment not found at $PY_PB"
    [ -f "$PB_DIR/pb/mutation_operators.py" ] || die "PromptBreeder checkout not found at $PB_DIR (see runbook)"
    ensure_vllm
    log "PromptBreeder: budget $BUDGET rollouts, $PB_GENERATIONS generations, population $PB_POP"
    "$PY_PB" -m experiments.robot.libero.optimize_promptbreeder \
        --promptbreeder-dir "$PB_DIR" --worker-python "$PY_VLA" \
        --train-cases "$SPLITS/train.jsonl" --val-cases "$SPLITS/val.jsonl" \
        --rewriter openai --rewriter-base-url "$OPENAI_API_BASE" --rewriter-model "$MODEL" \
        --rewriter-postprocess "$POSTPROCESS" \
        --mutation-base-url "$OPENAI_API_BASE" --mutation-model "$MUTATION_MODEL" \
        --max-evals "$BUDGET" --generations "$PB_GENERATIONS" --population-size "$PB_POP" \
        --optimizer-seed "$OPT_SEED" --eval-log "$RUN_DIR/pb-evals.jsonl" \
        --mutation-log "$RUN_DIR/pb-mutations.jsonl" --output "$out" | tee "$RUN_DIR/pb-summary.json"
}

stage_audit() {
    for opt in gepa pb; do
        local prompt="$RUN_DIR/$opt-prompt.txt"
        [ -s "$prompt" ] || { log "no $prompt yet; skipping its audit"; continue; }
        "$PY_VLA" -m experiments.robot.libero.libero_para_cases audit --logs "$RUN_DIR/$opt-evals.jsonl" \
            --prompt "$prompt" --output "$RUN_DIR/$opt-audit.tsv"
        log "Review $prompt and $RUN_DIR/$opt-audit.tsv (fill in meaning_preserved)"
    done
    log "After auditing, run: AUDITED=1 $0 heldout"
}

stage_heldout() {
    need_splits
    [ "${AUDITED:-0}" = 1 ] || die "audit the frozen prompts first (audit stage), then rerun with AUDITED=1"
    for opt in gepa pb; do
        if [ -s "$RUN_DIR/$opt-prompt.txt" ]; then
            evaluate_condition "$opt" openai "$POSTPROCESS" "$RUN_DIR/$opt-prompt.txt"
        else
            log "no $opt prompt; skipping its held-out run"
        fi
    done
    local seed_ref="seed"
    if [ "$POSTPROCESS" = canonical ]; then seed_ref="seed-canon"; fi
    compare() {
        local base="$RUN_DIR/test-$1.jsonl" other="$RUN_DIR/test-$2.jsonl"
        if [ -s "$base" ] && [ -s "$other" ]; then
            "$PY_VLA" -m experiments.robot.libero.run_interventions compare --baseline "$base" \
                --intervention "$other" --output "$RUN_DIR/compare-$2-vs-$1.json" >/dev/null
            log "wrote $RUN_DIR/compare-$2-vs-$1.json"
        fi
    }
    for cond in identity-canon seed seed-canon gepa pb; do compare identity "$cond"; done
    for cond in gepa pb; do compare "$seed_ref" "$cond"; done
    compare gepa pb
    local results=()
    for name in identity identity-canon seed seed-canon gepa pb; do
        if [ -s "$RUN_DIR/test-$name.jsonl" ]; then results+=(--result "$name=$RUN_DIR/test-$name.jsonl"); fi
    done
    "$PY_VLA" -m experiments.robot.libero.libero_para_cases summarize --cases "$SPLITS/test.jsonl" \
        "${results[@]}" --output "$RUN_DIR/summary.json" | tee "$RUN_DIR/summary.txt"
}

# ---- main ------------------------------------------------------------------------------------------------------------
cd "$REPO"
[ -f experiments/robot/libero/run_interventions.py ] || die "run from the openvla-oft repository root (or set REPO)"
[ -x "$PY_VLA" ] || die "OpenVLA environment not found at $PY_VLA"
load_module "$MODULE_VLA"
mkdir -p "$RUN_DIR"
log "stage=$STAGE run_dir=$RUN_DIR split=$SPLIT_MODE postprocess=$POSTPROCESS budget=$BUDGET host=$(hostname)"

case "$STAGE" in
    prepare) stage_prepare ;;
    baselines) stage_baselines ;;
    gepa) stage_gepa ;;
    pb) stage_pb ;;
    audit) stage_audit ;;
    heldout) stage_heldout ;;
    all) stage_prepare; stage_baselines; stage_gepa; stage_pb; stage_audit ;;
    *) die "unknown stage $STAGE (prepare|baselines|gepa|pb|audit|heldout|all)" ;;
esac
log "stage $STAGE finished"
