#!/usr/bin/env bash
# Build this checkout in its own container on the 6000D host and answer GSM8K twice per model
# (first pass fills the cache, second pass loads from it). Run it on that host:
#   bash tests/hotpath_refine_dev/run_gsm8k_6000d.sh
# Print the plan without starting anything:
#   DRY_RUN=1 bash tests/hotpath_refine_dev/run_gsm8k_6000d.sh
set -uo pipefail
trap '' PIPE
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1

REPO_DIR="${REPO_DIR:-/home/pese/qiuyu/iaxl_kvstore_hotpot_refine}"
DEV_DIR="$REPO_DIR/tests/hotpath_refine_dev"
# _build and _lib (prebuilt QAT / QPL user-space libraries) are linked from this checkout.
DEPS_REPO_DIR="${DEPS_REPO_DIR:-/home/pese/qiuyu/iaxl_kvstore_hotpot}"
CONTAINER_NAME="${CONTAINER_NAME:-iaxl-refine-qiuyu}"
IMAGE_NAME="${IMAGE_NAME:-vllm-iaxl-dev-pr70:1.6.0}"
MODEL_ROOT="${MODEL_ROOT:-/media/model-space}"
MODEL_PATHS="${MODEL_PATHS:-$MODEL_ROOT/Qwen3.8-27B}"
GPUS="${GPUS:-4,5,6,7}"
TP_SIZE="${TP_SIZE:-4}"
QAT_DEVICES="${QAT_DEVICES:-4|5|6|7}"
# Preset: setvars.sh's DSA calibration fails on origin/main (tensor_ops.py vs register_kv_pool_gpu); 0 = always DSA.
DSA_CROSSOVER_KB="${DSA_CROSSOVER_KB:-0}"
PORT="${PORT:-8360}"
CONTROLLER_PORT="${CONTROLLER_PORT:-19760}"
WORKER_BASE_PORT="${WORKER_BASE_PORT:-19860}"
LIMIT="${LIMIT:-200}"
PARALLEL="${PARALLEL:-50}"
MAX_ACCURACY_DROP="${MAX_ACCURACY_DROP:-0.03}"
PASS_TIMEOUT_S="${PASS_TIMEOUT_S:-1800}"
SERVE_READY_TIMEOUT_S="${SERVE_READY_TIMEOUT_S:-1200}"
EVALSCOPE="${EVALSCOPE:-/home/pese/.local/bin/evalscope}"
DATASET_DIR="${DATASET_DIR:-/home/pese/qiuyu/intel-accel-for-llm-1030/tests/kvshrink_mamba_hit_dev/gsm8k-datasets}"
DRY_RUN="${DRY_RUN:-0}"
HOST_UID=$(id -u)
HOST_GID=$(id -g)

TS=$(date +%Y%m%d_%H%M%S)
RESULTS_DIR="$DEV_DIR/results/gsm8k_6000d_${TS}"

if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY_RUN: repo=$REPO_DIR head=$(git -C "$REPO_DIR" rev-parse --short HEAD) deps=$DEPS_REPO_DIR"
    echo "DRY_RUN: container=$CONTAINER_NAME image=$IMAGE_NAME model_root=$MODEL_ROOT"
    echo "DRY_RUN: GPUS=$GPUS TP_SIZE=$TP_SIZE QAT_DEVICES=$QAT_DEVICES DSA_CROSSOVER_KB=$DSA_CROSSOVER_KB"
    echo "DRY_RUN: PORT=$PORT CONTROLLER_PORT=$CONTROLLER_PORT WORKER_BASE_PORT=$WORKER_BASE_PORT"
    echo "DRY_RUN: MODEL_PATHS=$MODEL_PATHS LIMIT=$LIMIT PARALLEL=$PARALLEL"
    echo "DRY_RUN: DATASET_DIR=$DATASET_DIR EVALSCOPE=$EVALSCOPE"
    echo "DRY_RUN: RESULTS_DIR=$RESULTS_DIR"
    exit 0
fi

mkdir -p "$RESULTS_DIR"
ln -sfn "$RESULTS_DIR" "$DEV_DIR/results/latest_gsm8k"
exec > >(tee -a "$RESULTS_DIR/run.log") 2>&1

log() {
    echo "[$(date +'%F %T')] $*"
}

container_is_running() {
    docker ps --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"
}

container_exists() {
    docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"
}

gpu_max_mem_mib() {
    nvidia-smi -i "$GPUS" --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1
}

find_our_serve_pid() {
    ps -eo pid,args | awk -v port="--port $PORT" \
        '$2 ~ /python/ && $3 ~ /\/vllm$/ && $4 == "serve" && index($0, port) {print $1}'
}

stop_serve() {
    local serve_pid container_id
    container_is_running || return 0
    serve_pid=$(find_our_serve_pid)
    if [[ -n "$serve_pid" ]]; then
        log "Stopping vLLM on port $PORT (host pid $serve_pid)"
        docker exec "$CONTAINER_NAME" bash -lc "pkill -TERM -f 'vllm serve .*--port $PORT' || true"
        for _ in $(seq 1 60); do
            [[ -z "$(find_our_serve_pid)" ]] && break
            sleep 2
        done
        if [[ -n "$(find_our_serve_pid)" ]]; then
            docker exec "$CONTAINER_NAME" bash -lc "pkill -KILL -f 'vllm serve .*--port $PORT' || true"
        fi
        for _ in $(seq 1 30); do
            (( $(gpu_max_mem_mib) < 1000 )) && break
            sleep 2
        done
    fi
    container_id=$(docker inspect --format '{{.Id}}' "$CONTAINER_NAME")
    if (( $(gpu_max_mem_mib) >= 1000 )); then
        for pid in $(nvidia-smi -i "$GPUS" --query-compute-apps=pid --format=csv,noheader); do
            if grep -q "$container_id" "/proc/$pid/cgroup" 2>/dev/null; then
                log "Killing leftover GPU process $pid inside $CONTAINER_NAME"
                docker exec "$CONTAINER_NAME" kill -9 "$pid" 2>/dev/null || true
            fi
        done
        sleep 3
    fi
    docker exec "$CONTAINER_NAME" bash -lc "chown -R ${HOST_UID}:${HOST_GID} '$RESULTS_DIR'" 2>/dev/null || true
    log "GPU $GPUS max memory used: $(gpu_max_mem_mib) MiB"
}

on_exit() {
    local exit_code=$?
    stop_serve
    log "=== GSM8K_6000D_DONE exit=$exit_code results_dir=$RESULTS_DIR ==="
}
trap on_exit EXIT
trap 'exit 130' INT TERM

start_serve() {
    local model_path=$1 block_size=$2 serve_log=$3 cache_dir=$4
    if [[ -n "$(find_our_serve_pid)" ]]; then
        log "ERROR: vLLM already running on port $PORT"
        return 1
    fi
    nvidia-smi -i "$GPUS" --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
    if (( $(gpu_max_mem_mib) >= 1000 )); then
        log "ERROR: GPUs $GPUS in use ($(gpu_max_mem_mib) MiB)"
        return 1
    fi
    mkdir -p "$(dirname "$serve_log")" "$cache_dir"
    : > "$serve_log"
    log "Starting vLLM model=$model_path block_size=${block_size:-auto} GPUS=$GPUS TP=$TP_SIZE port=$PORT"
    docker exec -w "$REPO_DIR" -d "$CONTAINER_NAME" bash -lc "
exec > '$serve_log' 2>&1
export MODEL='$model_path'
export TP_SIZE='$TP_SIZE'
export DP_SIZE=1
export CUDA_VISIBLE_DEVICES='$GPUS'
export PORT='$PORT'
export MAX_MODEL_LEN=32765
export BLOCK_SIZE='$block_size'
export IAXL_API_CONTROLLER_PORT='$CONTROLLER_PORT'
export IAXL_API_WORKER_BASE_PORT='$WORKER_BASE_PORT'
export IAXL_CACHE_DIR='$cache_dir'
export IAXL_KV_COMPRESSION=1
export IAXL_QAT_ZIP_ENABLE=1
export IAXL_IAA_ZIP_ENABLE=1
export IAXL_CPU_ZIP_ENABLE=0
export IAXL_DSA_GD_ENABLE=1
export IAXL_DSA_H2D_CROSSOVER_KB='$DSA_CROSSOVER_KB'
export IAXL_DSA_D2H_CROSSOVER_KB='$DSA_CROSSOVER_KB'
export IAXL_KVSTORE_SKIP_COMPRESSION_LAYERS=1
export IAXL_DDR_POOL_TOTAL_SIZE_GB=120
export IAXL_STAGING_POOL_SIZE_GB=16
export KVSHRINK_QAT_DEVICES='$QAT_DEVICES'
exec ./examples/kvshrink-vllm-serve.sh
"
    local serve_pid=""
    for _ in $(seq 1 60); do
        serve_pid=$(find_our_serve_pid)
        [[ -n "$serve_pid" ]] && break
        sleep 1
    done
    if [[ -z "$serve_pid" ]]; then
        log "ERROR: vllm serve did not appear; tail of $serve_log:"
        tr '\r' '\n' < "$serve_log" | tail -n 40
        return 1
    fi
    local waited=0
    while (( waited < SERVE_READY_TIMEOUT_S )); do
        if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
            log "vLLM ready after ${waited}s (host pid $serve_pid)"
            return 0
        fi
        if [[ -z "$(find_our_serve_pid)" ]]; then
            log "ERROR: vLLM exited during startup after ${waited}s; tail of $serve_log:"
            tr '\r' '\n' < "$serve_log" | tail -n 40
            return 1
        fi
        sleep 5
        waited=$((waited + 5))
    done
    log "ERROR: vLLM not ready after ${SERVE_READY_TIMEOUT_S}s"
    return 1
}

run_pass() {
    local model_path=$1 model_name=$2 pass_name=$3 serve_log=$4 gen_cfg=$5
    shift 5
    local extra_dataset_args=("$@")
    local pass_dir="$MODEL_DIR/$pass_name"
    mkdir -p "$pass_dir"
    local log_start log_end status
    log_start=$(stat -c %s "$serve_log")
    log "[$model_name] $pass_name: gsm8k limit=$LIMIT parallel=$PARALLEL"
    timeout "$PASS_TIMEOUT_S" "$EVALSCOPE" eval \
        --model "$model_path" \
        --api-url "http://127.0.0.1:$PORT/v1" \
        --api-key EMPTY \
        --eval-type openai_api \
        --datasets gsm8k \
        --dataset-dir "$DATASET_DIR" \
        --limit "$LIMIT" \
        --eval-batch-size "$PARALLEL" \
        --work-dir "$pass_dir" \
        "${extra_dataset_args[@]}" \
        --generation-config "$gen_cfg" > "$pass_dir/evalscope.log" 2>&1
    status=$?
    sleep 2
    log_end=$(stat -c %s "$serve_log")
    tail -c +$((log_start + 1)) "$serve_log" | head -c $((log_end - log_start)) \
        | tr '\r' '\n' | grep -a "get_num_new_matched_tokens" > "$pass_dir/connector_log.txt" || true
    local score
    score=$(grep -ohE '"score": [0-9.]+' "$pass_dir"/*/reports/*/gsm8k.json 2>/dev/null | head -1 || echo "none")
    log "[$model_name] $pass_name: exit=$status connector_lines=$(wc -l < "$pass_dir/connector_log.txt") $score"
    return $status
}

log "=== GSM8K twice per model on the 6000D host ==="
log "branch=$(git -C "$REPO_DIR" branch --show-current) head=$(git -C "$REPO_DIR" rev-parse HEAD)"
log "GPUS=$GPUS TP_SIZE=$TP_SIZE QAT_DEVICES=$QAT_DEVICES PORT=$PORT MODEL_PATHS=$MODEL_PATHS"

log "=== 0. Pre-flight: GPUs $GPUS must be free ==="
nvidia-smi -i "$GPUS" --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
if (( $(gpu_max_mem_mib) >= 1000 )); then
    log "ERROR: GPUs $GPUS are occupied ($(gpu_max_mem_mib) MiB); aborting"
    exit 1
fi

log "=== 1. Container $CONTAINER_NAME ($IMAGE_NAME) ==="
mkdir -p "$REPO_DIR/_data"
for deps_dir in _build _lib; do
    if [[ ! -e "$REPO_DIR/$deps_dir" ]]; then
        ln -s "$DEPS_REPO_DIR/$deps_dir" "$REPO_DIR/$deps_dir"
    fi
done
if container_is_running; then
    log "Reusing running container $CONTAINER_NAME"
elif container_exists; then
    log "Starting stopped container $CONTAINER_NAME"
    docker start "$CONTAINER_NAME" >/dev/null || exit 1
else
    (
        set +u
        cd "$REPO_DIR" || exit 1
        export CONTAINER_NAME
        export IAXL_DEV_DOCKER_IMAGE="$IMAGE_NAME"
        export MODEL="$MODEL_ROOT"
        export TP_SIZE
        export CUDA_VISIBLE_DEVICES="$GPUS"
        export KVSHRINK_QAT_DEVICES="$QAT_DEVICES"
        source "$REPO_DIR/setvars.sh" || exit 1
        detached_args=()
        for arg in "${DOCKER_RUN_ARGS[@]}"; do
            if [[ "$arg" == "--rm" || "$arg" == "-it" ]]; then
                continue
            fi
            detached_args+=("$arg")
        done
        docker run -d "${detached_args[@]}" -v "$DEPS_REPO_DIR:$DEPS_REPO_DIR:ro" "$IMAGE_NAME" sleep infinity
    ) || exit 1
fi

log "=== 2. Build (README): pip install -e . --verbose --no-build-isolation ==="
docker exec -w "$REPO_DIR" "$CONTAINER_NAME" bash -lc '
set -eo pipefail
git config --global --add safe.directory "$PWD"
pip install -e . --verbose --no-build-isolation
python3 -c "import iaxl, kvshrink, vllm; print(\"IMPORTED:\", iaxl.__file__, kvshrink.__file__, \"vllm\", vllm.__version__)"
' > "$RESULTS_DIR/build.log" 2>&1
BUILD_RC=$?
docker exec -w "$REPO_DIR" "$CONTAINER_NAME" bash -lc \
    "chown -R ${HOST_UID}:${HOST_GID} build *.egg-info iaxl/*.so '$RESULTS_DIR' 2>/dev/null || true"
tail -n 3 "$RESULTS_DIR/build.log"
if (( BUILD_RC != 0 )); then
    log "ERROR: build failed (exit $BUILD_RC); error lines of $RESULTS_DIR/build.log:"
    grep -nE "error|Error|ERROR|FAILED" "$RESULTS_DIR/build.log" | head -n 40
    exit 1
fi
{
    git -C "$REPO_DIR" rev-parse HEAD
    git -C "$REPO_DIR" status --short
    git -C "$REPO_DIR" diff | md5sum
} > "$RESULTS_DIR/code_state.txt" 2>&1

log "=== 3. GSM8K ==="
OVERALL_RC=0
for MODEL_PATH in $MODEL_PATHS; do
    MODEL_NAME=$(basename "$MODEL_PATH")
    MODEL_DIR="$RESULTS_DIR/$MODEL_NAME"
    SERVE_LOG="$MODEL_DIR/serve.log"
    CACHE_DIR="$MODEL_DIR/kvcache"
    mkdir -p "$MODEL_DIR"

    GEN_CFG='{"max_tokens": 2048, "temperature": 0.0, "extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}'
    DATASET_ARGS=()
    BLOCK_SIZE="16"
    if [[ "$MODEL_NAME" == "Qwen3.8-27B" ]]; then
        BLOCK_SIZE=""
        DATASET_ARGS=(--dataset-args '{"gsm8k": {"few_shot_num": 26}}')
    fi

    log "=== Model: $MODEL_NAME (block_size=${BLOCK_SIZE:-auto}) ==="
    if ! start_serve "$MODEL_PATH" "$BLOCK_SIZE" "$SERVE_LOG" "$CACHE_DIR"; then
        OVERALL_RC=1
        stop_serve
        continue
    fi

    ACTUAL_BS=$(tr '\r' '\n' < "$SERVE_LOG" | grep -aoE 'KVShrinkConnector\(SCHEDULER\): block_size=[0-9]+' | head -1 | grep -oE '[0-9]+$' || echo "")
    if [[ -z "$ACTUAL_BS" ]]; then
        ACTUAL_BS="${BLOCK_SIZE:-16}"
    fi
    log "[$MODEL_NAME] detected kvshrink block_size=$ACTUAL_BS"

    PASS_OK=1
    if ! run_pass "$MODEL_PATH" "$MODEL_NAME" pass1 "$SERVE_LOG" "$GEN_CFG" "${DATASET_ARGS[@]}"; then
        PASS_OK=0
        OVERALL_RC=1
    elif ! run_pass "$MODEL_PATH" "$MODEL_NAME" pass2 "$SERVE_LOG" "$GEN_CFG" "${DATASET_ARGS[@]}"; then
        PASS_OK=0
        OVERALL_RC=1
    fi

    stop_serve

    ERROR_LINES=$(tr '\r' '\n' < "$SERVE_LOG" | grep -acE "ERROR|IAXL check failed|Traceback")
    log "[$MODEL_NAME] serve.log lines with ERROR / IAXL check failed / Traceback: $ERROR_LINES"
    log "[$MODEL_NAME] serve.log lines with 'cache miss on unzip': $(tr '\r' '\n' < "$SERVE_LOG" | grep -ac 'cache miss on unzip')"
    log "[$MODEL_NAME] serve.log lines with 'StagingPool exhausted': $(tr '\r' '\n' < "$SERVE_LOG" | grep -ac 'StagingPool exhausted')"
    if (( ERROR_LINES != 0 )); then
        tr '\r' '\n' < "$SERVE_LOG" | grep -anE "ERROR|IAXL check failed|Traceback" | head -n 20
        OVERALL_RC=1
    fi

    if (( ! PASS_OK )); then
        log "ERROR: [$MODEL_NAME] pass failed; skipping compare"
        continue
    fi
    log "[$MODEL_NAME] comparing pass1 vs pass2..."
    if ! python3 "$DEV_DIR/gsm8k_compare.py" "$MODEL_DIR" "$ACTUAL_BS"; then
        OVERALL_RC=1
        continue
    fi
    if ! python3 - "$MODEL_DIR/summary.json" "$MAX_ACCURACY_DROP" << 'PY'
import json
import sys

with open(sys.argv[1]) as handle:
    summary = json.load(handle)
max_accuracy_drop = float(sys.argv[2])
first = summary["pass1"]
second = summary["pass2"]
problems = []
if first["garbled_outputs"] != 0 or second["garbled_outputs"] != 0:
    problems.append("garbled outputs")
if second["loaded_breakdown"]["none"] != 0 or second["loaded_breakdown"]["no_log_line"] != 0:
    problems.append("pass2 has requests that loaded nothing from the cache")
if first["accuracy"] - second["accuracy"] > max_accuracy_drop:
    problems.append(f"accuracy dropped by more than {max_accuracy_drop}")
if problems:
    print("GSM8K CHECK FAILED: " + "; ".join(problems))
    sys.exit(1)
print("GSM8K CHECK PASSED: no garbled output, every pass2 request loaded from the cache, accuracy kept")
PY
    then
        OVERALL_RC=1
    fi
done

exit "$OVERALL_RC"
