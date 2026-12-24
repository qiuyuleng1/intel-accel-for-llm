#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
IMAGE=${IMAGE:-tangyang/vllm-iaxl:0.33.0}
CONTAINER_NAME=${CONTAINER_NAME:-iaxl-qwen3-32b-rebase-e2e-qiuyu}
MODEL=${MODEL:-/media/model-space/Qwen3-32B}
MODEL_MOUNT=${MODEL_MOUNT:-/media/model-space}
TP_SIZE=${TP_SIZE:-4}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
PORT=${PORT:-8182}
IAXL_API_CONTROLLER_PORT=${IAXL_API_CONTROLLER_PORT:-18760}
IAXL_API_WORKER_BASE_PORT=${IAXL_API_WORKER_BASE_PORT:-18860}
DDR_POOL_TOTAL_GB=${DDR_POOL_TOTAL_GB:-340}
STAGING_POOL_GB=${STAGING_POOL_GB:-16}
LOAD_TOKEN_BUDGET=${LOAD_TOKEN_BUDGET:-65536}
PREFETCH_BUDGET_RATIO=${PREFETCH_BUDGET_RATIO:-2.0}
DRY_RUN=${DRY_RUN:-0}
RUN_TS=$(date +'%Y%m%d_%H%M%S')
RESULTS_DIR=${RESULTS_DIR:-tests/dynamic_async_dev/results/6000D_Qwen3-32B_tp4_v033_rebase_e2e_${RUN_TS}}

mkdir -p "$REPO_ROOT/$RESULTS_DIR" "$REPO_ROOT/_data"
STATUS_FILE="$REPO_ROOT/$RESULTS_DIR/status.txt"
RUN_LOG="$REPO_ROOT/$RESULTS_DIR/run.log"

check_target_gpus_free() {
    local gpu_list=$1
    local apps mem_lines idx mem_used
    apps=$(nvidia-smi -i "$gpu_list" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
    if [[ -n "$apps" ]]; then
        echo "ERROR: target GPUs ($gpu_list) already have active compute processes:" >&2
        echo "$apps" >&2
        return 1
    fi
    mem_lines=$(nvidia-smi -i "$gpu_list" --query-gpu=index,memory.used --format=csv,noheader,nounits)
    while IFS=', ' read -r idx mem_used; do
        if [[ -n "$mem_used" ]] && (( mem_used > 500 )); then
            echo "ERROR: target GPU $idx already uses ${mem_used} MiB" >&2
            return 1
        fi
    done <<< "$mem_lines"
    return 0
}

echo "STARTING" > "$STATUS_FILE"
if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY_RUN=1 IMAGE=$IMAGE MODEL=$MODEL TP_SIZE=$TP_SIZE GPUS=$CUDA_VISIBLE_DEVICES PORT=$PORT RESULTS_DIR=$REPO_ROOT/$RESULTS_DIR"
    echo "DRY_RUN_OK" > "$STATUS_FILE"
    exit 0
fi

if ! check_target_gpus_free "$CUDA_VISIBLE_DEVICES"; then
    echo "FAILED_GPU_BUSY" > "$STATUS_FILE"
    exit 1
fi

DOCKER_ARGS=(
    --rm
    --privileged
    --pid host
    --net host
    --runtime nvidia
    --gpus "\"device=${CUDA_VISIBLE_DEVICES}\""
    --entrypoint ""
    --name "$CONTAINER_NAME"
    -e "HF_HOME=/_data/hf_home"
    -e "IAXL_IN_CONTAINER=1"
    -e "IAXL_VERSION=1.6.0"
    -e "DEVICE=cuda"
    -e "MODEL=$MODEL"
    -e "TP_SIZE=$TP_SIZE"
    -e "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    -e "PORT=$PORT"
    -e "IAXL_API_CONTROLLER_PORT=$IAXL_API_CONTROLLER_PORT"
    -e "IAXL_API_WORKER_BASE_PORT=$IAXL_API_WORKER_BASE_PORT"
    -e "DDR_POOL_TOTAL_GB=$DDR_POOL_TOTAL_GB"
    -e "STAGING_POOL_GB=$STAGING_POOL_GB"
    -e "LOAD_TOKEN_BUDGET=$LOAD_TOKEN_BUDGET"
    -e "PREFETCH_BUDGET_RATIO=$PREFETCH_BUDGET_RATIO"
    -e "RESULTS_DIR=$REPO_ROOT/$RESULTS_DIR"
    -e "STATUS_FILE=$STATUS_FILE"
    -e "http_proxy=${http_proxy:-}"
    -e "https_proxy=${https_proxy:-}"
    -e "no_proxy=localhost,127.0.0.1"
    -v /dev:/dev
    -v "$REPO_ROOT/_data:/_data"
    -v "$REPO_ROOT:$REPO_ROOT"
    -v "$MODEL_MOUNT:$MODEL_MOUNT:ro"
    -w "$REPO_ROOT"
)

if [[ -d /run/qat ]]; then
    DOCKER_ARGS+=(-v /run/qat:/run/qat)
fi

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

set +e
docker run "${DOCKER_ARGS[@]}" "$IMAGE" bash -c '
    set -eo pipefail
    SERVE_PID=""
    stop_serve() {
        if [[ -n "$SERVE_PID" ]]; then
            kill -TERM -- "-$SERVE_PID" 2>/dev/null || true
            for _ in $(seq 1 30); do
                if ! kill -0 "$SERVE_PID" 2>/dev/null; then
                    break
                fi
                sleep 2
            done
            kill -KILL -- "-$SERVE_PID" 2>/dev/null || true
            wait "$SERVE_PID" 2>/dev/null || true
            SERVE_PID=""
        fi
    }
    trap stop_serve EXIT INT TERM

    export PYTHONPATH="'"$REPO_ROOT"':${PYTHONPATH:-}"
    echo "STAGE 1/3: editable_install" > "$STATUS_FILE"
    pip install -e . --no-build-isolation

    start_vllm() {
        local serve_log=$1
        local cache_dir=$2
        rm -rf "$cache_dir"
        mkdir -p "$cache_dir"
        export IAXL_CACHE_DIR="$cache_dir"
        setsid bash -c '\''
            set -e
            export LD_PRELOAD="$IAXL_LD_PRELOAD${LD_PRELOAD:+:$LD_PRELOAD}"
            exec vllm serve "$MODEL" \
                --kv-transfer-config "{\"kv_connector\":\"KVShrinkConnector\",\"kv_connector_module_path\":\"kvshrink.kvshrink_connector\",\"kv_role\":\"kv_both\"}" \
                -tp "$TP_SIZE" \
                --trust-remote-code \
                --max-model-len 32768 \
                --max-num-batched-tokens 8192 \
                --port "$PORT" \
                --no-enable-prefix-caching \
                --gpu-memory-utilization 0.8
        '\'' > "$serve_log" 2>&1 &
        SERVE_PID=$!
        echo "vLLM serve pid=$SERVE_PID log=$serve_log"
        local waited=0
        local ready=0
        while (( waited < 600 )); do
            if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then
                ready=1
                echo "vLLM serve ready after ${waited}s"
                break
            fi
            if ! kill -0 "$SERVE_PID" 2>/dev/null; then
                echo "ERROR: vLLM serve exited before ready" >&2
                tail -n 60 "$serve_log" >&2
                return 1
            fi
            sleep 5
            waited=$((waited + 5))
        done
        if [[ "$ready" -ne 1 ]]; then
            echo "ERROR: vLLM serve not ready within 600s" >&2
            tail -n 60 "$serve_log" >&2
            return 1
        fi
    }

    export DP_SIZE=1
    export IAXL_KV_COMPRESSION=0
    export IAXL_QAT_ZIP_ENABLE=0
    export IAXL_IAA_ZIP_ENABLE=0
    export IAXL_CPU_ZIP_ENABLE=0
    export IAXL_DSA_GD_ENABLE=1
    export IAXL_KVSTORE_SKIP_COMPRESSION_LAYERS=0
    export IAXL_DDR_POOL_TOTAL_SIZE_GB="$DDR_POOL_TOTAL_GB"
    export IAXL_STAGING_POOL_SIZE_GB="$STAGING_POOL_GB"

    echo "STAGE 2/3: case1_token_budget_capped" > "$STATUS_FILE"
    echo "=== [CASE 1] token_budget_capped (budget=$LOAD_TOKEN_BUDGET, ratio=$PREFETCH_BUDGET_RATIO, promote_cap=1) ==="
    export KVSHRINK_VLLM_KV_ASYNC_LOAD_ENABLED=1
    export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET="$LOAD_TOKEN_BUDGET"
    export KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO="$PREFETCH_BUDGET_RATIO"
    export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET_PROMOTE_CAP=1
    export KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS=0
    export KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS=0
    source "'"$REPO_ROOT"'/setvars.sh"

    SERVE_CAPPED="$RESULTS_DIR/serve_capped.log"
    start_vllm "$SERVE_CAPPED" /_data/rebase_e2e_capped_cache
    python3 tests/dynamic_async_dev/verify_hit_and_output.py \
        --port "$PORT" \
        --model "$MODEL" \
        --serve-log "$SERVE_CAPPED" \
        --output-json "$RESULTS_DIR/capped_correctness.json"
    python3 tests/dynamic_async_dev/verify_phase2_e2e.py \
        --port "$PORT" \
        --model "$MODEL" \
        --serve-log "$SERVE_CAPPED" \
        --output-json "$RESULTS_DIR/capped_e2e.json"
    stop_serve
    sleep 5

    echo "STAGE 3/3: case2_off_sync_load" > "$STATUS_FILE"
    echo "=== [CASE 2] off mode with KVSHRINK_VLLM_KV_ASYNC_LOAD_ENABLED=0 (restored sync load) ==="
    export KVSHRINK_VLLM_KV_ASYNC_LOAD_ENABLED=0
    export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET=0
    export KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO=2.0
    export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET_PROMOTE_CAP=0
    export KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS=0
    export KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS=0
    source "'"$REPO_ROOT"'/setvars.sh"

    SERVE_SYNC="$RESULTS_DIR/serve_sync_off.log"
    start_vllm "$SERVE_SYNC" /_data/rebase_e2e_sync_cache
    python3 tests/dynamic_async_dev/verify_hit_and_output.py \
        --port "$PORT" \
        --model "$MODEL" \
        --serve-log "$SERVE_SYNC" \
        --output-json "$RESULTS_DIR/sync_off_correctness.json"
    python3 - "$SERVE_SYNC" <<\PYEOF
import re
import sys

log_path = sys.argv[1]
with open(log_path, "rb") as log_file:
    text = log_file.read().decode("utf-8", errors="replace").replace("\r", "\n")

pattern = re.compile(
    r"get_num_new_matched_tokens, req-([^,]+), externally-cached tokens: (\d+), "
    r"locally-cached tokens: \d+, async=(True|False), selected_load_layers=(-?\d+)"
)
sync_hits = []
for match in pattern.finditer(text):
    tokens = int(match.group(2))
    if tokens > 0:
        sync_hits.append(
            (match.group(1), tokens, match.group(3), int(match.group(4)))
        )

print("SYNC_OFF_HITS:", sync_hits)
if not sync_hits:
    raise AssertionError("no external hit recorded in serve_sync_off.log")
for req_id, _tokens, is_async, selected_layers in sync_hits:
    if is_async != "False":
        raise AssertionError(f"expected async=False for {req_id}, got {is_async}")
    if selected_layers != 0:
        raise AssertionError(
            f"expected selected_load_layers=0 for {req_id}, got {selected_layers}"
        )
for marker in ("Traceback", "AssertionError", "StagingPool exhausted", "Failed to load"):
    if marker in text:
        raise AssertionError(f"found {marker} in {log_path}")
print("PASS: restored sync load verified on vLLM 0.33.0")
PYEOF
    stop_serve
    echo "ALL_PASS" > "$STATUS_FILE"
    echo "=== REBASE_E2E_ALL_PASS ==="
' 2>&1 | tee "$RUN_LOG"
rc=${PIPESTATUS[0]}
if [[ "$rc" -ne 0 ]]; then
    echo "FAILED_RC=$rc" > "$STATUS_FILE"
fi
echo "REBASE_E2E_EXIT=$rc" | tee -a "$RUN_LOG"
exit "$rc"
