#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
IMAGE=${IMAGE:-vllm-iaxl-dev-pr70:1.6.0}
CONTAINER_NAME=${CONTAINER_NAME:-iaxl-qwen3-32b-phase2-verify-qiuyu}
MODEL=${MODEL:-/media/model-space/Qwen3-32B}
MODEL_MOUNT=${MODEL_MOUNT:-/media/model-space}
TP_SIZE=${TP_SIZE:-8}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
PORT=${PORT:-8180}
IAXL_API_CONTROLLER_PORT=${IAXL_API_CONTROLLER_PORT:-18750}
IAXL_API_WORKER_BASE_PORT=${IAXL_API_WORKER_BASE_PORT:-18850}
DDR_POOL_TOTAL_GB=${DDR_POOL_TOTAL_GB:-680}
SCRATCH_POOL_GB=${SCRATCH_POOL_GB:-8}
LOAD_TOKEN_BUDGET=${LOAD_TOKEN_BUDGET:-65536}
PREFETCH_BUDGET_RATIO=${PREFETCH_BUDGET_RATIO:-2.0}
E2E_BASE_BLOCKS=${E2E_BASE_BLOCKS:-380}
E2E_MIN_BURST_HIT_TOKENS=${E2E_MIN_BURST_HIT_TOKENS:-20000}
E2E_GATE_PREFIX_BLOCKS=${E2E_GATE_PREFIX_BLOCKS:-300}
E2E_GATE_UNCACHED_BLOCKS=${E2E_GATE_UNCACHED_BLOCKS:-170}
E2E_MIN_GATE_HIT_TOKENS=${E2E_MIN_GATE_HIT_TOKENS:-15000}
RUN_TS=$(date +'%Y%m%d_%H%M%S')
RESULTS_DIR=${RESULTS_DIR:-tests/dynamic_async_dev/results/phase2_verify_${RUN_TS}}

mkdir -p "$REPO_ROOT/$RESULTS_DIR" "$REPO_ROOT/_data"
STATUS_FILE="$REPO_ROOT/$RESULTS_DIR/status.txt"
RUN_LOG="$REPO_ROOT/$RESULTS_DIR/run.log"
SERVE_LOG="$REPO_ROOT/$RESULTS_DIR/serve.log"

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
signal_stage3() {
    if [[ -n "${STAGE3_SIGNAL_CHANNEL:-}" ]]; then
        tmux wait-for -S "$STAGE3_SIGNAL_CHANNEL" 2>/dev/null || true
    fi
}
trap signal_stage3 EXIT

if ! check_target_gpus_free "$CUDA_VISIBLE_DEVICES"; then
    echo "FAILED_GPU_BUSY" > "$STATUS_FILE"
    exit 1
fi

echo "Launching container $CONTAINER_NAME with image $IMAGE on $(hostname) GPUs=$CUDA_VISIBLE_DEVICES TP=$TP_SIZE"
echo "Results dir: $REPO_ROOT/$RESULTS_DIR"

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
    -e "SCRATCH_POOL_GB=$SCRATCH_POOL_GB"
    -e "LOAD_TOKEN_BUDGET=$LOAD_TOKEN_BUDGET"
    -e "PREFETCH_BUDGET_RATIO=$PREFETCH_BUDGET_RATIO"
    -e "E2E_BASE_BLOCKS=$E2E_BASE_BLOCKS"
    -e "E2E_MIN_BURST_HIT_TOKENS=$E2E_MIN_BURST_HIT_TOKENS"
    -e "E2E_GATE_PREFIX_BLOCKS=$E2E_GATE_PREFIX_BLOCKS"
    -e "E2E_GATE_UNCACHED_BLOCKS=$E2E_GATE_UNCACHED_BLOCKS"
    -e "E2E_MIN_GATE_HIT_TOKENS=$E2E_MIN_GATE_HIT_TOKENS"
    -e "RESULTS_DIR=$REPO_ROOT/$RESULTS_DIR"
    -e "STATUS_FILE=$STATUS_FILE"
    -e "SERVE_LOG=$SERVE_LOG"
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

    git config --global --add safe.directory "'"$REPO_ROOT"'"
    export PYTHONPATH="'"$REPO_ROOT"':${PYTHONPATH:-}"

    echo "STAGE 1/5: syntax" > "$STATUS_FILE"
    echo "=== [STAGE 1/5] bash -n and py_compile ==="
    bash -n setvars.sh tests/dynamic_async_dev/run_6000d_tp8_sweep.sh
    python3 -m py_compile \
        kvshrink/async_load_config.py \
        kvshrink/kvshrink_connector.py \
        iaxl/kvflow/flow.py \
        iaxl/kvstore/kvstore.py \
        iaxl/remote_pool/kvstore_remote.py \
        tests/dynamic_async_dev/test_phase2_load_budget.py \
        tests/dynamic_async_dev/verify_phase2_e2e.py

    echo "STAGE 2/5: build" > "$STATUS_FILE"
    echo "=== [STAGE 2/5] pip install -e . --no-build-isolation ==="
    pip install -e . --no-build-isolation

    echo "STAGE 3/5: unit_tests" > "$STATUS_FILE"
    echo "=== [STAGE 3/5] Phase 2 unit tests & iaxl_unittest ==="
    python3 tests/dynamic_async_dev/test_phase2_load_budget.py -v
    IAXL_QAT_ZIP_ENABLE=0 IAXL_CPU_ZIP_ENABLE=1 python3 tests/iaxl_unittest.py -v

    echo "STAGE 4/5: vllm_startup" > "$STATUS_FILE"
    echo "=== [STAGE 4/5] Starting unmodified vLLM TP=$TP_SIZE GPUs=$CUDA_VISIBLE_DEVICES (budget=$LOAD_TOKEN_BUDGET, ratio=$PREFETCH_BUDGET_RATIO, ScratchPool=${SCRATCH_POOL_GB}GB) ==="
    active_apps=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
    if [[ -n "$active_apps" ]]; then
        echo "ERROR: target GPUs ($CUDA_VISIBLE_DEVICES) became busy before vLLM start:" >&2
        echo "$active_apps" >&2
        exit 1
    fi
    export DP_SIZE=1
    export IAXL_KV_COMPRESSION=0
    export IAXL_QAT_ZIP_ENABLE=0
    export IAXL_IAA_ZIP_ENABLE=0
    export IAXL_CPU_ZIP_ENABLE=0
    export IAXL_DSA_GD_ENABLE=1
    export IAXL_KVSTORE_SKIP_COMPRESSION_LAYERS=0
    export IAXL_DDR_POOL_TOTAL_SIZE_GB="$DDR_POOL_TOTAL_GB"
    export IAXL_SCRATCH_POOL_SIZE_GB="$SCRATCH_POOL_GB"
    export IAXL_CACHE_DIR=/_data/phase2_verify_cache
    export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET="$LOAD_TOKEN_BUDGET"
    export KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO="$PREFETCH_BUDGET_RATIO"

    rm -rf "$IAXL_CACHE_DIR"
    mkdir -p "$IAXL_CACHE_DIR"
    source "'"$REPO_ROOT"'/setvars.sh"

    setsid bash -c '\''
        set -e
        export LD_PRELOAD="$IAXL_LD_PRELOAD${LD_PRELOAD:+:$LD_PRELOAD}"
        exec vllm serve "$MODEL" \
            --kv-transfer-config "{\"kv_connector\":\"KVShrinkConnector\",\"kv_connector_module_path\":\"kvshrink.kvshrink_connector\",\"kv_role\":\"kv_both\"}" \
            -tp "$TP_SIZE" \
            --trust-remote-code \
            --max-model-len 32768 \
            --port "$PORT" \
            --no-enable-prefix-caching \
            --gpu-memory-utilization 0.9
    '\'' > "$SERVE_LOG" 2>&1 &
    SERVE_PID=$!
    echo "vLLM serve pid=$SERVE_PID log=$SERVE_LOG"

    waited=0
    ready=0
    while (( waited < 600 )); do
        if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then
            ready=1
            echo "vLLM serve ready after ${waited}s"
            break
        fi
        if ! kill -0 "$SERVE_PID" 2>/dev/null; then
            echo "ERROR: vLLM serve exited before ready" >&2
            tail -n 60 "$SERVE_LOG" >&2
            exit 1
        fi
        sleep 5
        waited=$((waited + 5))
    done
    if [[ "$ready" -ne 1 ]]; then
        echo "ERROR: vLLM serve not ready within 600s" >&2
        tail -n 60 "$SERVE_LOG" >&2
        exit 1
    fi

    echo "STAGE 5/5: e2e_verify" > "$STATUS_FILE"
    echo "=== [STAGE 5/5] verify_hit_and_output & verify_phase2_e2e ==="
    python3 tests/dynamic_async_dev/verify_hit_and_output.py \
        --port "$PORT" \
        --model "$MODEL" \
        --serve-log "$SERVE_LOG" \
        --output-json "$RESULTS_DIR/correctness_gate.json"
    python3 tests/dynamic_async_dev/verify_phase2_e2e.py \
        --port "$PORT" \
        --model "$MODEL" \
        --serve-log "$SERVE_LOG" \
        --output-json "$RESULTS_DIR/phase2_e2e.json" \
        --base-blocks "$E2E_BASE_BLOCKS" \
        --min-burst-hit-tokens "$E2E_MIN_BURST_HIT_TOKENS" \
        --gate-prefix-blocks "$E2E_GATE_PREFIX_BLOCKS" \
        --gate-uncached-blocks "$E2E_GATE_UNCACHED_BLOCKS" \
        --min-gate-hit-tokens "$E2E_MIN_GATE_HIT_TOKENS"

    stop_serve
    echo "ALL_PASS" > "$STATUS_FILE"
    echo "=== PHASE2_VERIFY_ALL_PASS ==="
' 2>&1 | tee "$RUN_LOG" >(
    if [[ -n "${STAGE3_SIGNAL_CHANNEL:-}" ]]; then
        awk -v ch="$STAGE3_SIGNAL_CHANNEL" '
            /vLLM serve pid=/ && !sent {
                system("tmux wait-for -S " ch " 2>/dev/null || true")
                sent = 1
            }
        '
    else
        cat > /dev/null
    fi
)
rc=${PIPESTATUS[0]}
if [[ "$rc" -ne 0 ]]; then
    echo "FAILED_RC=$rc" > "$STATUS_FILE"
fi
echo "PHASE2_VERIFY_EXIT=$rc" | tee -a "$RUN_LOG"
exit "$rc"
