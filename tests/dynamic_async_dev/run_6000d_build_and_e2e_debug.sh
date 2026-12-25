#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
cd "$REPO_ROOT"

DRY_RUN=${DRY_RUN:-0}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
TP_SIZE=${TP_SIZE:-2}
PORT=${PORT:-8186}
IAXL_API_CONTROLLER_PORT=${IAXL_API_CONTROLLER_PORT:-18780}
IAXL_API_WORKER_BASE_PORT=${IAXL_API_WORKER_BASE_PORT:-18880}
MODEL_32B=${MODEL_32B:-/media/model-space/Qwen3-32B}
MODEL_27B=${MODEL_27B:-/media/model-space/Qwen3.8-27B}
RUN_TS=$(date +'%Y%m%d_%H%M%S')
RESULTS_DIR="$REPO_ROOT/tests/dynamic_async_dev/results/6000D_dual_ratio_e2e_${RUN_TS}"
LATEST_LINK="$REPO_ROOT/tests/dynamic_async_dev/results/latest_6000D_dual_ratio_e2e"

source "$REPO_ROOT/setvars.sh"

if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY_RUN=1 IMAGE=$IAXL_DEV_DOCKER_IMAGE CONTAINER=$CONTAINER_NAME BASE=$IAXL_BASE_DOCKER_IMAGE GPUS=$CUDA_VISIBLE_DEVICES TP_SIZE=$TP_SIZE PORT=$PORT RESULTS_DIR=$RESULTS_DIR"
    exit 0
fi

mkdir -p "$RESULTS_DIR/suite1_qwen3_32b_capped" "$RESULTS_DIR/suite2_qwen38_27b_prefetch_only" "$REPO_ROOT/_data"
ln -sfn "$RESULTS_DIR" "$LATEST_LINK"
MASTER_LOG="$RESULTS_DIR/master.log"
STATUS_FILE="$RESULTS_DIR/status.txt"
exec > >(tee -a "$MASTER_LOG") 2>&1

echo "STARTING $(date +'%F %T')" > "$STATUS_FILE"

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

echo "[$(date '+%F %T')] STEP 1: docker build $IAXL_DEV_DOCKER_IMAGE from $IAXL_BASE_DOCKER_IMAGE"
echo "STEP 1: docker_build" > "$STATUS_FILE"
if ! docker image inspect "$IAXL_DEV_DOCKER_IMAGE" >/dev/null 2>&1; then
    docker build -f docker/Dockerfile.dev -t "$IAXL_DEV_DOCKER_IMAGE" . \
        --build-arg "BASE=$IAXL_BASE_DOCKER_IMAGE" \
        --build-arg "DEVICE=$DEVICE" \
        --build-arg IAXL_QATLIB_VERSION \
        --build-arg http_proxy --build-arg https_proxy --build-arg no_proxy
fi

echo "[$(date '+%F %T')] STEP 2: start container $CONTAINER_NAME"
echo "STEP 2: start_container" > "$STATUS_FILE"
if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    docker rm -f "$CONTAINER_NAME"
fi

RUN_ARGS=()
for arg in "${DOCKER_RUN_ARGS[@]}"; do
    if [[ "$arg" == "-it" || "$arg" == "--rm" ]]; then
        continue
    fi
    RUN_ARGS+=("$arg")
done
if [[ -d /media/model-space ]]; then
    RUN_ARGS+=("-v" "/media/model-space:/media/model-space:ro")
fi

docker run -d "${RUN_ARGS[@]}" "$IAXL_DEV_DOCKER_IMAGE" bash -c '
    for gid in $(id -G); do
        getent group "$gid" >/dev/null 2>&1 || groupadd -g "$gid" "hostgrp$gid" 2>/dev/null || true
    done
    git config --global --add safe.directory "$PWD"
    exec sleep infinity
'

echo "[$(date '+%F %T')] STEP 3: editable install + C++/Python/QAT unit tests"
echo "STEP 3: build_and_ut" > "$STATUS_FILE"
docker exec -w "$REPO_ROOT" "$CONTAINER_NAME" bash -c '
    set -euo pipefail
    pip install -e . --verbose --no-build-isolation
    g++ -std=c++17 -O2 -pthread -Iiaxl/csrc/include \
        tests/dynamic_async_dev/test_task_queue_hysteresis.cpp \
        -o tests/dynamic_async_dev/test_task_queue_hysteresis
    ./tests/dynamic_async_dev/test_task_queue_hysteresis
    rm -f tests/dynamic_async_dev/test_task_queue_hysteresis
    python3 tests/dynamic_async_dev/test_phase2_load_budget.py
    source setvars.sh >/dev/null
    CUDA_VISIBLE_DEVICES=0 python3 tests/iaxl_unittest.py -v
'

run_e2e_suite() {
    local suite_name=$1
    local suite_dir=$2
    local model_path=$3
    local gpu_util=$4
    local staging_gb=$5
    local max_batched=$6
    local extra_vllm_args=$7
    local env_exports=$8
    local repeat_blocks=$9
    local burst_repeat_blocks=${10}
    local burst_prompts=${11}
    local burst_extra_cold=${12}
    local expect_min_groups=${13}

    echo "[$(date '+%F %T')] E2E SUITE: $suite_name model=$model_path"
    echo "E2E: $suite_name" > "$STATUS_FILE"
    check_target_gpus_free "$CUDA_VISIBLE_DEVICES"

    local serve_log="$suite_dir/serve.log"
    local report_json="$suite_dir/e2e_report.json"
    local cache_dir="/_data/e2e_cache_${suite_name}_${RUN_TS}"

    docker exec -w "$REPO_ROOT" \
        -e "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" \
        -e "TP_SIZE=$TP_SIZE" \
        -e "DP_SIZE=1" \
        -e "MODEL=$model_path" \
        -e "PORT=$PORT" \
        -e "IAXL_API_CONTROLLER_PORT=$IAXL_API_CONTROLLER_PORT" \
        -e "IAXL_API_WORKER_BASE_PORT=$IAXL_API_WORKER_BASE_PORT" \
        -e "IAXL_KV_COMPRESSION=1" \
        -e "IAXL_QAT_ZIP_ENABLE=1" \
        -e "IAXL_IAA_ZIP_ENABLE=0" \
        -e "IAXL_CPU_ZIP_ENABLE=0" \
        -e "IAXL_DSA_GD_ENABLE=0" \
        -e "IAXL_DDR_POOL_TOTAL_SIZE_GB=160" \
        -e "IAXL_STAGING_POOL_SIZE_GB=$staging_gb" \
        -e "IAXL_CACHE_DIR=$cache_dir" \
        -e "IAXL_E2E_DRAIN_PROBE=1" \
        -e "GPU_UTIL=$gpu_util" \
        -e "MAX_BATCHED=$max_batched" \
        -e "EXTRA_VLLM_ARGS=$extra_vllm_args" \
        -e "SERVE_LOG=$serve_log" \
        -e "REPORT_JSON=$report_json" \
        -e "REPEAT_BLOCKS=$repeat_blocks" \
        -e "BURST_REPEAT_BLOCKS=$burst_repeat_blocks" \
        -e "BURST_PROMPTS=$burst_prompts" \
        -e "BURST_EXTRA_COLD=$burst_extra_cold" \
        -e "EXPECT_MIN_GROUPS=$expect_min_groups" \
        -e 'KV_TRANSFER_CONFIG={"kv_connector":"KVShrinkConnector","kv_connector_module_path":"kvshrink.kvshrink_connector","kv_role":"kv_both"}' \
        "$CONTAINER_NAME" bash -c "
            set -euo pipefail
            SERVE_PID=\"\"
            stop_serve() {
                if [[ -n \"\$SERVE_PID\" ]]; then
                    kill -TERM -- \"-\$SERVE_PID\" 2>/dev/null || true
                    for _ in \$(seq 1 30); do
                        if ! kill -0 \"\$SERVE_PID\" 2>/dev/null; then
                            break
                        fi
                        sleep 2
                    done
                    kill -KILL -- \"-\$SERVE_PID\" 2>/dev/null || true
                    wait \"\$SERVE_PID\" 2>/dev/null || true
                    SERVE_PID=\"\"
                fi
                rm -rf \"\$IAXL_CACHE_DIR\"
            }
            trap stop_serve EXIT INT TERM

            $env_exports
            rm -rf \"\$IAXL_CACHE_DIR\"
            mkdir -p \"\$IAXL_CACHE_DIR\"
            source setvars.sh

            export PYTHONPATH=\"\$PWD/tests/dynamic_async_dev/e2e_probe_hook:\$PWD:\${PYTHONPATH:-}\"
            setsid bash -c '
                set -e
                export LD_PRELOAD=\"\$IAXL_LD_PRELOAD\${LD_PRELOAD:+:\$LD_PRELOAD}\"
                exec vllm serve \"\$MODEL\" \
                    --kv-transfer-config \"\$KV_TRANSFER_CONFIG\" \
                    -tp \"\$TP_SIZE\" \
                    --trust-remote-code \
                    --max-model-len 32768 \
                    --max-num-batched-tokens \"\$MAX_BATCHED\" \
                    --port \"\$PORT\" \
                    --no-enable-prefix-caching \
                    --gpu-memory-utilization \"\$GPU_UTIL\" \
                    \$EXTRA_VLLM_ARGS
            ' > \"\$SERVE_LOG\" 2>&1 &
            SERVE_PID=\$!

            waited=0
            ready=0
            while (( waited < 600 )); do
                if curl -sf \"http://127.0.0.1:\$PORT/v1/models\" >/dev/null 2>&1; then
                    ready=1
                    echo \"vLLM serve ready after \${waited}s\"
                    break
                fi
                if ! kill -0 \"\$SERVE_PID\" 2>/dev/null; then
                    echo \"ERROR: vLLM serve exited before ready\" >&2
                    tail -n 80 \"\$SERVE_LOG\" >&2
                    exit 1
                fi
                sleep 5
                waited=\$((waited + 5))
            done
            if [[ \"\$ready\" -ne 1 ]]; then
                echo \"ERROR: vLLM serve timed out\" >&2
                tail -n 80 \"\$SERVE_LOG\" >&2
                exit 1
            fi

            python3 tests/dynamic_async_dev/verify_drain_and_modes_e2e.py \
                --port \"\$PORT\" \
                --model \"\$MODEL\" \
                --serve-log \"\$SERVE_LOG\" \
                --output-json \"\$REPORT_JSON\" \
                --repeat-blocks \"\$REPEAT_BLOCKS\" \
                --burst-repeat-blocks \"\$BURST_REPEAT_BLOCKS\" \
                --burst-prompts \"\$BURST_PROMPTS\" \
                --burst-extra-cold \"\$BURST_EXTRA_COLD\" \
                --expect-min-groups \"\$EXPECT_MIN_GROUPS\"
        "
    sleep 3
}

run_e2e_suite \
    "suite1_qwen3_32b_capped" \
    "$RESULTS_DIR/suite1_qwen3_32b_capped" \
    "$MODEL_32B" \
    "0.52" \
    "6" \
    "4096" \
    "--block-size 16" \
    "export KVSHRINK_VLLM_KV_ASYNC_LOAD_ENABLED=1
     export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET=16384
     export KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO=1.0
     export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET_PROMOTE_CAP=1
     export KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS=0
     export KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS=0
     export KVSHRINK_VLLM_KV_PREFETCH_TOKEN_BUDGET=0
     export KVSHRINK_VLLM_KV_EARLY_START_LAYERS=2" \
    "80" \
    "140" \
    "10" \
    "4" \
    "1"

run_e2e_suite \
    "suite2_qwen38_27b_prefetch_only" \
    "$RESULTS_DIR/suite2_qwen38_27b_prefetch_only" \
    "$MODEL_27B" \
    "0.50" \
    "6" \
    "8192" \
    "--mamba-cache-mode align" \
    "export KVSHRINK_VLLM_KV_ASYNC_LOAD_ENABLED=1
     export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET=0
     export KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO=2.0
     export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET_PROMOTE_CAP=0
     export KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS=0
     export KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS=0
     export KVSHRINK_VLLM_KV_PREFETCH_TOKEN_BUDGET=65536
     export KVSHRINK_VLLM_KV_EARLY_START_LAYERS=2" \
    "90" \
    "140" \
    "8" \
    "4" \
    "2"

echo "[$(date '+%F %T')] STEP 5: verify GPUs freed"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "DONE_ALL_PASS $(date +'%F %T')" > "$STATUS_FILE"
echo "[$(date '+%F %T')] 6000D_BUILD_AND_E2E_DONE rc=0"
