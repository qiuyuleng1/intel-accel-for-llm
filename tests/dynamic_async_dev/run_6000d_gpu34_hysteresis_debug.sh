#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
IMAGE=${IMAGE:-tangyang/vllm-iaxl:0.33.0}
CONTAINER_NAME=${CONTAINER_NAME:-iaxl-qwen3-32b-gpu34-hysteresis-qiuyu}
MODEL=${MODEL:-/media/model-space/Qwen3-32B}
MODEL_MOUNT=${MODEL_MOUNT:-/media/model-space}
TP_SIZE=${TP_SIZE:-2}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3,4}
PORT=${PORT:-8184}
IAXL_API_CONTROLLER_PORT=${IAXL_API_CONTROLLER_PORT:-18770}
IAXL_API_WORKER_BASE_PORT=${IAXL_API_WORKER_BASE_PORT:-18870}
DDR_POOL_TOTAL_GB=${DDR_POOL_TOTAL_GB:-200}
STAGING_POOL_GB=${STAGING_POOL_GB:-16}
LOAD_TOKEN_BUDGET=${LOAD_TOKEN_BUDGET:-32768}
PREFETCH_BUDGET_RATIO=${PREFETCH_BUDGET_RATIO:-2.0}
INPUT_LEN=${INPUT_LEN:-16000}
OUTPUT_LEN=${OUTPUT_LEN:-64}
CONCURRENCY=${CONCURRENCY:-12}
NUM_PROMPTS=${NUM_PROMPTS:-72}
DRY_RUN=${DRY_RUN:-0}
RUN_TS=$(date +'%Y%m%d_%H%M%S')
RESULTS_DIR=${RESULTS_DIR:-tests/dynamic_async_dev/results/6000D_Qwen3-32B_tp2_gpu34_hysteresis_${RUN_TS}}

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
    -e "INPUT_LEN=$INPUT_LEN"
    -e "OUTPUT_LEN=$OUTPUT_LEN"
    -e "CONCURRENCY=$CONCURRENCY"
    -e "NUM_PROMPTS=$NUM_PROMPTS"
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
    export DP_SIZE=1
    export IAXL_KV_COMPRESSION=0
    export IAXL_QAT_ZIP_ENABLE=0
    export IAXL_IAA_ZIP_ENABLE=0
    export IAXL_CPU_ZIP_ENABLE=0
    export IAXL_DSA_GD_ENABLE=1
    export IAXL_KVSTORE_SKIP_COMPRESSION_LAYERS=0
    export IAXL_DDR_POOL_TOTAL_SIZE_GB="$DDR_POOL_TOTAL_GB"
    export IAXL_STAGING_POOL_SIZE_GB="$STAGING_POOL_GB"
    export IAXL_CACHE_DIR=/_data/gpu34_hysteresis_cache
    export KVSHRINK_VLLM_KV_ASYNC_LOAD_ENABLED=1
    export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET="$LOAD_TOKEN_BUDGET"
    export KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO="$PREFETCH_BUDGET_RATIO"
    export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET_PROMOTE_CAP=1
    export KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS=0
    export KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS=0

    echo "STAGE 1/4: editable_install" > "$STATUS_FILE"
    pip install -e . --no-build-isolation --no-deps

    rm -rf "$IAXL_CACHE_DIR"
    mkdir -p "$IAXL_CACHE_DIR"
    source "'"$REPO_ROOT"'/setvars.sh"

    echo "STAGE 2/4: start_vllm" > "$STATUS_FILE"
    setsid bash -c '\''
        set -e
        export LD_PRELOAD="$IAXL_LD_PRELOAD${LD_PRELOAD:+:$LD_PRELOAD}"
        exec vllm serve "$MODEL" \
            --kv-transfer-config "{\"kv_connector\":\"KVShrinkConnector\",\"kv_connector_module_path\":\"kvshrink.kvshrink_connector\",\"kv_role\":\"kv_both\"}" \
            -tp "$TP_SIZE" \
            --trust-remote-code \
            --block-size 16 \
            --max-model-len 32768 \
            --max-num-batched-tokens 8192 \
            --port "$PORT" \
            --no-enable-prefix-caching \
            --gpu-memory-utilization 0.85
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

    echo "STAGE 3/4: correctness_and_stress" > "$STATUS_FILE"
    python3 tests/dynamic_async_dev/verify_hit_and_output.py \
        --port "$PORT" \
        --model "$MODEL" \
        --serve-log "$SERVE_LOG" \
        --output-json "$RESULTS_DIR/correctness.json"

    prefix_len=$((INPUT_LEN * 95 / 100))
    random_len=$((INPUT_LEN - prefix_len))
    echo "=== Prewarm hit 100% (input=$INPUT_LEN, prompts=$((CONCURRENCY * 2)), con=$CONCURRENCY) ==="
    vllm bench serve \
        --backend vllm \
        --model "$MODEL" \
        --tokenizer "$MODEL" \
        --dataset-name random \
        --host 127.0.0.1 \
        --port "$PORT" \
        --random-input-len 0 \
        --random-prefix-len "$INPUT_LEN" \
        --random-output-len "$OUTPUT_LEN" \
        --ignore-eos \
        --seed 10000 \
        --trust-remote-code \
        --request-rate inf \
        --num-warmups 0 \
        --num-prompts $((CONCURRENCY * 2)) \
        --max-concurrency "$CONCURRENCY" \
        > "$RESULTS_DIR/prewarm.log" 2>&1

    echo "=== Sustained hit 95% stress (input=$INPUT_LEN, out=$OUTPUT_LEN, con=$CONCURRENCY, prompts=$NUM_PROMPTS) ==="
    vllm bench serve \
        --backend vllm \
        --model "$MODEL" \
        --tokenizer "$MODEL" \
        --dataset-name random \
        --host 127.0.0.1 \
        --port "$PORT" \
        --random-input-len "$random_len" \
        --random-prefix-len "$prefix_len" \
        --random-output-len "$OUTPUT_LEN" \
        --ignore-eos \
        --percentile-metrics "ttft,tpot" \
        --metric-percentiles "50,95" \
        --seed 10107 \
        --trust-remote-code \
        --request-rate inf \
        --num-warmups 3 \
        --num-prompts "$NUM_PROMPTS" \
        --max-concurrency "$CONCURRENCY" \
        --save-result \
        --result-dir "$RESULTS_DIR" \
        --result-filename "hit95_stress.json" \
        > "$RESULTS_DIR/hit95_stress.log" 2>&1

    echo "STAGE 4/4: verify_logs" > "$STATUS_FILE"
    python3 - "$SERVE_LOG" "$RESULTS_DIR/hit95_stress.json" <<\PYEOF
import json
import re
import sys

serve_log, result_json = sys.argv[1], sys.argv[2]
with open(serve_log, "rb") as log_file:
    text = log_file.read().decode("utf-8", errors="replace").replace("\r", "\n")

bench_result = json.load(open(result_json, "r", encoding="utf-8"))
staging_waits = text.count("StagingPool exhausted")
unzip_misses = text.count("cache miss on unzip")
fatal_markers = ("Traceback", "AssertionError", "Failed to load", "IAXL_CHECK")
found_fatal = []
for marker in fatal_markers:
    if marker in text:
        found_fatal.append(marker)

gpu_kv_usages = []
for match in re.finditer(r"GPU KV cache usage:\s*([0-9.]+)%", text):
    gpu_kv_usages.append(float(match.group(1)))
for match in re.finditer(r"GPU KV cache used:\s*([0-9.]+)%", text):
    gpu_kv_usages.append(float(match.group(1)))

mon_groups = []
for match in re.finditer(r"\[monitor\]\[rank0\] \| mem pool [^|]+ (\d+) grp", text):
    mon_groups.append(int(match.group(1)))

completed = bench_result.get("completed")
duration = bench_result.get("duration", 0)
mean_ttft = bench_result.get("mean_ttft_ms", 0)
p50_ttft = bench_result.get("median_ttft_ms", 0)
mean_tpot = bench_result.get("mean_tpot_ms", 0)
out_tput = bench_result.get("output_throughput", 0)
max_kv = max(gpu_kv_usages) if gpu_kv_usages else -1.0
print(
    f"HIT95_STRESS: completed={completed}, dur={duration:.2f}s, "
    f"mean_ttft={mean_ttft:.1f}ms, p50_ttft={p50_ttft:.1f}ms, "
    f"mean_tpot={mean_tpot:.1f}ms, out_tput={out_tput:.1f} tok/s"
)
print(
    f"LOG_AUDIT: staging_waits={staging_waits}, unzip_misses={unzip_misses}, "
    f"max_gpu_kv_pct={max_kv:.1f}%, mon_groups={mon_groups}, fatal={found_fatal}"
)
if bench_result.get("completed", 0) != bench_result.get("num_prompts", -1):
    raise AssertionError("not all stress prompts completed")
if staging_waits != 0:
    raise AssertionError(f"StagingPool exhausted {staging_waits} times")
if found_fatal:
    raise AssertionError(f"fatal markers found: {found_fatal}")
PYEOF

    stop_serve
    echo "ALL_PASS" > "$STATUS_FILE"
    echo "=== GPU34_HYSTERESIS_DEBUG_ALL_PASS ==="
' 2>&1 | tee "$RUN_LOG"
rc=${PIPESTATUS[0]}
if [[ "$rc" -ne 0 ]]; then
    echo "FAILED_RC=$rc" > "$STATUS_FILE"
fi
echo "GPU34_HYSTERESIS_EXIT=$rc" | tee -a "$RUN_LOG"
exit "$rc"
