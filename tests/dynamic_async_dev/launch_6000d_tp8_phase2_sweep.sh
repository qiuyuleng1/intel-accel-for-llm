#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
IMAGE=${IMAGE:-vllm-iaxl-dev-pr70:1.6.0}
CONTAINER_NAME=${CONTAINER_NAME:-iaxl-6000d-qwen3-32b-tp8-phase2-sweep-qiuyu}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
IAXL_SCRATCH_POOL_SIZE_GB=${IAXL_SCRATCH_POOL_SIZE_GB:-8}
CONFIGS=${CONFIGS:-"budget_64k_prefetch_2x budget_64k_prefetch_1x budget_64k_prefetch_0 dynamic_async_default sync_unlimited"}
RUN_TS=$(date +'%Y%m%d_%H%M%S')
RESULTS_DIR=${RESULTS_DIR:-tests/dynamic_async_dev/results/6000D_Qwen3-32B_tp8_phase2_nozip_${RUN_TS}}

mkdir -p "$REPO_ROOT/$RESULTS_DIR" "$REPO_ROOT/_data"
STATUS_FILE="$REPO_ROOT/$RESULTS_DIR/status.txt"
HOST_LOG="$REPO_ROOT/$RESULTS_DIR/host_container.log"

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
signal_started() {
    if [[ -n "${START_SIGNAL_CHANNEL:-}" ]]; then
        tmux wait-for -S "$START_SIGNAL_CHANNEL" 2>/dev/null || true
    fi
}
trap signal_started EXIT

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
    -e "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    -e "IAXL_SCRATCH_POOL_SIZE_GB=$IAXL_SCRATCH_POOL_SIZE_GB"
    -e "CONFIGS=$CONFIGS"
    -e "RESULTS_DIR=$RESULTS_DIR"
    -e "STATUS_FILE=$STATUS_FILE"
    -e "http_proxy=${http_proxy:-}"
    -e "https_proxy=${https_proxy:-}"
    -e "no_proxy=localhost,127.0.0.1"
    -v /dev:/dev
    -v "$REPO_ROOT/_data:/_data"
    -v "$REPO_ROOT:$REPO_ROOT"
    -v /media/model-space:/media/model-space:ro
    -w "$REPO_ROOT"
)

if [[ -d /run/qat ]]; then
    DOCKER_ARGS+=(-v /run/qat:/run/qat)
fi

echo "Launching container $CONTAINER_NAME with image $IMAGE on $(hostname)"
echo "CONFIGS=[$CONFIGS] SCRATCH_POOL=${IAXL_SCRATCH_POOL_SIZE_GB}GB"
echo "Results dir: $REPO_ROOT/$RESULTS_DIR"

set +e
docker run "${DOCKER_ARGS[@]}" "$IMAGE" bash -c '
    set -eo pipefail
    git config --global --add safe.directory "'"$REPO_ROOT"'"
    export PYTHONPATH="'"$REPO_ROOT"':${PYTHONPATH:-}"

    echo "STAGE 1/3: build_and_ut" > "$STATUS_FILE"
    echo "=== Installing iaxl editable ==="
    pip install -e . --no-build-isolation
    echo "=== Verifying unmodified vLLM scheduler ==="
    python3 -c "import inspect, vllm, vllm.v1.core.sched.scheduler as s; src = inspect.getsource(s.Scheduler.__init__); assert \"KVSHRINK_SCHED_LOAD_TOKEN_BUDGET\" not in src; print(\"UNMODIFIED_VLLM_VERIFIED\", vllm.__version__)"
    echo "=== Running Phase 2 unit tests ==="
    python3 tests/dynamic_async_dev/test_phase2_load_budget.py -v
    IAXL_QAT_ZIP_ENABLE=0 IAXL_CPU_ZIP_ENABLE=1 python3 tests/iaxl_unittest.py -v

    echo "STAGE 2/3: gpu_precheck" > "$STATUS_FILE"
    active_apps=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
    if [[ -n "$active_apps" ]]; then
        echo "ERROR: target GPUs ($CUDA_VISIBLE_DEVICES) became busy before sweep start:" >&2
        echo "$active_apps" >&2
        exit 1
    fi

    echo "STAGE 3/3: sweep_running" > "$STATUS_FILE"
    echo "=== Starting 6000D TP8 Phase 2 Sweep ==="
    bash "'"$REPO_ROOT"'/tests/dynamic_async_dev/run_6000d_tp8_sweep.sh"
    echo "ALL_PASS" > "$STATUS_FILE"
' 2>&1 | tee "$HOST_LOG" >(
    if [[ -n "${START_SIGNAL_CHANNEL:-}" ]]; then
        awk -v ch="$START_SIGNAL_CHANNEL" '
            /serve pid=/ && !sent {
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
echo "TP8_6000D_PHASE2_EXIT=$rc" | tee -a "$HOST_LOG"
exit "$rc"
