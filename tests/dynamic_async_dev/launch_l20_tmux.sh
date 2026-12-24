#!/bin/bash
set -euo pipefail

BASE_DIR=/home/qiuyu/iaxl-dynamic-async-exp
REPO_ROOT="$BASE_DIR/iaxl-dynamic-async"
VLLM_SCHEDULER="$BASE_DIR/vllm_patch/scheduler.py"
IMAGE=${IMAGE:-vllm-iaxl-dev:1.6.0}
CONTAINER_NAME=${CONTAINER_NAME:-iaxl-l20-qwen3-32b-sched-qiuyu}
RUN_TS=$(date +'%Y%m%d_%H%M%S')
RESULTS_DIR=${RESULTS_DIR:-tests/dynamic_async_dev/results/L20_Qwen3-32B_tp4_nozip_${RUN_TS}}

mkdir -p "$REPO_ROOT/$RESULTS_DIR" "$REPO_ROOT/_data"

DOCKER_ARGS=(
    --rm
    --privileged
    --pid host
    --net host
    --runtime nvidia
    --gpus all
    --entrypoint ""
    --name "$CONTAINER_NAME"
    -e "HF_HOME=/_data/hf_home"
    -e "IAXL_IN_CONTAINER=1"
    -e "IAXL_VERSION=1.6.0"
    -e "DEVICE=cuda"
    -e "RESULTS_DIR=$RESULTS_DIR"
    -e "http_proxy=${http_proxy:-}"
    -e "https_proxy=${https_proxy:-}"
    -e "no_proxy=localhost,127.0.0.1"
    -v /dev:/dev
    -v "$REPO_ROOT/_data:/_data"
    -v "$REPO_ROOT:$REPO_ROOT"
    -v /media/hf_models:/media/hf_models:ro
    -v "$VLLM_SCHEDULER:/usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/scheduler.py:ro"
    -w "$REPO_ROOT"
)

echo "Launching container $CONTAINER_NAME with image $IMAGE on $(hostname)"
echo "Results dir: $REPO_ROOT/$RESULTS_DIR"

set +e
docker run "${DOCKER_ARGS[@]}" "$IMAGE" bash -c '
    set -euo pipefail
    echo "=== Building and installing iaxl editable ==="
    pip install -e . --no-build-isolation
    echo "=== Verifying patched vLLM scheduler ==="
    python3 -c "import inspect, vllm.v1.core.sched.scheduler as s; src = inspect.getsource(s.Scheduler.__init__); assert \"KVSHRINK_SCHED_MAX_PREFILL_REQS\" in src and \"KVSHRINK_SCHED_LOAD_TOKEN_BUDGET\" in src; print(\"PATCHED_SCHEDULER_VERIFIED\")"
    echo "=== Starting L20 Step 1 Sweep ==="
    bash "'"$REPO_ROOT"'/tests/dynamic_async_dev/run_l20_step1_sweep.sh"
' 2>&1 | tee "$REPO_ROOT/$RESULTS_DIR/host_container.log"
rc=${PIPESTATUS[0]}
echo "STEP1_L20_EXIT=$rc" | tee -a "$REPO_ROOT/$RESULTS_DIR/host_container.log"
exit "$rc"
