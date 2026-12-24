#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
VLLM_SCHEDULER=/home/pese/qiuyu/vllm-0.29.0/vllm/v1/core/sched/scheduler.py
IMAGE=${IMAGE:-vllm-iaxl-dev-pr70:1.6.0}
CONTAINER_NAME=${CONTAINER_NAME:-iaxl-6000d-qwen3-32b-tp8-sched-qiuyu}
RUN_TS=$(date +'%Y%m%d_%H%M%S')
RESULTS_DIR=${RESULTS_DIR:-tests/dynamic_async_dev/results/6000D_Qwen3-32B_tp8_nozip_${RUN_TS}}

mkdir -p "$REPO_ROOT/$RESULTS_DIR" "$REPO_ROOT/_data"
git -C /home/pese/qiuyu/vllm-0.29.0 rev-parse HEAD > "$REPO_ROOT/$RESULTS_DIR/git_commit_vllm.txt"
git -C /home/pese/qiuyu/vllm-0.29.0 diff > "$REPO_ROOT/$RESULTS_DIR/git_diff_vllm.patch"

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
    -v /media/model-space:/media/model-space:ro
    -v "$VLLM_SCHEDULER:/usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/scheduler.py:ro"
    -w "$REPO_ROOT"
)

if [[ -d /run/qat ]]; then
    DOCKER_ARGS+=(-v /run/qat:/run/qat)
fi

echo "Launching container $CONTAINER_NAME with image $IMAGE on $(hostname)"
echo "Results dir: $REPO_ROOT/$RESULTS_DIR"

set +e
docker run "${DOCKER_ARGS[@]}" "$IMAGE" bash -c '
    set -euo pipefail
    git config --global --add safe.directory "'"$REPO_ROOT"'"
    echo "=== Installing iaxl editable ==="
    pip install -e . --no-build-isolation
    echo "=== Verifying patched vLLM scheduler ==="
    python3 -c "import inspect, vllm.v1.core.sched.scheduler as s; src = inspect.getsource(s.Scheduler.__init__); assert \"KVSHRINK_SCHED_MAX_PREFILL_REQS\" in src and \"KVSHRINK_SCHED_LOAD_TOKEN_BUDGET\" in src; print(\"PATCHED_SCHEDULER_VERIFIED\")"
    echo "=== Starting 6000D TP8 Sweep ==="
    bash "'"$REPO_ROOT"'/tests/dynamic_async_dev/run_6000d_tp8_sweep.sh"
' 2>&1 | tee "$REPO_ROOT/$RESULTS_DIR/host_container.log"
rc=${PIPESTATUS[0]}
echo "TP8_6000D_EXIT=$rc" | tee -a "$REPO_ROOT/$RESULTS_DIR/host_container.log"
exit "$rc"
