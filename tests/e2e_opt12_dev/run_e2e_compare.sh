#!/usr/bin/env bash
set -eo pipefail

REPO_DIR="/home/pese/qiuyu/iaxl_kvstore_hotpot"
DEV_DIR="$REPO_DIR/tests/e2e_opt12_dev"
CONTAINER_NAME="iaxl-e2e-opt12-qiuyu"
IMAGE_NAME="vllm-iaxl-dev-pr70:1.6.0"
MODEL_PATH="/media/model-space/Qwen3-32B"
HOST_UID=$(id -u)
HOST_GID=$(id -g)

cd "$REPO_DIR"
mkdir -p "$REPO_DIR/_data"

TS=$(date +%Y%m%d_%H%M%S)
RESULTS_DIR="$DEV_DIR/results/Qwen3-32B_tp8_32k_qat_iaa_dsa_${TS}"
mkdir -p "$RESULTS_DIR"
ln -sfn "$RESULTS_DIR" "$DEV_DIR/results/latest"

echo "RESULTS_DIR=$RESULTS_DIR"
echo "MODEL=$MODEL_PATH IMAGE=$IMAGE_NAME CONTAINER=$CONTAINER_NAME"

export CONTAINER_NAME="$CONTAINER_NAME"
export IAXL_DEV_DOCKER_IMAGE="$IMAGE_NAME"
export MODEL="$MODEL_PATH"
export TP_SIZE=8
export DP_SIZE=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export IAXL_KV_COMPRESSION=1
export IAXL_QAT_ZIP_ENABLE=1
export IAXL_IAA_ZIP_ENABLE=1
export IAXL_CPU_ZIP_ENABLE=0
export IAXL_DSA_GD_ENABLE=1
export IAXL_DDR_POOL_TOTAL_SIZE_GB=320
export IAXL_SCRATCH_POOL_SIZE_GB=48

source "$REPO_DIR/setvars.sh"

DETACHED_ARGS=()
for arg in "${DOCKER_RUN_ARGS[@]}"; do
    if [[ "$arg" == "--rm" || "$arg" == "-it" ]]; then
        continue
    fi
    DETACHED_ARGS+=("$arg")
done

if docker ps -a --format "{{.Names}}" | grep -qx "$CONTAINER_NAME"; then
    docker rm -f "$CONTAINER_NAME" >/dev/null
fi

echo "=== Starting container $CONTAINER_NAME ($IMAGE_NAME) ==="
docker run -d "${DETACHED_ARGS[@]}" "$IMAGE_NAME" sleep infinity >/dev/null

run_one_branch() {
    local branch=$1
    local config_name=$2
    echo ""
    echo "==========================================================="
    echo "=== Running $config_name on branch $branch ($(date +'%F %T')) ==="
    echo "==========================================================="

    cd "$REPO_DIR"
    git checkout "$branch"
    git rev-parse HEAD

    echo "--- Building torch_ext for $config_name ($branch) ---"
    docker exec -w "$REPO_DIR" "$CONTAINER_NAME" bash -lc '
set -eo pipefail
git config --global --add safe.directory "$PWD"
pip install -e . --no-build-isolation
' 2>&1 | tee "$RESULTS_DIR/build_${config_name}.log"

    echo "--- Running vllm bench serve for $config_name ---"
    docker exec -w "$REPO_DIR" "$CONTAINER_NAME" bash -lc "
set -eo pipefail
export REPO_ROOT='$REPO_DIR'
export MODEL='$MODEL_PATH'
export TP_SIZE=8
export DP_SIZE=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PORT=8310
export IAXL_API_CONTROLLER_PORT=19700
export IAXL_API_WORKER_BASE_PORT=19800
export MAX_MODEL_LEN=40960
export BLOCK_SIZE=16
export LEN_CONCURRENCY='32000:1,32'
export HIT_RATES='80 100'
export NUM_PROMPTS_BY_CONCURRENCY='1:10 32:192'
export IAXL_KV_COMPRESSION=1
export IAXL_QAT_ZIP_ENABLE=1
export IAXL_IAA_ZIP_ENABLE=1
export IAXL_CPU_ZIP_ENABLE=0
export IAXL_DSA_GD_ENABLE=1
export IAXL_KVSTORE_SKIP_COMPRESSION_LAYERS=1
export IAXL_SCRATCH_POOL_SIZE_GB=48
export IAXL_DDR_POOL_TOTAL_SIZE_GB=320
export E2E_HIT_CHECK_SCRIPT='$DEV_DIR/check_e2e_hit.py'
export CONFIGS='$config_name'
export RESULTS_DIR='$RESULTS_DIR'
bash '$DEV_DIR/kvshrink-benchmark.sh'
"

    echo "--- GPU check after $config_name ---"
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
}

cleanup() {
    docker exec "$CONTAINER_NAME" bash -lc "chown -R ${HOST_UID}:${HOST_GID} '$RESULTS_DIR'" 2>/dev/null || true
    cd "$REPO_DIR"
    git checkout perf/kvstore-opt12-dev >/dev/null 2>&1 || true
}
trap cleanup EXIT

run_one_branch "main" "kvshrink-baseline"
run_one_branch "perf/kvstore-opt12-dev" "kvshrink-opt12"

echo ""
echo "=== SUMMARY CSV ==="
cat "$RESULTS_DIR/summary.csv"
echo "=== E2E_COMPARE_DONE exit=0 results_dir=$RESULTS_DIR ==="
