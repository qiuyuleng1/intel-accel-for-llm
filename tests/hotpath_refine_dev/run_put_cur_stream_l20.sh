#!/usr/bin/env bash
# Verify the non-blocking stream wait of KVFlow.put() on the L20 host and measure it against the
# build without it. Needs the container of run_verify_l20.sh. Run it on that host:
#   bash tests/hotpath_refine_dev/run_put_cur_stream_l20.sh
set -uo pipefail

REPO_DIR="${REPO_DIR:-/home/qiuyu/iaxl_kvstore_hotpot_refine}"
DEV_DIR="$REPO_DIR/tests/hotpath_refine_dev"
CONTAINER_NAME="${CONTAINER_NAME:-iaxl-refine-qiuyu}"
GPUS="${GPUS:-0,1}"
TP_SIZE="${TP_SIZE:-2}"
QAT_DEVICES="${QAT_DEVICES:-0|1}"
DSA_CROSSOVER_KB="${DSA_CROSSOVER_KB:-0}"
CONTROLLER_PORT="${CONTROLLER_PORT:-19750}"
WORKER_BASE_PORT="${WORKER_BASE_PORT:-19850}"
# iaxl/csrc of this commit is the build without the change.
BASELINE_REF="${BASELINE_REF:-98d481b}"
HOST_UID=$(id -u)
HOST_GID=$(id -g)

TS=$(date +%Y%m%d_%H%M%S)
RESULTS_DIR="$DEV_DIR/results/put_cur_stream_l20_${TS}"
mkdir -p "$RESULTS_DIR"
ln -sfn "$RESULTS_DIR" "$DEV_DIR/results/latest_put_cur_stream"
exec > >(tee -a "$RESULTS_DIR/run.log") 2>&1
CHANGE_PATCH="$RESULTS_DIR/change_vs_baseline.patch"
SOURCES_ARE_BASELINE=0

log() {
    echo "[$(date +'%F %T')] $*"
}

gpu_max_mem_mib() {
    nvidia-smi -i "$GPUS" --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1
}

restore_changed_sources() {
    if (( SOURCES_ARE_BASELINE )); then
        git -C "$REPO_DIR" apply "$CHANGE_PATCH" && SOURCES_ARE_BASELINE=0
    fi
}

on_exit() {
    local exit_code=$?
    restore_changed_sources
    docker exec "$CONTAINER_NAME" bash -lc \
        "pkill -KILL -f '^python3 tests/hotpath_refine_dev/bench_put_cur_stream.py' || true" 2>/dev/null || true
    docker exec "$CONTAINER_NAME" bash -lc "chown -R ${HOST_UID}:${HOST_GID} '$RESULTS_DIR'" 2>/dev/null || true
    log "GPU $GPUS max memory used: $(gpu_max_mem_mib) MiB"
    log "=== PUT_CUR_STREAM_L20_DONE exit=$exit_code results_dir=$RESULTS_DIR ==="
}
trap on_exit EXIT
trap 'exit 130' INT TERM

build_extension() {
    local build_log=$1
    docker exec -w "$REPO_DIR" "$CONTAINER_NAME" bash -lc '
set -eo pipefail
git config --global --add safe.directory "$PWD"
pip install -e . --verbose --no-build-isolation
' > "$build_log" 2>&1
}

run_bench() {
    local samples_file=$1
    local bench_args=$2
    docker exec -w "$REPO_DIR" "$CONTAINER_NAME" bash -lc "
set -eo pipefail
export CUDA_VISIBLE_DEVICES='$GPUS'
export TP_SIZE='$TP_SIZE'
export KVSHRINK_QAT_DEVICES='$QAT_DEVICES'
export IAXL_KV_COMPRESSION=1 IAXL_QAT_ZIP_ENABLE=1 IAXL_IAA_ZIP_ENABLE=1 IAXL_CPU_ZIP_ENABLE=0
export IAXL_DSA_GD_ENABLE=1 IAXL_DSA_H2D_CROSSOVER_KB=$DSA_CROSSOVER_KB IAXL_DSA_D2H_CROSSOVER_KB=$DSA_CROSSOVER_KB
export IAXL_DDR_POOL_SIZE_GB=64
export IAXL_STAGING_POOL_SIZE_GB=4
export IAXL_API_CONTROLLER_PORT='$CONTROLLER_PORT'
export IAXL_API_WORKER_BASE_PORT='$WORKER_BASE_PORT'
export IAXL_CACHE_DIR='$RESULTS_DIR/kvcache_$(basename "$samples_file" .json)'
source setvars.sh
export LD_PRELOAD=\"\$IAXL_LD_PRELOAD\${LD_PRELOAD:+:\$LD_PRELOAD}\"
python3 tests/hotpath_refine_dev/bench_put_cur_stream.py --output '$samples_file' $bench_args
"
}

log "=== 0. Pre-flight: container $CONTAINER_NAME is running, GPUs $GPUS are free ==="
if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    log "ERROR: container $CONTAINER_NAME is not running; run run_verify_l20.sh first"
    exit 1
fi
nvidia-smi -i "$GPUS" --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
if (( $(gpu_max_mem_mib) >= 1000 )); then
    log "ERROR: GPUs $GPUS are occupied ($(gpu_max_mem_mib) MiB); aborting"
    exit 1
fi

log "=== 1. Code state; the change = git diff $BASELINE_REF -- iaxl/csrc ==="
{
    git -C "$REPO_DIR" rev-parse HEAD
    git -C "$REPO_DIR" status --short
    git -C "$REPO_DIR" diff | md5sum
} > "$RESULTS_DIR/code_state.txt" 2>&1
cat "$RESULTS_DIR/code_state.txt"
git -C "$REPO_DIR" diff "$BASELINE_REF" -- iaxl/csrc > "$CHANGE_PATCH" || exit 1
if [[ ! -s "$CHANGE_PATCH" ]]; then
    log "ERROR: iaxl/csrc does not differ from $BASELINE_REF; nothing to compare"
    exit 1
fi
git -C "$REPO_DIR" diff --stat "$BASELINE_REF" -- iaxl/csrc

log "=== 2. Build without the change (iaxl/csrc of $BASELINE_REF), then restore the sources ==="
git -C "$REPO_DIR" apply -R "$CHANGE_PATCH" || exit 1
SOURCES_ARE_BASELINE=1
build_extension "$RESULTS_DIR/build_baseline.log"
BUILD_RC=$?
restore_changed_sources
if (( BUILD_RC != 0 )) || (( SOURCES_ARE_BASELINE )); then
    log "ERROR: baseline build failed (exit $BUILD_RC) or the sources were not restored; see $RESULTS_DIR/build_baseline.log"
    exit 1
fi
tail -n 1 "$RESULTS_DIR/build_baseline.log"

log "=== 3. bench_put_cur_stream.py on the build without the change (GPU ${GPUS%%,*}, QAT+IAA compression, DSA copies) ==="
run_bench "$RESULTS_DIR/baseline_samples.json" "" || exit 1

log "=== 4. run_verify_l20.sh: build with the change, unit tests, E2E ==="
bash "$DEV_DIR/run_verify_l20.sh" || exit 1

log "=== 5. bench_put_cur_stream.py on the build with the change ==="
run_bench "$RESULTS_DIR/changed_samples.json" "--baseline-samples '$RESULTS_DIR/baseline_samples.json'"
exit $?
