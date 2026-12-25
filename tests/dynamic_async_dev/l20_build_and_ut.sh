#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../.."
source setvars.sh

LOG_DIR="$PWD/tests/dynamic_async_dev/l20_debug_logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/build_and_ut_$(date +%Y%m%d_%H%M%S).log"
ln -sfn "$LOG_FILE" "$LOG_DIR/latest_build_and_ut.log"

exec > >(tee -a "$LOG_FILE") 2>&1

echo "[$(date '+%F %T')] STEP 1: docker build $IAXL_DEV_DOCKER_IMAGE from $IAXL_BASE_DOCKER_IMAGE"
if ! docker image inspect "$IAXL_DEV_DOCKER_IMAGE" >/dev/null 2>&1; then
    docker build -f docker/Dockerfile.dev -t "$IAXL_DEV_DOCKER_IMAGE" . \
        --build-arg "BASE=$IAXL_BASE_DOCKER_IMAGE" \
        --build-arg "DEVICE=$DEVICE" \
        --build-arg IAXL_QATLIB_VERSION \
        --build-arg http_proxy --build-arg https_proxy --build-arg no_proxy
fi

echo "[$(date '+%F %T')] STEP 2: ensure container $CONTAINER_NAME is running"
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
if [[ -d /media/hf_models ]]; then
    RUN_ARGS+=("-v" "/media/hf_models:/media/hf_models:ro")
fi

docker run -d "${RUN_ARGS[@]}" "$IAXL_DEV_DOCKER_IMAGE" bash -c '
    for gid in $(id -G); do
        getent group "$gid" >/dev/null 2>&1 || groupadd -g "$gid" "hostgrp$gid" 2>/dev/null || true
    done
    git config --global --add safe.directory "$PWD"
    exec sleep infinity
'

echo "[$(date '+%F %T')] STEP 3: pip install -e . --verbose --no-build-isolation"
docker exec -w "$PWD" "$CONTAINER_NAME" bash -c '
    set -euo pipefail
    pip install -e . --verbose --no-build-isolation
'

echo "[$(date '+%F %T')] STEP 4: C++ TaskQueue 2:1 drain unit test"
docker exec -w "$PWD" "$CONTAINER_NAME" bash -c '
    set -euo pipefail
    g++ -std=c++17 -O2 -pthread -Iiaxl/csrc/include \
        tests/dynamic_async_dev/test_task_queue_hysteresis.cpp \
        -o tests/dynamic_async_dev/test_task_queue_hysteresis
    ./tests/dynamic_async_dev/test_task_queue_hysteresis
    rm -f tests/dynamic_async_dev/test_task_queue_hysteresis
'

echo "[$(date '+%F %T')] STEP 5: Python pybind11 + connector unit tests"
docker exec -w "$PWD" "$CONTAINER_NAME" bash -c '
    set -euo pipefail
    python3 -c "
import iaxl.torch_ext as ext
ext.task_queue_set_low_priority_drain(True)
ext.task_queue_set_low_priority_drain(False)
print(\"PYBIND_DRAIN_OK\")
"
    python3 tests/dynamic_async_dev/test_phase2_load_budget.py -v
'

echo "[$(date '+%F %T')] L20_BUILD_AND_UT_DONE rc=0"
