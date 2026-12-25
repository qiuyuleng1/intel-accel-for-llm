#!/bin/bash
set -euo pipefail

WORK_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$WORK_DIR"

RUN_TS=${RUN_TS:-$(date +%Y%m%d_%H%M%S)}
RUN_NAME=${RUN_NAME:-"po128k_32b_bs16_qat_L16_${RUN_TS}"}
IAXL_REPO=${IAXL_REPO:-/home/lightning/qiuyu/iaxl-dynamic-async}

exec env \
    RUN_NAME="$RUN_NAME" \
    IAXL_REPO="$IAXL_REPO" \
    CONFIGS="kvshrink-dsa-qat-iaa" \
    SCHED_MODES="prefetch_only" \
    LOAD_TOKEN_BUDGET=131072 \
    EARLY_START_LAYERS=16 \
    BLOCK_SIZES="16" \
    LEN_CONCURRENCY="32000:64,80" \
    NUM_PROMPTS_BY_CONCURRENCY="64:192 80:240" \
    HIT_RATES="80 95" \
    IAXL_OMP_THREAD_NUM=16 \
    IAXL_STAGING_POOL_SIZE_GB=64 \
    SMOKE_CHECK_OUTPUT=1 \
    CONFIG_TIMEOUT_S=1800 \
    DRY_RUN="${DRY_RUN:-0}" \
    bash "$WORK_DIR/test-qwen3-32B.sh"
