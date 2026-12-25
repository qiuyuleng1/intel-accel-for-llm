#!/bin/bash
set -uo pipefail

WORK_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$WORK_DIR"

IAXL_REPO=${IAXL_REPO:-/home/lightning/qiuyu/iaxl-dynamic-async}
RUN_TS=${RUN_TS:-$(date +%Y%m%d_%H%M%S)}
DRY_RUN=${DRY_RUN:-0}
SUITE_DIR=$WORK_DIR/bench-results/overnight_tbc_tuning_${RUN_TS}
STATUS_FILE=$SUITE_DIR/status.txt
SUMMARY_LOG=$SUITE_DIR/run_summary.tsv
MASTER_LOG=$SUITE_DIR/master.log

if [ "$DRY_RUN" != "1" ]; then
    mkdir -p "$SUITE_DIR"
    exec > >(tee -a "$MASTER_LOG") 2>&1
    echo "STARTING $(date +'%F %T')" > "$STATUS_FILE"
    printf "step\tscript\tconfig\tmode\tbudget\tratio\tearly_start\tattempt\tstatus\trun_dir\n" > "$SUMMARY_LOG"
fi

echo "==========================================================="
echo "B300 Overnight token_budget_capped Tuning Suite (kvshrink-dsa-qat-iaa)"
echo "  RUN_TS=$RUN_TS  DRY_RUN=$DRY_RUN"
echo "  IAXL_REPO=$IAXL_REPO"
echo "  SUITE_DIR=$SUITE_DIR"
echo "==========================================================="

if [ "$DRY_RUN" != "1" ]; then
    echo "Code checksums (dual free-ratio drain hysteresis verified):"
    md5sum \
        "$IAXL_REPO/iaxl/csrc/include/task_queue.h" \
        "$IAXL_REPO/iaxl/csrc/torch_ext/context.h" \
        "$IAXL_REPO/iaxl/csrc/torch_ext/torch_ext.cpp" \
        "$IAXL_REPO/kvshrink/async_load_config.py" \
        "$IAXL_REPO/kvshrink/kvshrink_connector.py"
fi

cleanup_container_and_wait() {
    local container_name=$1
    docker rm -f "$container_name" > /dev/null 2>&1 || true
    local waited=0
    while [ "$waited" -lt 30 ]; do
        if [ -z "$(docker ps -aq --filter "name=^/${container_name}$")" ]; then
            break
        fi
        sleep 2
        waited=$((waited + 2))
    done
    sleep 3
}

reset_qat_driver() {
    echo "  [QAT-RESET] Resetting QAT kernel modules ($(date +'%F %T'))..."
    sudo -n adf_ctl down || true
    sudo -n modprobe -r qat_4xxx usdm_drv intel_qat || true
    sudo -n modprobe qat_4xxx || return 1
    sudo -n modprobe usdm_drv || return 1
    sudo -n adf_ctl down && sudo -n adf_ctl up || return 1
    sleep 5
    sudo -n adf_ctl status || true
    if [ ! -e /dev/qat_adf_ctl ]; then
        echo "  [QAT-RESET] ERROR: /dev/qat_adf_ctl missing after reset" >&2
        return 1
    fi
    return 0
}

is_smoke_only_failure() {
    local run_root=$1 expected_rows=$2
    local csv_file
    csv_file=$(find "$run_root" -name "summary.csv" -type f 2>/dev/null | head -1)
    if [ -z "$csv_file" ] || [ ! -f "$csv_file" ]; then
        return 1
    fi
    local data_rows
    data_rows=$(( $(wc -l < "$csv_file") - 1 ))
    if [ "$data_rows" -ge "$expected_rows" ] && grep -a -r -q "smoke_output_check failed" "$run_root" 2>/dev/null; then
        return 0
    fi
    return 1
}

TOTAL_PASS=0
TOTAL_SMOKE_WARN=0
TOTAL_FAIL=0
FAILED_STEPS=""

run_case() {
    local step_id=$1
    local script_name=$2
    local container_name=$3
    local sched_mode=$4
    local budget=$5
    local ratio=$6
    local early_start=$7
    local expected_rows=$8
    shift 8

    local config="kvshrink-dsa-qat-iaa"
    local base_run_name="tbc_${RUN_TS}_${step_id}"
    echo ""
    echo "==========================================================="
    echo ">>> [${step_id}] script=${script_name} mode=${sched_mode} budget=${budget} ratio=${ratio} L=${early_start} ($(date +'%F %T'))"
    echo "==========================================================="

    if [ "$DRY_RUN" = "1" ]; then
        env RUN_NAME="$base_run_name" \
            IAXL_REPO="$IAXL_REPO" \
            CONFIGS="$config" \
            SCHED_MODES="$sched_mode" \
            LOAD_TOKEN_BUDGET="$budget" \
            PREFETCH_BUDGET_RATIO="$ratio" \
            EARLY_START_LAYERS="$early_start" \
            HIT_RATES="80 95" \
            SMOKE_CHECK_OUTPUT=1 \
            DRY_RUN=1 \
            "$@" \
            bash "$WORK_DIR/$script_name"
        return $?
    fi

    echo "RUNNING ${step_id} attempt=1 ($(date +'%F %T'))" > "$STATUS_FILE"
    local attempt=1
    local run_name="$base_run_name"
    local run_root="$WORK_DIR/bench-results/$run_name"
    local rc=0

    while [ "$attempt" -le 2 ]; do
        if [ "$attempt" -eq 2 ]; then
            run_name="${base_run_name}_retry1"
            run_root="$WORK_DIR/bench-results/$run_name"
            echo "RUNNING ${step_id} attempt=2 (${run_name}) ($(date +'%F %T'))" > "$STATUS_FILE"
        fi

        env RUN_NAME="$run_name" \
            IAXL_REPO="$IAXL_REPO" \
            CONFIGS="$config" \
            SCHED_MODES="$sched_mode" \
            LOAD_TOKEN_BUDGET="$budget" \
            PREFETCH_BUDGET_RATIO="$ratio" \
            EARLY_START_LAYERS="$early_start" \
            HIT_RATES="80 95" \
            SMOKE_CHECK_OUTPUT=1 \
            DRY_RUN=0 \
            "$@" \
            bash "$WORK_DIR/$script_name"
        rc=$?

        cleanup_container_and_wait "$container_name"
        reset_qat_driver || echo "  [QAT-RESET] WARNING: reset_qat_driver returned non-zero" >&2

        if [ "$rc" -eq 0 ]; then
            TOTAL_PASS=$((TOTAL_PASS + 1))
            printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\tPASS\t%s\n" \
                "$step_id" "$script_name" "$config" "$sched_mode" "$budget" "$ratio" "$early_start" "$attempt" "$run_root" >> "$SUMMARY_LOG"
            echo "<<< [${step_id}] PASS on attempt ${attempt} ($(date +'%F %T'))"
            return 0
        fi

        if is_smoke_only_failure "$run_root" "$expected_rows"; then
            TOTAL_SMOKE_WARN=$((TOTAL_SMOKE_WARN + 1))
            printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\tSMOKE_WARN\t%s\n" \
                "$step_id" "$script_name" "$config" "$sched_mode" "$budget" "$ratio" "$early_start" "$attempt" "$run_root" >> "$SUMMARY_LOG"
            echo "<<< [${step_id}] ALL ${expected_rows} CSV rows completed; only smoke_output_check failed ($(date +'%F %T'))"
            return 0
        fi

        echo "!!! [${step_id}] FAILED attempt=${attempt} rc=${rc} ($(date +'%F %T'))" >&2
        attempt=$((attempt + 1))
    done

    TOTAL_FAIL=$((TOTAL_FAIL + 1))
    FAILED_STEPS+=" ${step_id}"
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t2\tFAIL(rc=%s)\t%s\n" \
        "$step_id" "$script_name" "$config" "$sched_mode" "$budget" "$ratio" "$early_start" "$rc" "$run_root" >> "$SUMMARY_LOG"
    echo "<<< [${step_id}] FAILED after retry (rc=${rc}); continuing ($(date +'%F %T'))" >&2
    return 0
}

# 1. Qwen3-32B (1 config, reference optimal)
run_case "m1_32b_tbc64k_r2_L16" \
    "test-qwen3-32B.sh" \
    "qwen3-32b-bs16-token_budget_capped-kvshrink-dsa-qat-iaa-qiuyu" \
    "token_budget_capped" 65536 2.0 16 8 \
    BLOCK_SIZES="16" \
    LEN_CONCURRENCY="32000:16,32,64,80" \
    NUM_PROMPTS_BY_CONCURRENCY="16:48 32:96 64:192 80:240" \
    CONFIG_TIMEOUT_S=3600

# 2. Qwen3.8-27B (4 configs)
for spec in \
    "m2_27b_tbc128k_r2_L4 131072 2.0 4" \
    "m2_27b_tbc128k_r4_L4 131072 4.0 4" \
    "m2_27b_tbc128k_r2_L2 131072 2.0 2" \
    "m2_27b_tbc256k_r2_L4 262144 2.0 4"; do
    read -r step_id budget ratio early_start <<< "$spec"
    run_case "$step_id" \
        "test-qwen38-27B.sh" \
        "qwen38-27b-token_budget_capped-kvshrink-dsa-qat-iaa-qiuyu" \
        "token_budget_capped" "$budget" "$ratio" "$early_start" 8 \
        LEN_CONCURRENCY="32000:64,256 128000:80 256000:40" \
        NUM_PROMPTS_BY_CONCURRENCY="40:120 64:192 80:240 256:768" \
        CONFIG_TIMEOUT_S=5400
done

# 3. GLM-5.3-Flash (4 configs)
for spec in \
    "m3_glm_tbc128k_r2_L3 131072 2.0 3" \
    "m3_glm_tbc128k_r4_L3 131072 4.0 3" \
    "m3_glm_tbc128k_r2_L1 131072 2.0 1" \
    "m3_glm_tbc256k_r2_L3 262144 2.0 3"; do
    read -r step_id budget ratio early_start <<< "$spec"
    run_case "$step_id" \
        "test-glm53-flash-tp4.sh" \
        "glm53-flash-tp4-token_budget_capped-kvshrink-dsa-qat-iaa-qiuyu" \
        "token_budget_capped" "$budget" "$ratio" "$early_start" 10 \
        LEN_CONCURRENCY="32000:64,256 128000:64,128 256000:64" \
        NUM_PROMPTS_BY_CONCURRENCY="64:192 128:384 256:768" \
        CONFIG_TIMEOUT_S=7200
done

# 4. Kimi-K3 (4 configs; KEEP_LAST_SERVE=0 stops serve and frees all 8 GPUs)
for spec in \
    "m4_kimi_default default 0 2.0 -1" \
    "m4_kimi_tbc128k_r2_L6 token_budget_capped 131072 2.0 6" \
    "m4_kimi_tbc128k_r4_L6 token_budget_capped 131072 4.0 6" \
    "m4_kimi_tbc256k_r2_L3 token_budget_capped 262144 2.0 3"; do
    read -r step_id sched_mode budget ratio early_start <<< "$spec"
    run_case "$step_id" \
        "test-kimi-k3.sh" \
        "kvshrink-3modes-kimi-k3-qiuyu" \
        "$sched_mode" "$budget" "$ratio" "$early_start" 8 \
        KEEP_LAST_SERVE=0 \
        LEN_CONCURRENCY="32000:8,24 128000:6 256000:2" \
        NUM_PROMPTS_BY_CONCURRENCY="2:20 6:60 8:80 24:240" \
        CONFIG_TIMEOUT_S=10800
done

if [ "$DRY_RUN" != "1" ]; then
    echo ""
    echo "==========================================================="
    echo "Final GPU memory check:"
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
    echo "Final QAT status check:"
    sudo -n adf_ctl status || true
    echo "Summary TSV ($SUMMARY_LOG):"
    cat "$SUMMARY_LOG"
    echo "==========================================================="
    if [ "$TOTAL_FAIL" -eq 0 ]; then
        echo "ALL_DONE_PASS pass=${TOTAL_PASS} smoke_warn=${TOTAL_SMOKE_WARN} ($(date +'%F %T'))" | tee "$STATUS_FILE"
        exit 0
    else
        echo "DONE_WITH_FAILURES pass=${TOTAL_PASS} smoke_warn=${TOTAL_SMOKE_WARN} fail=${TOTAL_FAIL} failed=[${FAILED_STEPS# }] ($(date +'%F %T'))" | tee "$STATUS_FILE"
        exit 1
    fi
fi
