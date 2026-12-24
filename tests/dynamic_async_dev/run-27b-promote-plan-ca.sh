#!/bin/bash
set -uo pipefail

WORK_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$WORK_DIR"

IAXL_REPO=${IAXL_REPO:-/home/lightning/qiuyu/iaxl-dynamic-async}
RUN_TS=${RUN_TS:-$(date +%Y%m%d_%H%M%S)}
DRY_RUN=${DRY_RUN:-0}
SUITE_DIR=$WORK_DIR/bench-results/qwen38_promote_plan_ca_${RUN_TS}
STATUS_FILE=$SUITE_DIR/status.txt
SUMMARY_LOG=$SUITE_DIR/run_summary.tsv
MASTER_LOG=$SUITE_DIR/master.log
CONNECTOR_FILE=$IAXL_REPO/kvshrink/kvshrink_connector.py
PLAN_C_BACKUP=$SUITE_DIR/kvshrink_connector_plan_c.py
PLAN_A_COPY=$SUITE_DIR/kvshrink_connector_plan_a.py

restore_plan_c() {
    if [ "$DRY_RUN" != "1" ] && [ -f "$PLAN_C_BACKUP" ]; then
        cp "$PLAN_C_BACKUP" "$CONNECTOR_FILE"
        echo "  [RESTORE] Restored Plan C kvshrink_connector.py ($(md5sum "$CONNECTOR_FILE" | awk '{print $1}'))"
    fi
}

trap restore_plan_c EXIT

if [ "$DRY_RUN" != "1" ]; then
    mkdir -p "$SUITE_DIR"
    exec > >(tee -a "$MASTER_LOG") 2>&1
    echo "STARTING $(date +'%F %T')" > "$STATUS_FILE"
    printf "step\tplan\tconfig\tmode\tearly_start\tattempt\tstatus\tconnector_md5\trun_dir\n" > "$SUMMARY_LOG"
    cp "$CONNECTOR_FILE" "$PLAN_C_BACKUP"
fi

echo "==========================================================="
echo "B300 Qwen3.8-27B Promote Plan C vs Plan A (~1h)"
echo "  RUN_TS=$RUN_TS  DRY_RUN=$DRY_RUN"
echo "  IAXL_REPO=$IAXL_REPO"
echo "  SUITE_DIR=$SUITE_DIR"
echo "==========================================================="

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
    sleep 5
}

reset_qat_driver() {
    echo "  [QAT-RECOVERY] Resetting QAT kernel modules ($(date +'%F %T'))..."
    sudo -n adf_ctl down || true
    sudo -n modprobe -r qat_4xxx usdm_drv intel_qat || true
    sudo -n modprobe qat_4xxx || return 1
    sudo -n modprobe usdm_drv || return 1
    sudo -n adf_ctl down && sudo -n adf_ctl up || return 1
    sleep 5
    sudo -n adf_ctl status || true
    if [ ! -e /dev/qat_adf_ctl ]; then
        echo "  [QAT-RECOVERY] ERROR: /dev/qat_adf_ctl still missing after reset" >&2
        return 1
    fi
    return 0
}

has_qat_error_in_dir() {
    local run_root=$1
    if [ ! -d "$run_root" ]; then
        return 1
    fi
    if grep -a -r -q -E "ADF_UIO_PROXY err|Error reading /dev/qat_dev_processes|failed to start QAT user space" "$run_root" 2>/dev/null; then
        return 0
    fi
    return 1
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

apply_plan_a() {
    python3 - "$PLAN_C_BACKUP" "$CONNECTOR_FILE" <<'PYEOF'
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()
target = (
    "        if (\n"
    "            promote_compute_tokens + p1_state.uncached_tokens\n"
    "            > self.compute_token_budget\n"
    "        ):\n"
    "            return False\n"
)
count = src.count(target)
if count != 1:
    raise RuntimeError(f"Expected 1 occurrence of compute_token_budget check in _can_promote_p1, found {count}")
Path(sys.argv[2]).write_text(src.replace(target, "", 1))
PYEOF
    cp "$CONNECTOR_FILE" "$PLAN_A_COPY"
    echo "=== Plan C -> Plan A diff ==="
    diff -u "$PLAN_C_BACKUP" "$CONNECTOR_FILE" || true
}

TOTAL_PASS=0
TOTAL_SMOKE_WARN=0
TOTAL_FAIL=0
FAILED_STEPS=""

LEN_SPEC="8000:256 32000:256 128000:80"
PROMPT_SPEC="80:240 256:768"
HIT_SPEC="80 95"
EXPECTED_ROWS=6

run_plan() {
    local plan_tag=$1
    local step_id="27b_qat_tbc128k_L4_${plan_tag}"
    local base_run_name="ca_${RUN_TS}_${step_id}"
    local container_name="qwen38-27b-token_budget_capped-kvshrink-dsa-qat-iaa-qiuyu"
    local conn_md5
    conn_md5=$(md5sum "$CONNECTOR_FILE" | awk '{print $1}')

    echo ""
    echo "==========================================================="
    echo ">>> [${step_id}] plan=${plan_tag} connector_md5=${conn_md5} ($(date +'%F %T'))"
    echo "==========================================================="

    if [ "$DRY_RUN" = "1" ]; then
        env RUN_NAME="$base_run_name" \
            IAXL_REPO="$IAXL_REPO" \
            CONFIGS="kvshrink-dsa-qat-iaa" \
            SCHED_MODES="token_budget_capped" \
            EARLY_START_LAYERS=4 \
            LOAD_TOKEN_BUDGET=131072 \
            PREFETCH_BUDGET_RATIO=2.0 \
            SYNC_LOAD_MAX_REQS=4 \
            ASYNC_LOAD_MAX_REQS=8 \
            LEN_CONCURRENCY="$LEN_SPEC" \
            NUM_PROMPTS_BY_CONCURRENCY="$PROMPT_SPEC" \
            HIT_RATES="$HIT_SPEC" \
            IAXL_OMP_THREAD_NUM=16 \
            IAXL_STAGING_POOL_SIZE_GB=64 \
            CONFIG_TIMEOUT_S=5400 \
            SMOKE_CHECK_OUTPUT=1 \
            DRY_RUN=1 \
            bash "$WORK_DIR/test-qwen38-27B.sh"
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
            CONFIGS="kvshrink-dsa-qat-iaa" \
            SCHED_MODES="token_budget_capped" \
            EARLY_START_LAYERS=4 \
            LOAD_TOKEN_BUDGET=131072 \
            PREFETCH_BUDGET_RATIO=2.0 \
            SYNC_LOAD_MAX_REQS=4 \
            ASYNC_LOAD_MAX_REQS=8 \
            LEN_CONCURRENCY="$LEN_SPEC" \
            NUM_PROMPTS_BY_CONCURRENCY="$PROMPT_SPEC" \
            HIT_RATES="$HIT_SPEC" \
            IAXL_OMP_THREAD_NUM=16 \
            IAXL_STAGING_POOL_SIZE_GB=64 \
            CONFIG_TIMEOUT_S=5400 \
            SMOKE_CHECK_OUTPUT=1 \
            DRY_RUN=0 \
            bash "$WORK_DIR/test-qwen38-27B.sh"
        rc=$?

        if [ "$rc" -eq 0 ]; then
            TOTAL_PASS=$((TOTAL_PASS + 1))
            printf "%s\t%s\tkvshrink-dsa-qat-iaa\ttoken_budget_capped\t4\t%s\tPASS\t%s\t%s\n" \
                "$step_id" "$plan_tag" "$attempt" "$conn_md5" "$run_root" >> "$SUMMARY_LOG"
            echo "<<< [${step_id}] PASS on attempt ${attempt} ($(date +'%F %T'))"
            return 0
        fi

        if is_smoke_only_failure "$run_root" "$EXPECTED_ROWS"; then
            TOTAL_SMOKE_WARN=$((TOTAL_SMOKE_WARN + 1))
            printf "%s\t%s\tkvshrink-dsa-qat-iaa\ttoken_budget_capped\t4\t%s\tSMOKE_WARN\t%s\t%s\n" \
                "$step_id" "$plan_tag" "$attempt" "$conn_md5" "$run_root" >> "$SUMMARY_LOG"
            echo "<<< [${step_id}] ALL ${EXPECTED_ROWS} CSV rows completed; only smoke_output_check failed ($(date +'%F %T'))"
            return 0
        fi

        echo "!!! [${step_id}] FAILED attempt=${attempt} rc=${rc} ($(date +'%F %T'))" >&2
        cleanup_container_and_wait "$container_name"

        if has_qat_error_in_dir "$run_root" || [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
            reset_qat_driver || echo "  [QAT-RECOVERY] WARNING: reset_qat_driver returned non-zero" >&2
        else
            sleep 15
        fi

        attempt=$((attempt + 1))
    done

    TOTAL_FAIL=$((TOTAL_FAIL + 1))
    FAILED_STEPS+=" ${step_id}"
    printf "%s\t%s\tkvshrink-dsa-qat-iaa\ttoken_budget_capped\t4\t2\tFAIL(rc=%s)\t%s\t%s\n" \
        "$step_id" "$plan_tag" "$rc" "$conn_md5" "$run_root" >> "$SUMMARY_LOG"
    echo "<<< [${step_id}] FAILED after retry (rc=${rc}) ($(date +'%F %T'))" >&2
    return 0
}

run_plan "plan_c"

if [ "$DRY_RUN" != "1" ]; then
    apply_plan_a || {
        echo "ERROR: failed to apply Plan A patch" >&2
        echo "FAIL_PATCH ($(date +'%F %T'))" > "$STATUS_FILE"
        exit 1
    }
fi

run_plan "plan_a"

if [ "$DRY_RUN" = "1" ]; then
    echo "=== PLAN_CA_DRY_RUN_OK ==="
    exit 0
fi

if [ "$TOTAL_FAIL" -eq 0 ]; then
    echo "ALL_PASS pass=${TOTAL_PASS} smoke_warn=${TOTAL_SMOKE_WARN} fail=0 ($(date +'%F %T'))" > "$STATUS_FILE"
    echo "=== PLAN_CA_ALL_PASS pass=${TOTAL_PASS} smoke_warn=${TOTAL_SMOKE_WARN} ($(date +'%F %T')) ==="
    exit 0
else
    echo "PARTIAL_FAIL pass=${TOTAL_PASS} smoke_warn=${TOTAL_SMOKE_WARN} fail=${TOTAL_FAIL} failed=[${FAILED_STEPS# }] ($(date +'%F %T'))" > "$STATUS_FILE"
    echo "=== PLAN_CA_PARTIAL_FAIL failed=[${FAILED_STEPS# }] ($(date +'%F %T')) ===" >&2
    exit 1
fi
