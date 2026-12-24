#!/bin/bash
set -o pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
cd "$REPO_ROOT"

export MODEL=${MODEL:-/media/model-space/Qwen3-32B}
export TP_SIZE=${TP_SIZE:-8}
export DP_SIZE=${DP_SIZE:-1}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}

export PORT=${PORT:-8180}
export IAXL_API_CONTROLLER_PORT=${IAXL_API_CONTROLLER_PORT:-18750}
export IAXL_API_WORKER_BASE_PORT=${IAXL_API_WORKER_BASE_PORT:-18850}

export MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
export GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.9}
export IAXL_KV_COMPRESSION=0
export IAXL_QAT_ZIP_ENABLE=0
export IAXL_IAA_ZIP_ENABLE=0
export IAXL_CPU_ZIP_ENABLE=0
export IAXL_DSA_GD_ENABLE=1
export IAXL_KVSTORE_SKIP_COMPRESSION_LAYERS=0
export IAXL_DDR_POOL_TOTAL_SIZE_GB=${IAXL_DDR_POOL_TOTAL_SIZE_GB:-680}
export IAXL_SCRATCH_POOL_SIZE_GB=${IAXL_SCRATCH_POOL_SIZE_GB:-56}
export IAXL_IN_CONTAINER=1

CONFIGS=${CONFIGS:-"sync_unlimited dynamic_async_default sync_max_prefill_1 sync_max_prefill_4 sync_load_budget_64k"}
INPUT_LEN=${INPUT_LEN:-32000}
OUTPUT_LEN=${OUTPUT_LEN:-128}
CONCURRENCIES=${CONCURRENCIES:-"1 8 16 32 48"}
HIT_RATES=${HIT_RATES:-"80 95 100"}
NUM_PROMPTS_BY_CONCURRENCY=${NUM_PROMPTS_BY_CONCURRENCY:-"1:8 8:24 16:32 32:64 48:96"}
NUM_WARMUPS=${NUM_WARMUPS:-2}
BASE_SEED=${BASE_SEED:-40000}
SERVE_READY_TIMEOUT=900
SERVE_STOP_TIMEOUT=120
SERVE_STOP_SETTLE=10
RUN_CORRECTNESS_GATE=${RUN_CORRECTNESS_GATE:-1}

WORKER_STATUS_URL="http://127.0.0.1:${IAXL_API_WORKER_BASE_PORT}/v1/cache/simple_status"

apply_config_env() {
    local config=$1
    export KVSHRINK_VLLM_KV_ASYNC_LOAD_ENABLED=0
    export KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS=-1
    export KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC=0
    export KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC_MAP="0-3:0,4-6:8,7-:16"
    export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET=0
    export KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO=2.0
    export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET_PROMOTE_CAP=0
    export KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS=0
    export KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS=0
    export KVSHRINK_SCHED_MAX_PREFILL_REQS=0
    export KVSHRINK_SCHED_LOAD_TOKEN_BUDGET=0

    case "$config" in
        sync_unlimited)
            ;;
        dynamic_async_default)
            export KVSHRINK_VLLM_KV_ASYNC_LOAD_ENABLED=1
            export KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC=1
            export KVSHRINK_VLLM_KV_ASYNC_LOAD_LAYERS_DYNAMIC_MAP="0-3:0,4-6:8,7-:16"
            ;;
        sync_max_prefill_1)
            export KVSHRINK_SCHED_MAX_PREFILL_REQS=1
            ;;
        sync_max_prefill_4)
            export KVSHRINK_SCHED_MAX_PREFILL_REQS=4
            ;;
        sync_load_budget_64k)
            export KVSHRINK_SCHED_LOAD_TOKEN_BUDGET=65536
            ;;
        budget_64k_prefetch_2x)
            export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET=65536
            export KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO=2.0
            ;;
        budget_64k_prefetch_1x)
            export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET=65536
            export KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO=1.0
            ;;
        budget_64k_prefetch_0)
            export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET=65536
            export KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO=0.0
            ;;
        budget_64k_capped_prefetch_2x)
            export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET=65536
            export KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO=2.0
            export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET_PROMOTE_CAP=1
            ;;
        budget_64k_capped_prefetch_1x)
            export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET=65536
            export KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO=1.0
            export KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET_PROMOTE_CAP=1
            ;;
        req_cap_p0_2_p1_4)
            export KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS=2
            export KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS=4
            ;;
        req_cap_p0_2_p1_2)
            export KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS=2
            export KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS=2
            ;;
        req_cap_p0_2_p1_0)
            export KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS=2
            export KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS=0
            ;;
        req_cap_p0_1_p1_2)
            export KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS=1
            export KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS=2
            ;;
        *)
            echo "ERROR: unknown config '$config'" >&2
            return 1
            ;;
    esac
}

num_prompts_for() {
    local concurrency=$1 pair
    for pair in $NUM_PROMPTS_BY_CONCURRENCY; do
        if [ "${pair%%:*}" = "$concurrency" ]; then
            echo "${pair##*:}"
            return 0
        fi
    done
    echo "ERROR: concurrency $concurrency not in NUM_PROMPTS_BY_CONCURRENCY" >&2
    return 1
}

IFS=, read -r -a VISIBLE_GPUS <<< "$CUDA_VISIBLE_DEVICES"
if [ "${#VISIBLE_GPUS[@]}" -ne "$TP_SIZE" ]; then
    echo "ERROR: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES has ${#VISIBLE_GPUS[@]} GPUs, TP_SIZE=$TP_SIZE" >&2
    exit 1
fi
for config in $CONFIGS; do
    apply_config_env "$config" || exit 1
done
for concurrency in $CONCURRENCIES; do
    num_prompts_for "$concurrency" > /dev/null || exit 1
done

MODEL_TAG=$(basename "$MODEL")
RESULTS_DIR=${RESULTS_DIR:-tests/dynamic_async_dev/results/6000D_${MODEL_TAG}_tp${TP_SIZE}_nozip_$(date +'%Y%m%d_%H%M%S')}
mkdir -p "$RESULTS_DIR"
exec > >(tee -a "$RESULTS_DIR/run.log") 2>&1
SUMMARY_CSV="$RESULTS_DIR/summary.csv"

git rev-parse HEAD > "$RESULTS_DIR/git_commit_iaxl.txt"
git status --short > "$RESULTS_DIR/git_status_iaxl.txt"
git diff > "$RESULTS_DIR/git_diff_iaxl.patch"
md5sum "${BASH_SOURCE[0]}" "$SCRIPT_DIR/verify_hit_and_output.py" setvars.sh \
    kvshrink/*.py iaxl/kvstore/*.py iaxl/kvflow/*.py \
    /usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/scheduler.py \
    > "$RESULTS_DIR/code_md5.txt" 2>&1 || true

if [ ! -f "$SUMMARY_CSV" ]; then
    echo "config,async_enabled,max_prefill_reqs,load_token_budget,tp_size,input_len_tokens,output_len_tokens,max_concurrency,hit_rate_pct,num_prompts,seed,max_concurrency_reported,completed,duration_s,request_throughput_req_s,output_throughput_tok_s,total_token_throughput_tok_s,mean_ttft_ms,median_ttft_ms,p95_ttft_ms,mean_tpot_ms,median_tpot_ms,p95_tpot_ms,preemptions,external_prefix_cache_hit_tokens,kvshrink_requests_seen,kvshrink_hit_requests,kvshrink_mean_hit_tokens,ddr_used_gb_after,ddr_capacity_gb,compression_ratio,evict_count,evict_max_ms,dsa_batch_failed_count,scratch_wait_count,scratch_wait_max_ms,scratch_wait_total_ms" > "$SUMMARY_CSV"
fi

SERVE_PID=""

start_serve() {
    local serve_log=$1
    setsid bash -c '
        set -e
        source "'"$REPO_ROOT"'/setvars.sh"
        export LD_PRELOAD="$IAXL_LD_PRELOAD${LD_PRELOAD:+:$LD_PRELOAD}"
        exec vllm serve "$MODEL" \
            --kv-transfer-config "{\"kv_connector\":\"KVShrinkConnector\",\"kv_connector_module_path\":\"kvshrink.kvshrink_connector\",\"kv_role\":\"kv_both\"}" \
            -tp "$TP_SIZE" \
            --trust-remote-code \
            --max-model-len "$MAX_MODEL_LEN" \
            --port "$PORT" \
            --no-enable-prefix-caching \
            --gpu-memory-utilization "$GPU_MEM_UTIL"
    ' > "$serve_log" 2>&1 &
    SERVE_PID=$!
    echo "    serve pid=$SERVE_PID log=$serve_log"
}

serve_alive() {
    kill -0 "$SERVE_PID" 2> /dev/null
}

serve_healthy() {
    curl -sf -m 10 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1
}

wait_for_serve() {
    local waited=0
    while (( waited < SERVE_READY_TIMEOUT )); do
        if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then
            echo "    serve ready after ${waited}s"
            return 0
        fi
        if ! serve_alive; then
            echo "ERROR: serve exited before becoming ready" >&2
            return 1
        fi
        sleep 5
        waited=$((waited + 5))
    done
    echo "ERROR: serve not ready within ${SERVE_READY_TIMEOUT}s" >&2
    return 1
}

stop_serve() {
    if [ -z "$SERVE_PID" ]; then
        return 0
    fi
    kill -TERM -- "-$SERVE_PID" 2> /dev/null
    local waited=0
    while (( waited < SERVE_STOP_TIMEOUT )) && kill -0 -- "-$SERVE_PID" 2> /dev/null; do
        sleep 2
        waited=$((waited + 2))
    done
    kill -KILL -- "-$SERVE_PID" 2> /dev/null
    SERVE_PID=""
    sleep "$SERVE_STOP_SETTLE"
    echo "    serve stopped after ${waited}s + ${SERVE_STOP_SETTLE}s settle"
}
trap stop_serve EXIT INT TERM

serve_log_number() {
    local serve_log=$1 pattern=$2
    tr '\r' '\n' < "$serve_log" | grep -aoE "$pattern" | tail -1 | awk '{print $NF}'
}

vllm_counter() {
    local name=$1
    curl -sf --max-time 15 "http://127.0.0.1:$PORT/metrics" \
        | awk -v name="$name" 'index($1, name "{") == 1 || $1 == name {sum += $NF} END {printf "%.0f\n", sum}'
}

ddr_status() {
    local json
    if ! json=$(curl -sf --max-time 15 "$WORKER_STATUS_URL"); then
        echo "na na na na"
        return 0
    fi
    printf '%s' "$json" | python3 -c '
import json
import sys
status = json.load(sys.stdin)
print(status["current_bytes"], status["capacity_bytes"],
      status["total_unzip_bytes"], status["total_zip_bytes"])
'
}

bytes_to_gb() {
    if [ "$1" = "na" ]; then
        echo "na"
        return 0
    fi
    awk -v bytes="$1" 'BEGIN {printf "%.2f\n", bytes / 1024 / 1024 / 1024}'
}

serve_log_slice() {
    local serve_log=$1 start=$2 end=$3
    tail -c +$((start + 1)) "$serve_log" | head -c $((end - start)) | tr '\r' '\n'
}

kvshrink_hit_stats() {
    awk '
        /get_num_new_matched_tokens, req-/ {
            request = $0
            sub(/.*get_num_new_matched_tokens, req-/, "", request)
            sub(/,.*/, "", request)
            tokens = $0
            sub(/.*externally-cached tokens: /, "", tokens)
            last_tokens[request] = tokens + 0
        }
        END {
            seen = 0
            hits = 0
            hit_tokens = 0
            for (request in last_tokens) {
                seen++
                if (last_tokens[request] > 0) {
                    hits++
                    hit_tokens += last_tokens[request]
                }
            }
            if (hits > 0) {
                printf "%d %d %.0f\n", seen, hits, hit_tokens / hits
            } else {
                printf "%d 0 0\n", seen
            }
        }'
}

evict_stats() {
    awk '
        /\[evict\] triggered:/ {
            seconds = $0
            sub(/.* in /, "", seconds)
            ms = (seconds + 0) * 1000
            count++
            if (ms > max_ms) max_ms = ms
        }
        END {printf "%d %.0f\n", count + 0, max_ms + 0}'
}

dsa_fail_stats() {
    awk '/dsa batch failed/ {count++} END {printf "%d\n", count + 0}'
}

scratch_wait_stats() {
    awk '
        /ScratchPool exhausted: waited/ {
            ms = $0
            sub(/.*waited /, "", ms)
            ms = ms + 0
            count++
            total_ms += ms
            if (ms > max_ms) max_ms = ms
        }
        END {printf "%d %.1f %.1f\n", count + 0, max_ms + 0, total_ms + 0}'
}

bench_fields() {
    python3 - "$1" << 'PY'
import json
import sys

FIELDS = [
    "completed",
    "duration",
    "request_throughput",
    "output_throughput",
    "total_token_throughput",
    "mean_ttft_ms",
    "median_ttft_ms",
    "p95_ttft_ms",
    "mean_tpot_ms",
    "median_tpot_ms",
    "p95_tpot_ms",
]
try:
    with open(sys.argv[1]) as f:
        result = json.load(f)
except (OSError, ValueError):
    result = {}

values = []
for field in FIELDS:
    value = result.get(field, "FAIL")
    if isinstance(value, float):
        value = round(value, 3)
    values.append(str(value))
print(",".join(values))
PY
}

bench_serve() {
    local input_len=$1 hit_rate=$2 concurrency=$3 num_prompts=$4 num_warmups=$5 seed=$6
    shift 6
    local prefix_len=$((input_len * hit_rate / 100))
    local random_len=$((input_len - prefix_len))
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
        --seed "$seed" \
        --trust-remote-code \
        --request-rate inf \
        --num-warmups "$num_warmups" \
        --num-prompts "$num_prompts" \
        --max-concurrency "$concurrency" \
        "$@"
}

echo "==========================================================="
echo "6000D TP8 Qwen3-32B 32k Scheduler Sweep (nozip + DSA)"
echo "  MODEL=$MODEL TP_SIZE=$TP_SIZE CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "  GPU_MEM_UTIL=$GPU_MEM_UTIL MAX_MODEL_LEN=$MAX_MODEL_LEN PORT=$PORT"
echo "  CONFIGS=[$CONFIGS]"
echo "  INPUT_LEN=$INPUT_LEN OUTPUT_LEN=$OUTPUT_LEN CONCURRENCIES=[$CONCURRENCIES] HIT_RATES=[$HIT_RATES]"
echo "  NUM_PROMPTS_BY_CONCURRENCY=[$NUM_PROMPTS_BY_CONCURRENCY] NUM_WARMUPS=$NUM_WARMUPS"
echo "  IAXL_DDR_POOL_TOTAL_SIZE_GB=$IAXL_DDR_POOL_TOTAL_SIZE_GB IAXL_SCRATCH_POOL_SIZE_GB=$IAXL_SCRATCH_POOL_SIZE_GB"
echo "  RESULTS_DIR=$RESULTS_DIR"
echo "==========================================================="

if curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then
    echo "ERROR: port $PORT already in use" >&2
    exit 1
fi
source "$REPO_ROOT/setvars.sh" || exit 1
echo "Calibrated once: H2D=${IAXL_DSA_H2D_CROSSOVER_KB:-unset} D2H=${IAXL_DSA_D2H_CROSSOVER_KB:-unset}"

correctness_done=0
completed_runs=0
total_runs=$(( $(wc -w <<< "$CONFIGS") * $(wc -w <<< "$CONCURRENCIES") * $(wc -w <<< "$HIT_RATES") ))

for config in $CONFIGS; do
    apply_config_env "$config" || exit 1
    export IAXL_CACHE_DIR="/_data/dynamic_async_6000d_tp8_cache/$config"
    config_dir="$RESULTS_DIR/$config"
    serve_log="$config_dir/serve.log"
    mkdir -p "$config_dir"

    echo ""
    echo "### CONFIG=$config ASYNC=$KVSHRINK_VLLM_KV_ASYNC_LOAD_ENABLED MAX_PREFILL_REQS=$KVSHRINK_SCHED_MAX_PREFILL_REQS LOAD_TOKEN_BUDGET=$KVSHRINK_SCHED_LOAD_TOKEN_BUDGET CONNECTOR_LOAD_BUDGET=$KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET PREFETCH_RATIO=$KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO PROMOTE_CAP=$KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET_PROMOTE_CAP SYNC_MAX_REQS=$KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS ASYNC_MAX_REQS=$KVSHRINK_VLLM_KV_ASYNC_LOAD_MAX_REQS"

    rm -rf "$IAXL_CACHE_DIR"
    mkdir -p "$IAXL_CACHE_DIR"

    start_serve "$serve_log"
    if ! wait_for_serve; then
        echo "Last 40 lines of $serve_log:" >&2
        tail -n 40 "$serve_log" >&2
        exit 1
    fi

    kv_cache_tokens=$(serve_log_number "$serve_log" "GPU KV cache size: [0-9,]+" | tr -d ,)
    max_concurrency_reported=$(awk -v kv="$kv_cache_tokens" -v len=$((INPUT_LEN + OUTPUT_LEN)) \
        'BEGIN {if (kv > 0) printf "%.2f\n", kv / len; else print "na"}')
    echo "    kv_cache_tokens=$kv_cache_tokens max_concurrency_reported=$max_concurrency_reported"
    tr '\r' '\n' < "$serve_log" | grep -a "KVShrink scheduler limits" | head -n 3 || true

    if [ "$RUN_CORRECTNESS_GATE" = "1" ] && [ "$correctness_done" = "0" ]; then
        echo "    Running correctness & external KV hit gate..."
        python3 "$SCRIPT_DIR/verify_hit_and_output.py" \
            --port "$PORT" \
            --model "$MODEL" \
            --serve-log "$serve_log" \
            --output-json "$RESULTS_DIR/correctness_check.json" || exit 1
        correctness_done=1
    fi

    for concurrency in $CONCURRENCIES; do
        num_prompts=$(num_prompts_for "$concurrency")
        for hit_rate in $HIT_RATES; do
            seed=$((BASE_SEED + concurrency * 10 + hit_rate))
            tag="${config}_tp${TP_SIZE}_in${INPUT_LEN}_con${concurrency}_hit${hit_rate}"
            echo "--- [$((completed_runs + 1))/$total_runs] $tag prompts=$num_prompts warmups=$NUM_WARMUPS seed=$seed"

            preemptions_before=$(vllm_counter "vllm:num_preemptions_total")
            external_hits_before=$(vllm_counter "vllm:external_prefix_cache_hits_total")
            log_start=$(stat -c %s "$serve_log")

            bench_serve "$INPUT_LEN" "$hit_rate" "$concurrency" "$num_prompts" "$NUM_WARMUPS" "$seed" \
                --save-result --result-dir "$config_dir" --result-filename "$tag.json" \
                > "$config_dir/$tag.log" 2>&1

            if ! serve_healthy; then
                echo "ERROR: serve died during $tag" >&2
                tr '\r' '\n' < "$serve_log" | grep -aE "ERROR|CRITICAL|Traceback|check failed" | tail -n 20 >&2
                exit 1
            fi

            log_end=$(stat -c %s "$serve_log")
            preemptions=$(( $(vllm_counter "vllm:num_preemptions_total") - preemptions_before ))
            external_hits=$(( $(vllm_counter "vllm:external_prefix_cache_hits_total") - external_hits_before ))
            kvshrink_stats=$(serve_log_slice "$serve_log" "$log_start" "$log_end" | kvshrink_hit_stats)
            evict=$(serve_log_slice "$serve_log" "$log_start" "$log_end" | evict_stats)
            dsa_failed=$(serve_log_slice "$serve_log" "$log_start" "$log_end" | dsa_fail_stats)
            scratch_wait=$(serve_log_slice "$serve_log" "$log_start" "$log_end" | scratch_wait_stats)
            ddr_after=$(ddr_status)

            read -r requests_seen hit_requests mean_hit_tokens <<< "$kvshrink_stats"
            read -r evict_count evict_max_ms <<< "$evict"
            read -r scratch_wait_count scratch_wait_max_ms scratch_wait_total_ms <<< "$scratch_wait"
            read -r ddr_used_after ddr_capacity total_unzip total_zip <<< "$ddr_after"
            compression_ratio="na"
            if [ "$total_zip" != "na" ] && [ "$total_zip" != "0" ]; then
                compression_ratio=$(awk -v unzip="$total_unzip" -v zip="$total_zip" 'BEGIN {printf "%.3f\n", unzip / zip}')
            fi

            fields=$(bench_fields "$config_dir/$tag.json")
            effective_max_prefill_reqs=$KVSHRINK_SCHED_MAX_PREFILL_REQS
            if [ "$KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS" -gt 0 ]; then
                effective_max_prefill_reqs=$KVSHRINK_VLLM_KV_SYNC_LOAD_MAX_REQS
            fi
            effective_load_token_budget=$KVSHRINK_SCHED_LOAD_TOKEN_BUDGET
            if [ "$KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET" -gt 0 ]; then
                effective_load_token_budget=$KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET
            fi
            echo "$config,$KVSHRINK_VLLM_KV_ASYNC_LOAD_ENABLED,$effective_max_prefill_reqs,$effective_load_token_budget,$TP_SIZE,$INPUT_LEN,$OUTPUT_LEN,$concurrency,$hit_rate,$num_prompts,$seed,$max_concurrency_reported,$fields,$preemptions,$external_hits,$requests_seen,$hit_requests,$mean_hit_tokens,$(bytes_to_gb "$ddr_used_after"),$(bytes_to_gb "$ddr_capacity"),$compression_ratio,$evict_count,$evict_max_ms,$dsa_failed,$scratch_wait_count,$scratch_wait_max_ms,$scratch_wait_total_ms" >> "$SUMMARY_CSV"
            completed_runs=$((completed_runs + 1))
            echo "    [$completed_runs/$total_runs] $(tail -1 "$SUMMARY_CSV")"
        done
    done

    stop_serve
done

trap - EXIT INT TERM
echo ""
echo "==========================================================="
echo "ALL_DONE: $SUMMARY_CSV"
echo "==========================================================="
