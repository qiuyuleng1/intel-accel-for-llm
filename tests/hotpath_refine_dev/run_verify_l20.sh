#!/usr/bin/env bash
# Build this checkout and verify it on the L20 host with two GPUs. Run it on that host:
#   bash tests/hotpath_refine_dev/run_verify_l20.sh
set -uo pipefail
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1

REPO_DIR="${REPO_DIR:-/home/qiuyu/iaxl_kvstore_hotpot_refine}"
DEV_DIR="$REPO_DIR/tests/hotpath_refine_dev"
# _build and _lib (prebuilt QAT / QPL user-space libraries) are linked from this checkout.
DEPS_REPO_DIR="${DEPS_REPO_DIR:-/home/qiuyu/iaxl_kvstore_hotpot}"
CONTAINER_NAME="${CONTAINER_NAME:-iaxl-refine-qiuyu}"
IMAGE_NAME="${IMAGE_NAME:-vllm-iaxl-dev:1.6.0}"
MODEL_ROOT="${MODEL_ROOT:-/media/hf_models}"
MODEL_PATH="${MODEL_PATH:-$MODEL_ROOT/Qwen/Qwen3-32B}"
GPUS="${GPUS:-0,1}"
TP_SIZE="${TP_SIZE:-2}"
# setvars.sh would split all 8 QAT devices over the 2 ranks; runs on GPUs 4-7 use QAT devices 4-7.
QAT_DEVICES="${QAT_DEVICES:-0|1}"
# Preset: setvars.sh's DSA calibration fails on origin/main (tensor_ops.py vs register_kv_pool_gpu); 0 = always DSA.
DSA_CROSSOVER_KB="${DSA_CROSSOVER_KB:-0}"
PORT="${PORT:-8350}"
CONTROLLER_PORT="${CONTROLLER_PORT:-19750}"
WORKER_BASE_PORT="${WORKER_BASE_PORT:-19850}"
HOST_UID=$(id -u)
HOST_GID=$(id -g)

TS=$(date +%Y%m%d_%H%M%S)
RESULTS_DIR="$DEV_DIR/results/verify_l20_${TS}"
mkdir -p "$RESULTS_DIR"
ln -sfn "$RESULTS_DIR" "$DEV_DIR/results/latest_verify"
exec > >(tee -a "$RESULTS_DIR/verify.log") 2>&1

log() {
    echo "[$(date +'%F %T')] $*"
}

container_is_running() {
    docker ps --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"
}

gpu_max_mem_mib() {
    nvidia-smi -i "$GPUS" --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1
}

check_gpus_free() {
    nvidia-smi -i "$GPUS" --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
    if (( $(gpu_max_mem_mib) >= 1000 )); then
        log "ERROR: GPUs $GPUS are occupied ($(gpu_max_mem_mib) MiB); aborting"
        exit 1
    fi
}

find_our_serve_pid() {
    ps -eo pid,args | awk -v port="--port $PORT" \
        '$2 ~ /python/ && $3 ~ /\/vllm$/ && $4 == "serve" && index($0, port) {print $1}'
}

stop_serve() {
    local serve_pid container_id
    container_is_running || return 0
    serve_pid=$(find_our_serve_pid)
    if [[ -n "$serve_pid" ]]; then
        log "Stopping vLLM on port $PORT (host pid $serve_pid)"
        docker exec "$CONTAINER_NAME" bash -lc "pkill -TERM -f 'vllm serve .*--port $PORT' || true"
        for _ in $(seq 1 60); do
            [[ -z "$(find_our_serve_pid)" ]] && break
            sleep 2
        done
        if [[ -n "$(find_our_serve_pid)" ]]; then
            docker exec "$CONTAINER_NAME" bash -lc "pkill -KILL -f 'vllm serve .*--port $PORT' || true"
        fi
        for _ in $(seq 1 30); do
            (( $(gpu_max_mem_mib) < 1000 )) && break
            sleep 2
        done
    fi
    container_id=$(docker inspect --format '{{.Id}}' "$CONTAINER_NAME")
    if (( $(gpu_max_mem_mib) >= 1000 )); then
        for pid in $(nvidia-smi -i "$GPUS" --query-compute-apps=pid --format=csv,noheader); do
            if grep -q "$container_id" "/proc/$pid/cgroup" 2>/dev/null; then
                log "Killing leftover GPU process $pid inside $CONTAINER_NAME"
                docker exec "$CONTAINER_NAME" kill -9 "$pid" 2>/dev/null || true
            fi
        done
        sleep 3
    fi
    docker exec "$CONTAINER_NAME" bash -lc "chown -R ${HOST_UID}:${HOST_GID} '$RESULTS_DIR'" 2>/dev/null || true
    log "GPU $GPUS max memory used: $(gpu_max_mem_mib) MiB"
}

on_exit() {
    local exit_code=$?
    stop_serve
    log "=== VERIFY_L20_DONE exit=$exit_code results_dir=$RESULTS_DIR ==="
}
trap on_exit EXIT
trap 'exit 130' INT TERM

ZIP_DSA_EXPORTS="export IAXL_KV_COMPRESSION=1 IAXL_QAT_ZIP_ENABLE=1 IAXL_IAA_ZIP_ENABLE=1 IAXL_CPU_ZIP_ENABLE=0 IAXL_DSA_GD_ENABLE=1 IAXL_DSA_H2D_CROSSOVER_KB=$DSA_CROSSOVER_KB IAXL_DSA_D2H_CROSSOVER_KB=$DSA_CROSSOVER_KB"
RAW_CUDA_EXPORTS="export IAXL_KV_COMPRESSION=0 IAXL_QAT_ZIP_ENABLE=0 IAXL_IAA_ZIP_ENABLE=0 IAXL_CPU_ZIP_ENABLE=0 IAXL_DSA_GD_ENABLE=0"

run_kvstore_unit_test() {
    local test_name=$1
    local mode_name=$2
    local mode_exports=$3
    docker exec -w "$REPO_DIR" "$CONTAINER_NAME" bash -lc "
set -eo pipefail
export CUDA_VISIBLE_DEVICES='$GPUS'
export TP_SIZE='$TP_SIZE'
export KVSHRINK_QAT_DEVICES='$QAT_DEVICES'
$mode_exports
export IAXL_DDR_POOL_SIZE_GB=4
export IAXL_STAGING_POOL_SIZE_GB=1
export IAXL_API_CONTROLLER_PORT='$CONTROLLER_PORT'
export IAXL_API_WORKER_BASE_PORT='$WORKER_BASE_PORT'
export IAXL_CACHE_DIR='$RESULTS_DIR/kvcache_unit_${test_name}_$mode_name'
source setvars.sh
export LD_PRELOAD=\"\$IAXL_LD_PRELOAD\${LD_PRELOAD:+:\$LD_PRELOAD}\"
python3 tests/hotpath_refine_dev/$test_name.py -v
"
}

log "=== 0. Pre-flight: GPUs $GPUS must be free ==="
check_gpus_free

log "=== 1. Container $CONTAINER_NAME ($IMAGE_NAME) ==="
mkdir -p "$REPO_DIR/_data"
for deps_dir in _build _lib; do
    if [[ ! -e "$REPO_DIR/$deps_dir" ]]; then
        ln -s "$DEPS_REPO_DIR/$deps_dir" "$REPO_DIR/$deps_dir"
    fi
done
if container_is_running; then
    log "Reusing running container $CONTAINER_NAME"
else
    (
        set +u
        cd "$REPO_DIR" || exit 1
        export CONTAINER_NAME
        export IAXL_DEV_DOCKER_IMAGE="$IMAGE_NAME"
        export MODEL="$MODEL_ROOT"
        export TP_SIZE
        export CUDA_VISIBLE_DEVICES="$GPUS"
        export KVSHRINK_QAT_DEVICES="$QAT_DEVICES"
        source "$REPO_DIR/setvars.sh" || exit 1
        detached_args=()
        for arg in "${DOCKER_RUN_ARGS[@]}"; do
            if [[ "$arg" == "--rm" || "$arg" == "-it" ]]; then
                continue
            fi
            detached_args+=("$arg")
        done
        docker run -d "${detached_args[@]}" -v "$DEPS_REPO_DIR:$DEPS_REPO_DIR:ro" "$IMAGE_NAME" sleep infinity
    ) || exit 1
fi

log "=== 2. Build (README): pip install -e . --verbose --no-build-isolation ==="
docker exec -w "$REPO_DIR" "$CONTAINER_NAME" bash -lc '
set -eo pipefail
git config --global --add safe.directory "$PWD"
pip install -e . --verbose --no-build-isolation
python3 -c "import iaxl, kvshrink, vllm; print(\"IMPORTED:\", iaxl.__file__, kvshrink.__file__, \"vllm\", vllm.__version__)"
' > "$RESULTS_DIR/build.log" 2>&1
BUILD_RC=$?
tail -n 3 "$RESULTS_DIR/build.log"
if (( BUILD_RC != 0 )); then
    log "ERROR: build failed (exit $BUILD_RC); error lines of $RESULTS_DIR/build.log:"
    grep -nE "error|Error|ERROR|FAILED" "$RESULTS_DIR/build.log" | head -n 40
    exit 1
fi
{
    git -C "$REPO_DIR" rev-parse HEAD
    git -C "$REPO_DIR" status --short
    git -C "$REPO_DIR" diff | md5sum
} > "$RESULTS_DIR/code_state.txt" 2>&1

log "=== 3. C++ unit test iaxl/csrc/test/kv_pool_test.cpp ==="
docker exec -w "$REPO_DIR" "$CONTAINER_NAME" bash -lc "
set -euo pipefail
COMMON_SRCS=\$(echo iaxl/csrc/common/*.c iaxl/csrc/common/*.cpp)
g++ -std=c++20 -O2 -fopenmp -Iiaxl/csrc/include \
    iaxl/csrc/test/kv_pool_test.cpp \
    iaxl/csrc/kv_pool/mem.cpp \
    iaxl/csrc/kv_pool/storage.cpp \
    iaxl/csrc/kv_pool/record.cpp \
    \$COMMON_SRCS \
    -lsqlite3 -lpthread -o '$RESULTS_DIR/kv_pool_test_bin'
'$RESULTS_DIR/kv_pool_test_bin' '$RESULTS_DIR/kv_pool_test_dir' '$RESULTS_DIR/kv_pool_test.db'
rm -f '$RESULTS_DIR/kv_pool_test_bin'
" || exit 1

log "=== 4. tests/hotpath_refine_dev/test_record_has_and_touch.py ==="
docker exec -w "$REPO_DIR" "$CONTAINER_NAME" bash -lc "
set -euo pipefail
mkdir -p '$RESULTS_DIR/record_test'
RECORD_TEST_DIR='$RESULTS_DIR/record_test' python3 tests/hotpath_refine_dev/test_record_has_and_touch.py -v
" || exit 1

log "=== 5. Record microbench, C++ only: upstream main vs this checkout (CPUs 0-15) ==="
docker exec -w "$REPO_DIR" "$CONTAINER_NAME" bash -lc "
set -euo pipefail
UPSTREAM_SRC='$RESULTS_DIR/record_bench_upstream_src'
mkdir -p \$UPSTREAM_SRC
git archive origin/main iaxl/csrc/include iaxl/csrc/common iaxl/csrc/kv_pool/record.cpp | tar -x -C \$UPSTREAM_SRC
g++ -std=c++20 -O2 -fopenmp -DBENCH_UPSTREAM -I\$UPSTREAM_SRC/iaxl/csrc/include \
    tests/hotpath_refine_dev/bench_record_has.cpp \
    \$UPSTREAM_SRC/iaxl/csrc/kv_pool/record.cpp \
    \$(echo \$UPSTREAM_SRC/iaxl/csrc/common/*.c \$UPSTREAM_SRC/iaxl/csrc/common/*.cpp) \
    -lsqlite3 -lpthread -o '$RESULTS_DIR/bench_record_has_upstream'
g++ -std=c++20 -O2 -fopenmp -Iiaxl/csrc/include \
    tests/hotpath_refine_dev/bench_record_has.cpp \
    iaxl/csrc/kv_pool/record.cpp \
    \$(echo iaxl/csrc/common/*.c iaxl/csrc/common/*.cpp) \
    -lsqlite3 -lpthread -o '$RESULTS_DIR/bench_record_has_checkout'
echo '--- upstream main'
taskset -c 0-15 '$RESULTS_DIR/bench_record_has_upstream' '$RESULTS_DIR/bench_record_has_upstream.db'
echo '--- this checkout'
taskset -c 0-15 '$RESULTS_DIR/bench_record_has_checkout' '$RESULTS_DIR/bench_record_has_checkout.db'
rm -f '$RESULTS_DIR/bench_record_has_upstream' '$RESULTS_DIR/bench_record_has_checkout'
" || exit 1

log "=== 6. Python unit test tests/iaxl_unittest.py (GPU ${GPUS%%,*}, QAT device ${QAT_DEVICES%%|*}) ==="
docker exec -w "$REPO_DIR" "$CONTAINER_NAME" bash -lc "
set -euo pipefail
CUDA_VISIBLE_DEVICES='${GPUS%%,*}' IAXL_QAT_DEVICES='${QAT_DEVICES%%|*}' python3 tests/iaxl_unittest.py -v
" || exit 1

log "=== 7. tests/hotpath_refine_dev/test_chunk_batch.py (QAT+IAA compression, DSA copies) ==="
run_kvstore_unit_test test_chunk_batch zip "$ZIP_DSA_EXPORTS" || exit 1

log "=== 8. tests/hotpath_refine_dev/test_chunk_batch.py (no compression, CUDA copies) ==="
run_kvstore_unit_test test_chunk_batch raw "$RAW_CUDA_EXPORTS" || exit 1

log "=== 9. tests/hotpath_refine_dev/test_put_cur_stream_event.py (QAT+IAA compression, DSA copies) ==="
run_kvstore_unit_test test_put_cur_stream_event zip "$ZIP_DSA_EXPORTS" || exit 1

log "=== 10. tests/hotpath_refine_dev/test_put_cur_stream_event.py (no compression, CUDA copies) ==="
run_kvstore_unit_test test_put_cur_stream_event raw "$RAW_CUDA_EXPORTS" || exit 1

log "=== 11. benchmark/kvstore/kvstore_benchmark.sh --ranks $TP_SIZE --data-source mock (AGENTS.md example) ==="
docker exec -w "$REPO_DIR" "$CONTAINER_NAME" bash -lc "
set -eo pipefail
export CUDA_VISIBLE_DEVICES='$GPUS'
export IAXL_CACHE_DIR='$RESULTS_DIR/kvcache_benchmark'
./benchmark/kvstore/kvstore_benchmark.sh --ranks $TP_SIZE --data-source mock
" > "$RESULTS_DIR/kvstore_benchmark.log" 2>&1
BENCHMARK_RC=$?
tail -n 45 "$RESULTS_DIR/kvstore_benchmark.log"
if (( BENCHMARK_RC != 0 )) || grep -q "FAIL" "$RESULTS_DIR/kvstore_benchmark.log"; then
    log "ERROR: kvstore_benchmark.sh failed (exit $BENCHMARK_RC); see $RESULTS_DIR/kvstore_benchmark.log"
    exit 1
fi

log "=== 12. E2E: two identical >2k-token requests on $(basename "$MODEL_PATH") (TP=$TP_SIZE, GPUs $GPUS) ==="
check_gpus_free
SERVE_LOG="$RESULTS_DIR/e2e_serve.log"
CACHE_DIR="$RESULTS_DIR/kvcache_e2e"
mkdir -p "$CACHE_DIR"
: > "$SERVE_LOG"

docker exec -w "$REPO_DIR" -d "$CONTAINER_NAME" bash -lc "
exec > '$SERVE_LOG' 2>&1
export MODEL='$MODEL_PATH'
export TP_SIZE='$TP_SIZE'
export DP_SIZE=1
export CUDA_VISIBLE_DEVICES='$GPUS'
export PORT='$PORT'
export MAX_MODEL_LEN=16384
export BLOCK_SIZE=16
export IAXL_API_CONTROLLER_PORT='$CONTROLLER_PORT'
export IAXL_API_WORKER_BASE_PORT='$WORKER_BASE_PORT'
export IAXL_CACHE_DIR='$CACHE_DIR'
export IAXL_KV_COMPRESSION=1
export IAXL_QAT_ZIP_ENABLE=1
export IAXL_IAA_ZIP_ENABLE=1
export IAXL_CPU_ZIP_ENABLE=0
export IAXL_DSA_GD_ENABLE=1
export IAXL_DSA_H2D_CROSSOVER_KB='$DSA_CROSSOVER_KB'
export IAXL_DSA_D2H_CROSSOVER_KB='$DSA_CROSSOVER_KB'
export IAXL_KVSTORE_SKIP_COMPRESSION_LAYERS=1
export IAXL_DDR_POOL_TOTAL_SIZE_GB=32
export IAXL_STAGING_POOL_SIZE_GB=8
export KVSHRINK_QAT_DEVICES='$QAT_DEVICES'
exec ./examples/kvshrink-vllm-serve.sh
"

SERVE_PID=""
for _ in $(seq 1 60); do
    SERVE_PID=$(find_our_serve_pid)
    [[ -n "$SERVE_PID" ]] && break
    sleep 1
done
if [[ -z "$SERVE_PID" ]]; then
    log "ERROR: vllm serve did not appear; tail of $SERVE_LOG:"
    tr '\r' '\n' < "$SERVE_LOG" | tail -n 40
    exit 1
fi

WAITED=0
READY=0
while (( WAITED < 900 )); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        READY=1
        log "vLLM ready after ${WAITED}s (host pid $SERVE_PID)"
        break
    fi
    if [[ -z "$(find_our_serve_pid)" ]]; then
        log "ERROR: vLLM exited during startup after ${WAITED}s; tail of $SERVE_LOG:"
        tr '\r' '\n' < "$SERVE_LOG" | tail -n 40
        exit 1
    fi
    sleep 5
    WAITED=$((WAITED + 5))
done
if (( ! READY )); then
    log "ERROR: vLLM not ready within 900s"
    exit 1
fi

log "Sending two identical >2k-token requests consecutively..."
python3 - "$PORT" "$MODEL_PATH" "$SERVE_LOG" "$RESULTS_DIR/e2e_two_requests.json" << 'PY'
import json, os, re, sys, time, urllib.request

port = int(sys.argv[1])
model = sys.argv[2]
serve_log = sys.argv[3]
out_path = sys.argv[4]

paragraphs = []
for idx in range(180):
    paragraphs.append(
        f"Record {idx:03d}: The Intel Xeon 6767P server runs Qwen3-32B with "
        f"KVShrink DDR cache verification paragraph number {idx:03d}."
    )
paragraphs.append(
    "Key fact: The project codename for this KV cache verification is NEON-DRAGON-7421."
)
paragraphs.append(
    "Question: What is the exact project codename mentioned in the Key fact above? "
    "Reply concisely with the codename."
)
prompt = "\n".join(paragraphs)

request_body = {
    "model": model,
    "messages": [{"role": "user", "content": prompt}],
    "temperature": 0.0,
    "seed": 42,
    "max_tokens": 64,
    "chat_template_kwargs": {"enable_thinking": False},
}

def send_once():
    payload = json.dumps(request_body).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    return data, elapsed_ms

def read_connector_lines(path, offset):
    with open(path, "rb") as fp:
        fp.seek(offset)
        chunk = fp.read().decode("utf-8", errors="replace").replace("\r", "\n")
    lines = []
    matched = []
    for line in chunk.splitlines():
        if "get_num_new_matched_tokens" in line:
            lines.append(line)
            m = re.search(r"externally-cached tokens:\s*(\d+)", line)
            if m:
                matched.append(int(m.group(1)))
    return lines, matched

def has_garble(text):
    if "\ufffd" in text:
        return True
    for ch in text:
        if ord(ch) < 32 and ch not in ("\n", "\r", "\t"):
            return True
    return False

off0 = os.path.getsize(serve_log)
cold_data, cold_ms = send_once()
time.sleep(1)
cold_lines, cold_matched = read_connector_lines(serve_log, off0)

off1 = os.path.getsize(serve_log)
hit_started_at = time.time()
hit_data, hit_ms = send_once()
time.sleep(1)
hit_lines, hit_matched = read_connector_lines(serve_log, off1)

cold_text = cold_data["choices"][0]["message"]["content"]
hit_text = hit_data["choices"][0]["message"]["content"]
prompt_tokens = cold_data["usage"]["prompt_tokens"]
hit_prompt_tokens = hit_data["usage"]["prompt_tokens"]

report = {
    "request_body": request_body,
    "prompt_chars": len(prompt),
    "prompt_tokens_req1": prompt_tokens,
    "prompt_tokens_req2": hit_prompt_tokens,
    "req1_elapsed_ms": round(cold_ms, 2),
    "req2_elapsed_ms": round(hit_ms, 2),
    "req2_started_at": hit_started_at,
    "req1_matched_tokens": cold_matched,
    "req2_matched_tokens": hit_matched,
    "req1_connector_lines": cold_lines,
    "req2_connector_lines": hit_lines,
    "req1_response": cold_text,
    "req2_response": hit_text,
    "req1_has_garble": has_garble(cold_text),
    "req2_has_garble": has_garble(hit_text),
    "req1_has_answer": "NEON-DRAGON-7421" in cold_text,
    "req2_has_answer": "NEON-DRAGON-7421" in hit_text,
    "byte_identical": cold_text == hit_text,
    "passed": (
        prompt_tokens >= 2000
        and cold_matched == [0]
        and len(hit_matched) > 0
        and hit_matched[-1] >= 2000
        and ("NEON-DRAGON-7421" in cold_text)
        and ("NEON-DRAGON-7421" in hit_text)
        and (not has_garble(cold_text))
        and (not has_garble(hit_text))
    ),
}
with open(out_path, "w", encoding="utf-8") as fp:
    json.dump(report, fp, indent=2, ensure_ascii=False)

summary = dict(report)
del summary["request_body"]
print(json.dumps(summary, indent=2, ensure_ascii=False))
if not report["passed"]:
    raise SystemExit("E2E two-request verification FAILED")
PY
E2E_RC=$?
if (( E2E_RC != 0 )); then
    exit "$E2E_RC"
fi

log "Rows of the scheduler's chunks.db that the second request refreshed:"
docker exec -i "$CONTAINER_NAME" python3 - "$CACHE_DIR" "$RESULTS_DIR/e2e_two_requests.json" 16 << 'PY'
import glob
import json
import os
import sqlite3
import sys

cache_dir = sys.argv[1]
with open(sys.argv[2], encoding="utf-8") as handle:
    report = json.load(handle)
block_size = int(sys.argv[3])

db_paths = glob.glob(os.path.join(cache_dir, "**", "*_rank0", "chunks.db"), recursive=True)
if len(db_paths) != 1:
    raise SystemExit(f"expected one rank0 chunks.db under {cache_dir}, found {db_paths}")
connection = sqlite3.connect(f"file:{db_paths[0]}?mode=ro", uri=True)
total_rows = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
refreshed_rows = connection.execute(
    "SELECT COUNT(*) FROM chunks WHERE last_access >= ?", (report["req2_started_at"],)
).fetchone()[0]
connection.close()

hit_blocks = report["req2_matched_tokens"][-1] // block_size
print(
    f"{db_paths[0]}: {total_rows} rows, {refreshed_rows} refreshed since the second request "
    f"started, {hit_blocks} blocks hit"
)
if refreshed_rows < hit_blocks:
    raise SystemExit("E2E touch verification FAILED")
PY
TOUCH_RC=$?
if (( TOUCH_RC != 0 )); then
    exit "$TOUCH_RC"
fi

ERROR_LINES=$(tr '\r' '\n' < "$SERVE_LOG" | grep -cE "ERROR|IAXL check failed|Traceback")
log "e2e_serve.log lines with ERROR / IAXL check failed / Traceback: $ERROR_LINES"
if (( ERROR_LINES != 0 )); then
    tr '\r' '\n' < "$SERVE_LOG" | grep -nE "ERROR|IAXL check failed|Traceback" | head -n 20
    exit 1
fi
exit 0
