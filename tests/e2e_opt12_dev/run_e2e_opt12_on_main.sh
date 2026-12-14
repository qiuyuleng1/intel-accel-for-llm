#!/usr/bin/env bash
set -eo pipefail

REPO_DIR="/home/pese/qiuyu/iaxl_kvstore_hotpot"
DEV_DIR="$REPO_DIR/tests/e2e_opt12_dev"
WORKTREE_OPT12="$DEV_DIR/worktree_opt12_on_main"
PREV_RESULTS_DIR="$DEV_DIR/results/Qwen3-32B_tp8_32k_origin_main_vs_opt_all_20261211_092951"
OPT12_COMMIT="6371aee4f6502f00e1cc179bdaa8779accc0a270"
CONTAINER_NAME="iaxl-e2e-opt12-qiuyu"
IMAGE_NAME="vllm-iaxl-dev-pr70:1.6.0"
MODEL_PATH="/media/model-space/Qwen3-32B"
HOST_UID=$(id -u)
HOST_GID=$(id -g)

cd "$REPO_DIR"
mkdir -p "$REPO_DIR/_data"

TS=$(date +%Y%m%d_%H%M%S)
RESULTS_DIR="$DEV_DIR/results/Qwen3-32B_tp8_32k_opt12_on_b10198b_${TS}"
mkdir -p "$RESULTS_DIR"
ln -sfn "$RESULTS_DIR" "$DEV_DIR/results/latest_opt12_on_main"

echo "RESULTS_DIR=$RESULTS_DIR"
echo "PREV_RESULTS_DIR=$PREV_RESULTS_DIR"
echo "OPT12_COMMIT=$OPT12_COMMIT"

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
export IAXL_STAGING_POOL_SIZE_GB=48

source "$REPO_DIR/setvars.sh"

DETACHED_ARGS=()
for arg in "${DOCKER_RUN_ARGS[@]}"; do
    if [[ "$arg" == "--rm" || "$arg" == "-it" ]]; then
        continue
    fi
    DETACHED_ARGS+=("$arg")
done

if ! docker ps --format "{{.Names}}" | grep -qx "$CONTAINER_NAME"; then
    if docker ps -a --format "{{.Names}}" | grep -qx "$CONTAINER_NAME"; then
        docker rm -f "$CONTAINER_NAME" >/dev/null
    fi
    echo "=== Starting container $CONTAINER_NAME ($IMAGE_NAME) ==="
    docker run -d "${DETACHED_ARGS[@]}" "$IMAGE_NAME" sleep infinity >/dev/null
else
    echo "=== Reusing running container $CONTAINER_NAME ==="
fi

setup_opt12_worktree() {
    cd "$REPO_DIR"
    if [[ -d "$WORKTREE_OPT12" ]]; then
        git worktree remove --force "$WORKTREE_OPT12" 2>/dev/null || rm -rf "$WORKTREE_OPT12"
    fi
    git worktree prune
    git worktree add --detach "$WORKTREE_OPT12" "$OPT12_COMMIT"
    ln -s "$REPO_DIR/_build" "$WORKTREE_OPT12/_build"
    ln -s "$REPO_DIR/_lib" "$WORKTREE_OPT12/_lib"
}

cleanup() {
    docker exec -w "$REPO_DIR" "$CONTAINER_NAME" bash -lc '
        git config --global --add safe.directory "$PWD" 2>/dev/null || true
        pip install -e . --no-build-isolation >/dev/null 2>&1 || true
    ' || true
    docker exec "$CONTAINER_NAME" bash -lc "chown -R ${HOST_UID}:${HOST_GID} '$RESULTS_DIR' '$WORKTREE_OPT12'" 2>/dev/null || true
    cd "$REPO_DIR"
    if [[ -d "$WORKTREE_OPT12" ]]; then
        git worktree remove --force "$WORKTREE_OPT12" 2>/dev/null || rm -rf "$WORKTREE_OPT12"
        git worktree prune 2>/dev/null || true
    fi
}
trap cleanup EXIT

setup_opt12_worktree

echo ""
echo "==========================================================="
echo "=== Running kvshrink-opt12 ($OPT12_COMMIT) ($(date +'%F %T')) ==="
echo "==========================================================="

git -C "$WORKTREE_OPT12" rev-parse HEAD
git -C "$WORKTREE_OPT12" status --short

echo "--- Building torch_ext for kvshrink-opt12 ($WORKTREE_OPT12) ---"
docker exec -w "$WORKTREE_OPT12" "$CONTAINER_NAME" bash -lc '
set -eo pipefail
git config --global --add safe.directory "$PWD"
git config --global --add safe.directory /home/pese/qiuyu/iaxl_kvstore_hotpot
pip install -e . --no-build-isolation
python3 -c "import iaxl, kvshrink; print(\"IMPORTED:\", iaxl.__file__, kvshrink.__file__)"
' 2>&1 | tee "$RESULTS_DIR/build_kvshrink-opt12.log"

echo "--- Running vllm bench serve for kvshrink-opt12 ---"
docker exec -w "$WORKTREE_OPT12" "$CONTAINER_NAME" bash -lc "
set -eo pipefail
export REPO_ROOT='$WORKTREE_OPT12'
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
export IAXL_STAGING_POOL_SIZE_GB=48
export IAXL_SCRATCH_POOL_SIZE_GB=48
export IAXL_DDR_POOL_TOTAL_SIZE_GB=320
export E2E_HIT_CHECK_SCRIPT='$DEV_DIR/check_e2e_hit.py'
export CONFIGS='kvshrink-opt12'
export RESULTS_DIR='$RESULTS_DIR'
bash '$DEV_DIR/kvshrink-benchmark.sh'
"

echo "--- GPU check after kvshrink-opt12 ---"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

echo "--- Generating combined 3-way comparison CSV ---"
python3 - "$PREV_RESULTS_DIR/summary.csv" "$RESULTS_DIR/summary.csv" "$RESULTS_DIR/combined_3way_summary.csv" <<'PY'
import csv, sys

prev_csv, cur_csv, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
rows = []
header = None
for path in (prev_csv, cur_csv):
    with open(path) as f:
        reader = csv.DictReader(f)
        if header is None:
            header = reader.fieldnames
        for r in reader:
            rows.append(r)

order = {"kvshrink-origin-main": 0, "kvshrink-opt12": 1, "kvshrink-opt-all": 2}
rows.sort(key=lambda r: (order.get(r["config"], 99), int(r["hit_rate_pct"]), int(r["max_concurrency"])))

with open(out_csv, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=header)
    writer.writeheader()
    writer.writerows(rows)

print("Wrote combined_3way_summary.csv with", len(rows), "rows")
PY

echo ""
echo "=== COMBINED 3-WAY SUMMARY CSV ==="
cat "$RESULTS_DIR/combined_3way_summary.csv"
echo "=== E2E_OPT12_ON_MAIN_DONE exit=0 results_dir=$RESULTS_DIR ==="
