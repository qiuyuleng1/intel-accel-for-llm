#!/usr/bin/env bash
# Copy this checkout (including uncommitted changes) to the L20 host. Run it on the development host:
#   bash tests/hotpath_refine_dev/sync_to_l20.sh
set -euo pipefail

LOCAL_REPO_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
REMOTE_HOST="${REMOTE_HOST:-qiuyu@10.239.23.130}"
REMOTE_REPO_DIR="${REMOTE_REPO_DIR:-/home/qiuyu/iaxl_kvstore_hotpot_refine}"

rsync -a --info=stats1 \
    --exclude '/_data' \
    --exclude '/_build' \
    --exclude '/_lib' \
    --exclude '/build' \
    --exclude '/log.kvshrink-vllm' \
    --exclude '/tests/hotpath_refine_dev/results' \
    --exclude '*.so' \
    --exclude '*.egg-info' \
    --exclude '__pycache__' \
    "$LOCAL_REPO_DIR/" "$REMOTE_HOST:$REMOTE_REPO_DIR/"
echo "synced $LOCAL_REPO_DIR -> $REMOTE_HOST:$REMOTE_REPO_DIR"
