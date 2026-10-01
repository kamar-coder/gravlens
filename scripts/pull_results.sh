#!/usr/bin/env bash
# Mac-side: pull results/ from the pod back to this repo.
#   POD_ALIAS=gravlens-pod bash scripts/pull_results.sh
# Works with rsync on normal providers. On RunPod Secure Cloud rsync/scp fail,
# so it falls back to runpodctl instructions automatically.
set -euo pipefail

POD="${POD_ALIAS:-gravlens-pod}"
REMOTE_DIR="${REMOTE_DIR:-/workspace/gravlens/results}"
LOCAL_DIR="${LOCAL_DIR:-$(pwd)/results}"

mkdir -p "$LOCAL_DIR"
echo "Syncing $POD:$REMOTE_DIR -> $LOCAL_DIR"

if rsync -av --progress "$POD:$REMOTE_DIR/" "$LOCAL_DIR/"; then
  echo "OK — results are on your Mac at $LOCAL_DIR"
else
  echo ""
  echo "rsync/scp failed (RunPod Secure Cloud blocks them). Use runpodctl instead:"
  echo "  On the POD:    cd /workspace/gravlens && runpodctl send results"
  echo "  On your MAC:   runpodctl receive <code>"
  exit 1
fi
