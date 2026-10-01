#!/usr/bin/env bash
# Mac-side: connect to the pod and print GPU + disk info in one shot.
#   POD_HOST=<ssh-alias-or-user@host> [POD_PORT=22] bash scripts/pod-connect.sh
set -euo pipefail

HOST="${POD_HOST:-${1:-}}"
PORT="${POD_PORT:-22}"

if [ -z "$HOST" ]; then
  echo "Usage: POD_HOST=alias|user@host [POD_PORT=22] bash scripts/pod-connect.sh"
  echo "  (an alias like 'gravlens-pod' works if it's in ~/.ssh/config — see scripts/ssh-config.example)"
  exit 1
fi

echo "Connecting to $HOST:$PORT ..."
ssh -p "$PORT" "$HOST" 'echo "--- GPU ---"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no nvidia-smi"; echo "--- DISK ---"; df -h /workspace 2>/dev/null || df -h /'
