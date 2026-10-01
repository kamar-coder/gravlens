#!/usr/bin/env bash
# Receive files sent via runpodctl (croc).
# Run on the receiving machine after pod-send.sh printed a code.
#   bash scripts/pod-recv.sh <code>
set -euo pipefail
if [ $# -lt 1 ]; then
  echo "Usage: $0 <code>"
  exit 1
fi
runpodctl receive "$@"
