#!/usr/bin/env bash
# Send a file or directory to the pod via runpodctl (croc).
# Run on whichever machine has the file. Prints a receive code for the other side.
#   bash scripts/pod-send.sh <file-or-dir>
set -euo pipefail
if [ $# -lt 1 ]; then
  echo "Usage: $0 <file-or-dir>"
  echo "  Sender prints a code; run scripts/pod-recv.sh <code> on the other machine."
  exit 1
fi
runpodctl send "$@"
