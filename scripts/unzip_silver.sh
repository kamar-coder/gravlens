#!/usr/bin/env bash
set -u
cd /workspace/gravlens/data/silver
unzip -q pristine_bright.zip &
unzip -q sims.15-.5.zip &
wait
echo '=== UNZIP DONE ==='
ls -lh *.npy 2>/dev/null
