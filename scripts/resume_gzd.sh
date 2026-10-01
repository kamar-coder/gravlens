#!/usr/bin/env bash
set -u
cd /workspace/gravlens/data/gzd
for i in 1 2 4; do
  wget -c --show-progress "https://zenodo.org/records/4573248/files/gz_decals_dr5_png_part${i}.zip?download=1" &
done
wait
echo '=== resume finished, verifying md5 ==='
md5sum -c expected.md5
