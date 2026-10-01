#!/usr/bin/env bash
set -u
cd /workspace/gravlens/data/silver
wget -c --show-progress "https://zenodo.org/records/11215506/files/pristine_bright.zip?download=1" -O pristine_bright.zip &
wget -c --show-progress "https://zenodo.org/records/11215506/files/sims.15-.5.zip?download=1" -O sims.15-.5.zip &
wait
echo '=== RESUME DONE, verifying md5 ==='
printf '2f055e471804c998c7fc1425d0438005  pristine_bright.zip\n9069386adad8cd735fb29ab17d1ebd28  sims.15-.5.zip\n' > expected.md5
md5sum -c expected.md5
