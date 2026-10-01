#!/usr/bin/env bash
set -u
cd /workspace/gravlens/data/silver
wget -c --show-progress "https://zenodo.org/records/11215506/files/pristine_bright.zip?download=1" &
wget -c --show-progress "https://zenodo.org/records/11215506/files/sims.15-.5.zip?download=1" &
wait
echo '=== SILVER DOWNLOAD DONE ==='
ls -lh
md5sum pristine_bright.zip sims.15-.5.zip
