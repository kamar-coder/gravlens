#!/usr/bin/env bash
# Pod-side data downloader. Run ON THE POD (not the Mac).
#   DATA_ROOT=/workspace/gravlens/data bash scripts/download_data.sh
# All downloads resume with `wget -c`. GZD image zips are fetched in parallel
# and verified against the official Zenodo MD5 checksums.
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/workspace/gravlens/data}"
mkdir -p "$DATA_ROOT"/{euclid,castles,bologna,gzd}

echo "==> Step 1/5: Euclid Q1 SLDE (~150 MB, confirmed real lenses)"
cd "$DATA_ROOT/euclid"
wget -c -q --show-progress "https://zenodo.org/records/19260200/files/SLDE_F_zenodo.zip?download=1" -O SLDE_F_zenodo.zip
wget -c -q --show-progress "https://zenodo.org/records/19260200/files/lens_table.csv?download=1" -O lens_table.csv
wget -c -q --show-progress "https://zenodo.org/records/17425610/files/q1_missed_targets_AstroVink.zip?download=1" -O q1_missed_targets_AstroVink.zip
wget -c -q --show-progress "https://zenodo.org/records/17425610/files/q1_missed_targets_AstroVink_catalog.csv?download=1" -O q1_missed_targets_AstroVink_catalog.csv

echo "==> Step 2/5: CASTLES confirmed lenses (FITS tarball)"
cd "$DATA_ROOT/castles"
wget -c -q --show-progress "https://lweb.cfa.harvard.edu/castles/castles-fits.tgz" -O castles-fits.tgz
tar xzf castles-fits.tgz 2>/dev/null || echo "  (extract manually with: tar xzf castles-fits.tgz)"

echo "==> Step 3/5: Galaxy Zoo DECaLS labels + schema (small)"
cd "$DATA_ROOT/gzd"
wget -c -q --show-progress "https://zenodo.org/records/4573248/files/gz_decals_volunteers_5.parquet?download=1" -O gz_decals_volunteers_5.parquet
wget -c -q --show-progress "https://zenodo.org/records/4573248/files/schema.md?download=1" -O schema.md

echo "==> Step 4/5: Galaxy Zoo DECaLS images (~104 GB, 4 zips in parallel)"
cd "$DATA_ROOT/gzd"
for i in 1 2 3 4; do
  ( wget -c -q --show-progress \
      "https://zenodo.org/records/4573248/files/gz_decals_dr5_png_part${i}.zip?download=1" \
      -O "gz_decals_dr5_png_part${i}.zip" ) &
done
wait

echo "==> Step 5/5: verify GZD checksums"
cd "$DATA_ROOT/gzd"
cat > expected.md5 <<'EOF'
f80e2a847cc7b1b3b6015e5214e368da  gz_decals_dr5_png_part1.zip
9c21464506c69acc35d3d5331786d361  gz_decals_dr5_png_part2.zip
24b9f3bafe23f5aa8e6c0ae0f60c0b50  gz_decals_dr5_png_part3.zip
30d2662d34590e2786721ecb738fad8a  gz_decals_dr5_png_part4.zip
EOF
if md5sum -c expected.md5; then
  echo "  GZD checksums OK"
else
  echo "  WARNING: one or more GZD zips failed checksum — re-run this script to resume."
fi

echo ""
echo "==> Bologna Lens Challenge (~7 GB simulated):"
echo "  The canonical portal (metcalf1.difa.unibo.it/blf-portal/gg_challenge.html)"
echo "  is intermittently offline. Set BOLOGNA_URL to a mirror and rerun:"
echo '  BOLOGNA_URL=<mirror-url> bash scripts/download_data.sh'
if [ -n "${BOLOGNA_URL:-}" ]; then
  cd "$DATA_ROOT/bologna"
  wget -c -q --show-progress "$BOLOGNA_URL" -O bologna.tar.gz
  tar xzf bologna.tar.gz 2>/dev/null || echo "  (adjust extract command to the archive format)"
fi

echo "DONE -> $DATA_ROOT"
