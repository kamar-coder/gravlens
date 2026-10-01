#!/usr/bin/env python3
"""Fetch DESI Legacy Survey cutouts for confident galaxy lenses in lenscat.

Downloads a 256x256 grz JPEG for each RA/Dec, skips blank/out-of-footprint
responses, and logs a summary. 8 threads, gentle on the server.

Run (from repo root, on the pod):
  python scripts/fetch_lenscat.py --csv data/lenscat/catalog.csv \
      --out_dir data/lenscat/cutouts --threads 8
"""
import argparse
import csv
import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from PIL import Image

BASE = "https://www.legacysurvey.org/viewer/jpeg-cutout"


def fetch_one(name, ra, dec, out_dir, size=256, layer="ls-dr11", bands="grz"):
    url = (f"{BASE}?ra={ra}&dec={dec}&layer={layer}"
           f"&pixscale=0.262&bands={bands}&size={size}")
    out_path = Path(out_dir) / f"{name}.jpg"
    if out_path.exists():
        return True, "cached"
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=40)
            if r.status_code != 200:
                return False, f"HTTP {r.status_code}"
            data = r.content
            if len(data) < 500:
                return False, f"tiny ({len(data)}B)"
            im = Image.open(io.BytesIO(data))
            im.verify()                       # ensure a valid JPEG
            im = Image.open(io.BytesIO(data))  # reopen for pixel stats
            arr = np.asarray(im.convert("L"))
            if arr.std() < 1.5:
                return False, f"blank (std={arr.std():.2f})"
            out_path.write_bytes(data)
            return True, f"ok std={arr.std():.2f}"
        except Exception as e:  # noqa: BLE001
            time.sleep(0.5 + attempt)
            last = str(e)[:60]
    return False, f"error {last}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/lenscat/catalog.csv")
    ap.add_argument("--out_dir", default="data/lenscat/cutouts")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--grading", default="confident")
    ap.add_argument("--type", default="galaxy")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(args.csv, newline="") as f:
        for r in csv.DictReader(f):
            if r["grading"] == args.grading and r["type"] == args.type:
                rows.append((r["name"], float(r["RA [deg]"]), float(r["DEC [deg]"])))
    print(f"targets: {len(rows)}")

    ok = fail = 0
    fails = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        futs = {ex.submit(fetch_one, n, ra, dec, out): n
                for n, ra, dec in rows}
        for i, fut in enumerate(as_completed(futs), 1):
            good, msg = fut.result()
            if good:
                ok += 1
            else:
                fail += 1
                fails.append((futs[fut], msg))
            if i % 200 == 0:
                print(f"  {i}/{len(rows)} ok={ok} fail={fail} "
                      f"({time.time()-t0:.0f}s)", flush=True)

    print(f"DONE ok={ok} fail={fail} in {time.time()-t0:.0f}s")
    if fails:
        with open(out / "failures.txt", "w") as f:
            for n, m in fails:
                f.write(f"{n}\t{m}\n")
        print(f"failures -> {out/'failures.txt'} ({len(fails)})")


if __name__ == "__main__":
    main()
