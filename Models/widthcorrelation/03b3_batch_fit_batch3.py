"""
Step 3b-3: batch Gaussian profile fitting for the 21 Batch 3 experiments,
using the EXACT SAME validated method as 03b_batch_fit.py / 03b2_..._new.py
(log-parabola fast fit + scipy hybrid refit for poor rows), via the shared
gaussian_fit.py module -- not reimplemented, so results are directly
comparable/poolable with the earlier batches' widths/*.npz files.

min_region_px=8 (the original, non-relaxed value): Batch 3's nozzle
diameters are 0.2mm and 0.3mm, the same range as the original 30-experiment
flashing set that 8px was validated on -- unlike the d=0.4mm batch's narrow
non-flashing jets (03b2_batch_fit_new.py), which needed the relaxed 6px.

Fits the FULL available window (nozzle to window_edge), same as the
original -- the "only trust z<=15mm" restriction is applied downstream (in
04_statistics.py), not baked into the fit itself.

Reads geometry from step3a3_geometry_batch3.csv (status == "OK" only, so
n47/n48 -- flagged CHECK/NaN in the geometry cross-check -- are skipped
until that's resolved). Output goes into the SAME output/widths/ directory
as the other batches (filenames are b{batch}_n{exp}.npz, so no collision).
Resumable: skips any experiment that already has a widths/*.npz.

Usage: python3 03b3_batch_fit_batch3.py [--seconds N]  (default 30)
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

from gaussian_fit import fit_frame as _fit_frame_shared

R2_REFIT = 0.90
PIX = 0.05606
ROW_STRIDE = 4
REL_FIT_LEVEL = 0.30
MIN_PEAK = 15.0
EDGE_MARGIN = 20
MIN_REGION_PX = 8  # same as the original 30 (0.2/0.3mm flashing) -- see module docstring

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # Models/widthcorrelation -> Models -> repo root
OUT = os.path.join(HERE, "output", "widths")
os.makedirs(OUT, exist_ok=True)


def list_frames(exp_dir):
    fs = [f for f in glob.glob(os.path.join(exp_dir, "**", "*.tif"), recursive=True)
          if "avg_image" not in os.path.basename(f)]
    return sorted(fs)


def fit_frame(im, window_mask, rows):
    """Thin wrapper: this experiment set's fixed constants + the shared fit routine."""
    return _fit_frame_shared(im, window_mask, rows, r2_refit=R2_REFIT,
                              rel_fit_level=REL_FIT_LEVEL, min_peak=MIN_PEAK,
                              min_region_px=MIN_REGION_PX)


def process_experiment(row):
    tag = f"b{row.batch}_n{row.exp}"
    path = os.path.join(OUT, tag + ".npz")
    if os.path.exists(path):
        return "skip"
    exp_dir = os.path.join(ROOT, f"Batch {row.batch}", row.folder)
    frames = list_frames(exp_dir)
    if not frames:
        return "no frames"
    nozzle, wedge = int(row.nozzle_row), int(row.window_edge_row)
    rows = np.arange(nozzle, wedge + EDGE_MARGIN, -ROW_STRIDE)
    hits = glob.glob(os.path.join(exp_dir, "**", "avg_image_nc.tif"), recursive=True)
    if hits:
        avg = np.asarray(Image.open(hits[0]), dtype=float)
    else:
        avg = None
        for f in frames[::25]:
            a = np.asarray(Image.open(f), dtype=float)
            avg = a if avg is None else avg + a
    window_mask = avg > 0

    acc = {k: [] for k in ("sigma", "A", "mu", "B", "r2")}
    for f in frames:
        im = np.asarray(Image.open(f), dtype=np.float64)
        res = fit_frame(im, window_mask, rows)
        for k in acc:
            acc[k].append(res[k])
    arrays = {k: np.vstack(v) for k, v in acc.items()}
    np.savez_compressed(
        path, z_px=(nozzle - rows).astype(np.int32),
        nozzle_row=nozzle, centerline_col=int(row.centerline_col),
        pix_mm=PIX, n_frames=len(frames), **arrays)
    return f"done ({len(frames)} frames, {len(rows)} rows)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30)
    args = ap.parse_args()

    geo = pd.read_csv(os.path.join(HERE, "output", "step3a3_geometry_batch3.csv"))
    geo = geo[geo.status == "OK"]

    t0 = time.time()
    for row in geo.itertuples():
        if time.time() - t0 > args.seconds:
            print("time budget reached")
            sys.exit(0)
        r = process_experiment(row)
        if r != "skip":
            print(f"b{row.batch}_n{row.exp}: {r}  [{time.time()-t0:.0f}s]")
    print("ALL DONE")


if __name__ == "__main__":
    main()
