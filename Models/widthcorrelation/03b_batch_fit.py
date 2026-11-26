"""
Step 3b: batch Gaussian profile fitting over all frames of all experiments.

Method (per frame, per row):
  1. valid columns = window region (avg image > 0 on that row)
  2. baseline B = 10th percentile of the frame row within the window (fog level)
  3. I' = max(I - B, 0); peak A0 = max of lightly smoothed I'
  4. fit pixels with I' >= 0.30*A0 : parabola on ln(I') -> mu, sigma (analytic
     Gaussian LSQ, no iterative optimizer)
  5. R^2 of the model  B + A*exp(-(x-mu)^2/2sigma^2)  over the window columns

Rows are sampled every ROW_STRIDE px from the nozzle (per-experiment geometry
from step3a_geometry.csv) up to 20 px before the window edge.

Output: output/widths/b{batch}_n{exp}.npz with arrays
  sigma, A, mu, B, r2  (n_frames x n_z, float32; NaN = invalid)
  z_px (n_z,), plus scalars: nozzle_row, centerline_col, pix_mm
Resumable: experiments with an existing npz are skipped.
Usage: python3 03b_batch_fit.py [--seconds N]  (default 30; stops when exceeded)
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

R2_REFIT = 0.90          # scipy envelope refit below this fast-fit R^2
PIX = 0.05606
ROW_STRIDE = 4
REL_FIT_LEVEL = 0.30     # fit pixels above this fraction of local peak
MIN_PEAK = 15.0          # minimum baseline-subtracted peak to accept a row
EDGE_MARGIN = 20         # px kept clear of the window edge
MIN_REGION_PX = 8        # original 30 experiments' wide flashing plumes (see gaussian_fit.py)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # Models/widthcorrelation -> Models -> repo root
OUT = os.path.join(HERE, "output", "widths")
os.makedirs(OUT, exist_ok=True)


def fit_frame(im, window_mask, rows):
    """Thin wrapper: this experiment set's fixed constants + the shared fit routine."""
    return _fit_frame_shared(im, window_mask, rows, r2_refit=R2_REFIT,
                              rel_fit_level=REL_FIT_LEVEL, min_peak=MIN_PEAK,
                              min_region_px=MIN_REGION_PX)


def list_frames(exp_dir):
    fs = [f for f in glob.glob(os.path.join(exp_dir, "**", "*.tif"), recursive=True)
          if "avg_image" not in os.path.basename(f)]
    return sorted(fs)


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
    rows = np.arange(nozzle, wedge + EDGE_MARGIN, -ROW_STRIDE)  # upward
    # window mask from avg image (>0 inside lens circle)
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
    geo = pd.read_csv(os.path.join(HERE, "output", "step3a_geometry.csv"))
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
