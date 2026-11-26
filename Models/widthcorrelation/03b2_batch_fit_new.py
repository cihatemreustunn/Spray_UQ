"""
Step 3b-2: batch Gaussian profile fitting for the 13 new experiments, using
the EXACT SAME validated method as 03b_batch_fit.py (log-parabola fast fit +
scipy hybrid refit for poor rows) -- copied verbatim, not reimplemented, so
results are directly comparable/poolable with the original 30 experiments'
widths/*.npz files. A half-max threshold was a crude stand-in
used only for quick VAE sanity checks; the Gaussian fit is the validated,
correct width measurement and should be used for real validation.

Fits the FULL available window (nozzle to window_edge), same as the
original -- the "only trust z<=15mm" restriction (chamber air circulation
disperses the spray beyond that) is applied downstream, when building
per-experiment width statistics, not baked into the fit itself. This
matches how the original 25mm cutoff was applied (in 04_statistics.py, not
03b_batch_fit.py).

Reads geometry from BOTH step3a_geometry.csv and step3a2_geometry_new.csv;
skips any experiment that already has a widths/*.npz (so the original 30
are left untouched, only the new 12 -- n132 excluded -- get fit).

Run LOCALLY: this is the same per-frame/per-row scipy-fitting workload that
required a --seconds budget and multiple runs for the original 30
experiments; expect it to take a while for 12 more.

Usage: python3 03b2_batch_fit_new.py [--seconds N]  (default 30)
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
# Original 03b_batch_fit.py required >=8px contiguous above-30%-of-peak region,
# tuned for wide flashing plumes. The new non-flashing jets (b1_n68-72) are only
# ~7px wide at the core with a clean, high-SNR Gaussian-shaped profile -- relaxed
# to 6px so these get fit too, rather than silently skipped. New-experiments-only
# change; the original 30's already-computed widths/*.npz are untouched (skip-if-exists).
MIN_REGION_PX = 6

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # Models/widthcorrelation -> Models -> repo root
OUT = os.path.join(HERE, "output", "widths")
os.makedirs(OUT, exist_ok=True)

EXCLUDE = {(2, 132)}
# fit under the old 8px minimum silently skipped these (jet ~7px wide, clean
# profile) -- force refit now that MIN_REGION_PX was relaxed to 6.
FORCE_REFIT = {(1, 68), (1, 69), (1, 70), (1, 71), (1, 72)}


def list_frames(exp_dir):
    fs = [f for f in glob.glob(os.path.join(exp_dir, "**", "*.tif"), recursive=True)
          if "avg_image" not in os.path.basename(f)]
    return sorted(fs)


def fit_frame(im, window_mask, rows):
    """Thin wrapper: this experiment set's fixed constants (note relaxed
    MIN_REGION_PX=6, see module docstring) + the shared fit routine."""
    return _fit_frame_shared(im, window_mask, rows, r2_refit=R2_REFIT,
                              rel_fit_level=REL_FIT_LEVEL, min_peak=MIN_PEAK,
                              min_region_px=MIN_REGION_PX)


def process_experiment(row):
    tag = f"b{row.batch}_n{row.exp}"
    path = os.path.join(OUT, tag + ".npz")
    force = (int(row.batch), int(row.exp)) in FORCE_REFIT
    if os.path.exists(path) and not force:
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

    geo1 = pd.read_csv(os.path.join(HERE, "output", "step3a_geometry.csv"))
    geo1 = geo1[geo1.status == "OK"]
    geo2 = pd.read_csv(os.path.join(HERE, "output", "step3a2_geometry_new.csv"))
    geo2 = geo2[geo2.status == "OK"]
    geo = pd.concat([geo1, geo2], ignore_index=True)
    geo = geo[~geo.apply(lambda r: (int(r.batch), int(r.exp)) in EXCLUDE, axis=1)]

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
