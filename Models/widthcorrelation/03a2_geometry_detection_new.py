"""
Step 3a-2: geometry detection for the 13 newly added (d=0.4mm) experiments.

Same automatic detection as 03a_geometry_detection.py (centerline column,
nozzle-tip row, window-edge row from the average image), but scoped to just
the new experiments and written to a SEPARATE output file -- deliberately
not touching output/step3a_geometry.csv, which the validated 30-experiment
pipeline (the archived flashing-only precursor, superseded by Models/cvae/)
depends on.

Cross-checks against Experimental_data.csv's width columns instead of
Spray_data_cleaned.csv (which doesn't have these experiments). Note: most of
these experiments have near-zero measured width (narrow non-flashing jet),
so a low MAE here is a weaker confirmation signal than for the flashing
experiments -- worth a visual preview check too (--preview), not just MAE.

Output: output/step3a2_geometry_new.csv
"""
import csv
import glob
import os

import numpy as np
import pandas as pd
from PIL import Image
from skimage.filters import threshold_otsu

PIX = 0.05606
MIN_PEAK = 15.0
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # Models/widthcorrelation -> Models -> repo root
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)

NEW_EXPS = {(1, 68), (1, 69), (1, 70), (1, 71), (1, 72),
            (2, 131), (2, 132), (2, 134), (2, 135), (2, 136), (2, 137), (2, 138), (2, 140)}


def load_avg_image(exp_dir):
    hits = glob.glob(os.path.join(exp_dir, "**", "avg_image_nc.tif"), recursive=True)
    if hits:
        return np.asarray(Image.open(hits[0]), dtype=float)
    frames = [f for f in glob.glob(os.path.join(exp_dir, "**", "*.tif"), recursive=True)
              if "avg_image" not in os.path.basename(f)]
    if not frames:
        return None
    acc = None
    for f in sorted(frames):
        a = np.asarray(Image.open(f), dtype=float)
        acc = a if acc is None else acc + a
    return acc / len(frames)


def detect_geometry(avg):
    col_center = int(np.argmax(avg.sum(axis=0)))
    rows = np.where(avg.max(axis=1) > MIN_PEAK)[0]
    if len(rows) == 0:
        return col_center, None, None, -1
    r_lo, r_hi = rows.min(), rows.max()
    nozzle, direction, window_edge = r_hi, -1, r_lo
    return col_center, nozzle, window_edge, direction


def otsu_widths(avg, nozzle, direction, z_mm):
    t = threshold_otsu(avg.astype(np.uint8))
    binm = avg > t
    out = []
    for z in z_mm:
        r = int(round(nozzle + direction * z / PIX))
        if not (0 <= r < avg.shape[0]):
            out.append(np.nan)
            continue
        idx = np.where(binm[r])[0]
        out.append((idx.max() - idx.min()) * PIX if len(idx) > 1 else 0.0)
    return np.array(out)


def main():
    with open(os.path.join(ROOT, "Experimental_data.csv")) as f:
        raw = list(csv.reader(f))
    exp_rows = {}
    for row in raw[2:]:
        if not row or not row[0].startswith("Batch"):
            continue
        b, e = int(row[0].split()[1]), int(row[1])
        if (b, e) in NEW_EXPS:
            # width cols at 1,2,4,20mm are indices 7,8,9,10
            exp_rows[(b, e)] = dict(z_mm=[1, 2, 4, 20], w=[float(row[7]), float(row[8]), float(row[9]), float(row[10])])

    records = []
    for (b, e) in sorted(NEW_EXPS):
        exp_dir = os.path.join(ROOT, f"Batch {b}", f"n{e}")
        rec = dict(batch=b, exp=e, folder=f"n{e}")
        avg = load_avg_image(exp_dir)
        if avg is None:
            rec["status"] = "NO IMAGES"
            records.append(rec)
            continue
        col, nozzle, wedge, direction = detect_geometry(avg)
        if nozzle is None:
            rec["status"] = "NO SIGNAL (below MIN_PEAK everywhere)"
            records.append(rec)
            continue
        rec.update(centerline_col=col, nozzle_row=nozzle, window_edge_row=wedge,
                    direction=direction, usable_mm=round(abs(wedge - nozzle) * PIX, 1))
        ref = exp_rows.get((b, e))
        if ref is None:
            rec["status"] = "NOT IN Experimental_data.csv"
        else:
            w_img = otsu_widths(avg, nozzle, direction, ref["z_mm"])
            valid = ~np.isnan(w_img)
            mae = float(np.mean(np.abs(w_img[valid] - np.array(ref["w"])[valid]))) if valid.sum() else np.nan
            rec["mae_mm"] = round(mae, 2)
            rec["ref_widths"] = ref["w"]
            rec["detected_widths"] = [round(x, 2) for x in w_img]
            rec["status"] = "OK" if mae <= 0.5 else "CHECK"
        records.append(rec)

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(OUT, "step3a2_geometry_new.csv"), index=False)
    with pd.option_context("display.width", 160):
        print(df[["batch", "exp", "centerline_col", "nozzle_row", "window_edge_row",
                   "usable_mm", "mae_mm", "status"]].to_string(index=False))
    print(f"\nOK: {(df.status == 'OK').sum()} / {len(df)}")


if __name__ == "__main__":
    main()
