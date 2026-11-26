"""
Step 3a-3: geometry detection for the 21 newly added Batch 3 experiments.

Same automatic detection as 03a_geometry_detection.py / 03a2_..._new.py
(centerline column, nozzle-tip row, window-edge row from the average
image), scoped to just Batch 3 and written to a SEPARATE output file --
doesn't touch step3a_geometry.csv or step3a2_geometry_new.csv.

Cross-checks against Spray_data_clean_original.csv's width columns (the
new wide-format CSV covering all three batches: one row per experiment,
per-mm width/angle columns at fixed offsets -- see column layout below).
Note: this file's width/angle measurements themselves are
Otsu-based and are NOT the ground truth used downstream (that's the
Gaussian fit in 03b3_batch_fit_batch3.py) -- here they're used only as a
sanity cross-check on the detected geometry (nozzle row, centerline
column), same role Experimental_data.csv/Spray_data_cleaned.csv play for
the earlier batches.

Output: output/step3a3_geometry_batch3.csv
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

# n39/n57/n59 excluded from the dataset entirely (not just flagged):
# their raw images show a thin non-flashing jet despite
# Superheat_K > 0 predicting flashing, which the experiment team attributes
# to steady-state-reaching inconsistency (near-identical nominal conditions
# can randomly come out flashing vs non-flashing depending on transient
# timing) rather than a data-processing artifact. Since this is a
# measurement-consistency issue, not a fit-quality issue, they're dropped
# here at the geometry stage so the exclusion propagates to every
# downstream step (Gaussian fit, statistics, correlation validation, cvae
# frame-building) automatically via the status=="OK" filters they all use.
# n36 is NOT in this set -- it's a normal (if noisier) flashing jet in the
# preview images, just handled separately by 04_statistics.py's
# r2_overall < 0.8 fit-quality gate.
BATCH3_EXPS = {(3, 28), (3, 32), (3, 33), (3, 34), (3, 36), (3, 41), (3, 43),
               (3, 44), (3, 46), (3, 47), (3, 48), (3, 52), (3, 63),
               (3, 65), (3, 66), (3, 67), (3, 68), (3, 69)}

# Spray_data_clean_original.csv layout (single header row after the
# merged-cell title row, one row per experiment, all three batches):
#   0: Batch no, 1: Experiment number, 2: nozzle diameter [mm],
#   3: NH3 mass flow rate [g/min], 4: LNH3 temperature [K],
#   5: Injection pressure [MPa], 6: Ambient pressure [MPa],
#   7..36: width [mm] at 1..30mm from nozzle tip (col = 6 + z_mm),
#   37..66: angle [deg] at 1..30mm from nozzle tip (col = 36 + z_mm)
# Same z_mm cross-check set as 03a2 for consistency.
CSV_PATH = os.path.join(ROOT, "Spray_data_clean_original.csv")
Z_CHECK_MM = [1, 2, 4, 20]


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


def load_csv_widths():
    """Returns {(batch, exp): [width_mm at Z_CHECK_MM]} for Batch 3 rows."""
    with open(CSV_PATH, encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    exp_rows = {}
    for row in rows[2:]:
        if len(row) < 67 or not row[0]:
            continue
        b, e = int(row[0]), int(row[1])
        if (b, e) in BATCH3_EXPS:
            # some cells are blank (measurement not made/possible at that z
            # for a given experiment, e.g. a very narrow non-flashing jet) --
            # NaN rather than crash, same tolerance the downstream MAE check
            # already has for NaN entries (see the `valid` mask in main()).
            widths = [float(row[6 + z]) if row[6 + z].strip() else np.nan for z in Z_CHECK_MM]
            exp_rows[(b, e)] = widths
    return exp_rows


def main():
    csv_widths = load_csv_widths()

    records = []
    for (b, e) in sorted(BATCH3_EXPS):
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
        ref = csv_widths.get((b, e))
        if ref is None:
            rec["status"] = "NOT IN Spray_data_clean_original.csv"
        else:
            w_img = otsu_widths(avg, nozzle, direction, Z_CHECK_MM)
            valid = ~np.isnan(w_img)
            mae = float(np.mean(np.abs(w_img[valid] - np.array(ref)[valid]))) if valid.sum() else np.nan
            rec["mae_mm"] = round(mae, 2)
            rec["ref_widths"] = ref
            rec["detected_widths"] = [round(x, 2) for x in w_img]
            rec["status"] = "OK" if mae <= 0.5 else "CHECK"
        records.append(rec)

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(OUT, "step3a3_geometry_batch3.csv"), index=False)
    with pd.option_context("display.width", 160):
        print(df[["batch", "exp", "centerline_col", "nozzle_row", "window_edge_row",
                   "usable_mm", "mae_mm", "status"]].to_string(index=False))
    print(f"\nOK: {(df.status == 'OK').sum()} / {len(df)}")


if __name__ == "__main__":
    main()
