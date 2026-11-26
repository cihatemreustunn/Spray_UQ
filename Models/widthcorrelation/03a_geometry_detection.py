"""
Step 3a: per-experiment geometry detection + validation against CSV.

For every experiment folder (Batch 1/n*, Batch 2/n*):
  1. load avg_image_nc.tif
  2. detect: centerline column, nozzle-tip row (narrow end of signal region),
     window-edge row (last usable row before lens mask / signal loss)
  3. replicate the MATLAB width method (Otsu on avg image, full extent) at
     z = 1..30 mm from the detected nozzle row
  4. compare with the experiment's row in Spray_data_cleaned.csv -> MAE [mm]

Output: output/step3a_geometry.csv + console table for review.
MAE <= ~0.5 mm  -> geometry confirmed.  Larger -> flag for manual inspection.
"""
import glob
import os

import numpy as np
import pandas as pd
from PIL import Image
from skimage.filters import threshold_otsu

PIX = 0.05606          # mm per pixel (verified in Step 2)
MIN_PEAK = 15.0
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # Models/widthcorrelation -> Models -> repo root
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)


def load_avg_image(exp_dir):
    hits = glob.glob(os.path.join(exp_dir, "**", "avg_image_nc.tif"), recursive=True)
    if hits:
        return np.asarray(Image.open(hits[0]), dtype=float)
    # no stored average: compute from frames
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
    """Return (centerline_col, nozzle_row, window_edge_row, direction)."""
    col_center = int(np.argmax(avg.sum(axis=0)))
    rows = np.where(avg.max(axis=1) > MIN_PEAK)[0]
    r_lo, r_hi = rows.min(), rows.max()

    # Rig geometry: injector is always at the bottom of the frame, spray goes up.
    # (The narrow-end heuristic fails for strongly flashing sprays that enter the
    # window already wide.)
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
    csv = pd.read_csv(os.path.join(ROOT, "Spray_data_cleaned.csv"), header=1)
    csv.columns.values[0] = "batch"
    csv.columns.values[1] = "exp"
    z_mm = np.arange(1, 31)

    records = []
    for batch_no, batch_dir in [(1, "Batch 1"), (2, "Batch 2")]:
        for exp_dir in sorted(glob.glob(os.path.join(ROOT, batch_dir, "n*"))):
            exp_no = int(os.path.basename(exp_dir)[1:])
            rec = dict(batch=batch_no, exp=exp_no, folder=os.path.basename(exp_dir))
            avg = load_avg_image(exp_dir)
            if avg is None:
                rec["status"] = "NO IMAGES"
                records.append(rec)
                continue
            col, nozzle, wedge, direction = detect_geometry(avg)
            rec.update(centerline_col=col, nozzle_row=nozzle,
                       window_edge_row=wedge, direction=direction,
                       usable_mm=round(abs(wedge - nozzle) * PIX, 1))
            m = csv[(csv["batch"].astype(str) == str(batch_no))
                    & (csv["exp"].astype(str) == str(exp_no))]
            if len(m) == 0:
                rec["status"] = "NOT IN CSV"
            else:
                w_csv = m.iloc[0, 7:37].astype(float).values
                w_img = otsu_widths(avg, nozzle, direction, z_mm)
                valid = ~np.isnan(w_img) & (w_img > 0) & ~np.isnan(w_csv)
                if valid.sum() < 5:
                    rec["status"] = "TOO FEW VALID Z"
                else:
                    mae = float(np.mean(np.abs(w_img[valid] - w_csv[valid])))
                    rec["mae_mm"] = round(mae, 2)
                    rec["n_valid_z"] = int(valid.sum())
                    rec["status"] = "OK" if mae <= 0.5 else "CHECK"
            records.append(rec)

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(OUT, "step3a_geometry.csv"), index=False)
    with pd.option_context("display.width", 150):
        print(df.to_string(index=False))
    print(f"\nOK: {(df.status=='OK').sum()} / {len(df)}")


if __name__ == "__main__":
    main()
