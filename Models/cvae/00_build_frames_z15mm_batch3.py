"""
cvae step 0 (Batch 3): crop the 16 kept Batch 3 experiments to the SAME
15mm(z) x 15mm(x) -> 128x128 window used by 00_build_frames_all.py for the
original 42 (n39/n57/n59 excluded from the dataset entirely -- see
../widthcorrelation/03a3_geometry_detection_batch3.py's BATCH3_EXPS comment
-- and n47/n48 excluded separately by that same file's geometry-detection
CHECK status).

Writes into the SAME frames_z15mm/ folder 00_build_frames_all.py uses
(tagged b3_n{exp}.npy, same convention) -- this is the directory
02_train_conditional_vae_embed.py actually reads (it auto-discovers
experiments by scanning frames_z15mm/, so no training-script changes are
needed once these files exist).

NOTE: an earlier 25mm crop convention was retired once it was established
that z>15mm is unreliable (chamber air circulation); this file is the one
that actually feeds the CVAE.

Geometry source: ../widthcorrelation/output/step3a3_geometry_batch3.csv

Usage: python3 00_build_frames_z15mm_batch3.py [--seconds N] [--preview]
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

PIX = 0.05606
CROP_Z_MM = 15.0
CROP_X_MM = 7.5
OUT_SIZE = 128

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.join(os.path.dirname(HERE), "widthcorrelation")  # Models/cvae -> Models -> widthcorrelation
ROOT = os.path.dirname(os.path.dirname(HERE))  # Models/cvae -> Models -> repo root
OUT = os.path.join(HERE, "frames_z15mm")
os.makedirs(OUT, exist_ok=True)


def list_frames(exp_dir):
    fs = [f for f in glob.glob(os.path.join(exp_dir, "**", "*.tif"), recursive=True)
          if "avg_image" not in os.path.basename(f)]
    return sorted(fs)


def crop_box(nozzle_row, centerline_col):
    z_px = int(round(CROP_Z_MM / PIX))
    x_px = int(round(CROP_X_MM / PIX))
    top = nozzle_row - z_px
    bottom = nozzle_row
    left = centerline_col - x_px
    right = centerline_col + x_px
    return top, bottom, left, right


def process_experiment(row):
    tag = f"b{row.batch}_n{row.exp}"
    path = os.path.join(OUT, tag + ".npy")
    if os.path.exists(path):
        return "skip"
    exp_dir = os.path.join(ROOT, f"Batch {row.batch}", row.folder)
    frames = list_frames(exp_dir)
    if not frames:
        return "no frames"
    top, bottom, left, right = crop_box(int(row.nozzle_row), int(row.centerline_col))
    H, W = 1920, 768
    imgs = np.zeros((len(frames), OUT_SIZE, OUT_SIZE), dtype=np.uint8)
    for i, f in enumerate(frames):
        im = np.asarray(Image.open(f), dtype=np.float32)
        c = np.zeros((bottom - top, right - left), dtype=np.float32)
        src_t, src_b = max(top, 0), min(bottom, H)
        src_l, src_r = max(left, 0), min(right, W)
        dst_t = src_t - top
        dst_l = src_l - left
        c[dst_t:dst_t + (src_b - src_t), dst_l:dst_l + (src_r - src_l)] = \
            im[src_t:src_b, src_l:src_r]
        c = np.clip(c, 0, 255).astype(np.uint8)
        pil = Image.fromarray(c).resize((OUT_SIZE, OUT_SIZE), Image.BILINEAR)
        imgs[i] = np.asarray(pil)
    np.save(path, imgs)
    return f"done ({len(frames)} frames)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=500)
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()

    geo = pd.read_csv(os.path.join(ANALYSIS, "output", "step3a3_geometry_batch3.csv"))
    geo = geo[geo.status == "OK"]
    print(f"{len(geo)} Batch 3 experiments to process (n39/n57/n59 excluded from the "
          f"dataset, n47/n48 excluded by geometry-detection CHECK status)")

    if args.preview:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import sys as _sys, os as _os
        _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
        from plot_style import set_style, save_figure
        set_style()
        fig, axes = plt.subplots(2, len(geo), figsize=(3 * len(geo), 6))
        for i, row in enumerate(geo.itertuples()):
            exp_dir = os.path.join(ROOT, f"Batch {row.batch}", row.folder)
            frames = list_frames(exp_dir)
            top, bottom, left, right = crop_box(int(row.nozzle_row), int(row.centerline_col))
            im = np.asarray(Image.open(frames[len(frames) // 2]), dtype=np.float32)
            axes[0, i].imshow(im, cmap="gray", vmax=im.max() * 0.8)
            axes[0, i].add_patch(plt.Rectangle((left, top), right - left, bottom - top,
                                                fill=False, edgecolor="red", lw=1.5))
            axes[0, i].set_title(f"b{row.batch}_n{row.exp}")
            crop = im[max(top, 0):bottom, max(left, 0):right]
            axes[1, i].imshow(crop, cmap="gray", vmax=im.max() * 0.8)
            for ax in axes[:, i]:
                ax.axis("off")
        fig.tight_layout()
        save_figure(fig, os.path.join(HERE, "preview_crop_z15mm_batch3.pdf"))
        print("saved preview_crop_z15mm_batch3.pdf")
        return

    t0 = time.time()
    for row in geo.itertuples():
        if time.time() - t0 > args.seconds:
            print("time budget reached -- rerun to resume")
            sys.exit(0)
        r = process_experiment(row)
        if r != "skip":
            print(f"b{row.batch}_n{row.exp}: {r}  [{time.time()-t0:.0f}s]")
    print("ALL DONE")


if __name__ == "__main__":
    main()
