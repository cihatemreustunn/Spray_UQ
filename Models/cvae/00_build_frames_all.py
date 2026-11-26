"""
cvae step 0 (rebuild): crop ALL 42 experiments (30 original flashing
+ 12 new d=0.4mm, n132 excluded) to a SHARED 15mm(z) x 15mm(x) -> 128x128
window, replacing the previous 25mm crop.

Only the first 15mm from the nozzle tip is reliable --
beyond that, circulating air in the test chamber disperses the spray, so
z>15mm data is not trustworthy for either the width correlation or the VAE.
This is a real change from the original width-analysis work (which used
z<=25mm), applied here across the whole combined dataset.

Writes to frames_z15mm/ (a fresh folder -- the old frames/ directory can't
be deleted by the sandbox due to a mount-level restriction, so this avoids
any risk of mixing 15mm and 25mm crops under the same filenames).

Geometry sources: ../output/step3a_geometry.csv (original 30) and
../output/step3a2_geometry_new.csv (new 13, minus n132).

Usage: python3 00_build_frames_all.py [--seconds N] [--preview]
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
CROP_Z_MM = 15.0     # was 25.0 -- z>15mm unreliable (chamber air circulation disperses the spray)
CROP_X_MM = 7.5       # kept at CROP_Z_MM/2, same isotropic-pixel-scale convention as before
OUT_SIZE = 128

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.join(os.path.dirname(HERE), "widthcorrelation")  # Models/cvae -> Models -> widthcorrelation
ROOT = os.path.dirname(os.path.dirname(HERE))  # Models/cvae -> Models -> repo root
OUT = os.path.join(HERE, "frames_z15mm")
os.makedirs(OUT, exist_ok=True)

EXCLUDE = {(2, 132)}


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


def process_experiment(batch, exp, folder, nozzle_row, centerline_col):
    tag = f"b{batch}_n{exp}"
    path = os.path.join(OUT, tag + ".npy")
    if os.path.exists(path):
        return "skip"
    exp_dir = os.path.join(ROOT, f"Batch {batch}", folder)
    frames = list_frames(exp_dir)
    if not frames:
        return "no frames"
    top, bottom, left, right = crop_box(int(nozzle_row), int(centerline_col))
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

    geo1 = pd.read_csv(os.path.join(ANALYSIS, "output", "step3a_geometry.csv"))
    geo1 = geo1[geo1.status == "OK"][["batch", "exp", "folder", "nozzle_row", "centerline_col"]]
    geo2 = pd.read_csv(os.path.join(ANALYSIS, "output", "step3a2_geometry_new.csv"))
    geo2 = geo2[geo2.status == "OK"][["batch", "exp", "folder", "nozzle_row", "centerline_col"]]
    geo = pd.concat([geo1, geo2], ignore_index=True)
    geo = geo[~geo.apply(lambda r: (int(r.batch), int(r.exp)) in EXCLUDE, axis=1)]
    print(f"{len(geo)} experiments to process ({len(geo1)} original + {len(geo2)} new, n132 excluded)")

    if args.preview:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import sys as _sys, os as _os
        _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
        from plot_style import set_style, save_figure
        set_style()
        rows_to_show = [geo.iloc[0], geo.iloc[len(geo1)]]  # one original, one new
        fig, axes = plt.subplots(2, 2, figsize=(6, 8))
        for i, row in enumerate(rows_to_show):
            exp_dir = os.path.join(ROOT, f"Batch {row.batch}", row.folder)
            frames = list_frames(exp_dir)
            top, bottom, left, right = crop_box(int(row.nozzle_row), int(row.centerline_col))
            im = np.asarray(Image.open(frames[len(frames) // 2]), dtype=np.float32)
            axes[0, i].imshow(im, cmap="gray", vmax=im.max() * 0.8)
            axes[0, i].add_patch(plt.Rectangle((left, top), right - left, bottom - top,
                                                fill=False, edgecolor="red", lw=1.5))
            axes[0, i].set_title(f"b{row.batch}_n{row.exp}: crop box")
            crop = im[max(top, 0):bottom, max(left, 0):right]
            axes[1, i].imshow(crop, cmap="gray", vmax=im.max() * 0.8)
            axes[1, i].set_title(f"cropped ({crop.shape[1]}x{crop.shape[0]}px -> {OUT_SIZE}x{OUT_SIZE})")
            for ax in axes[:, i]:
                ax.axis("off")
        fig.tight_layout()
        save_figure(fig, os.path.join(HERE, "preview_crop_15mm.pdf"))
        print("saved preview_crop_15mm.pdf")
        return

    t0 = time.time()
    for row in geo.itertuples():
        if time.time() - t0 > args.seconds:
            print("time budget reached -- rerun to resume")
            sys.exit(0)
        r = process_experiment(row.batch, row.exp, row.folder, row.nozzle_row, row.centerline_col)
        if r != "skip":
            print(f"b{row.batch}_n{row.exp}: {r}  [{time.time()-t0:.0f}s]")
    print("ALL DONE")


if __name__ == "__main__":
    main()
