"""
Step 10: draw the fitted spray boundary back onto the raw frames.

Everything upstream reports the width as a curve -- W(z) profiles, collapse
plots, parity plots -- and never shows the boundary sitting on an actual
spray. This closes that gap, which is the first thing a reader asks for
before believing any of the numbers.

For each selected experiment, one representative frame is drawn with:
  - mu(z), the fitted centreline, over the frames that passed the R^2 gate
  - the +/- FWHM/2 envelope from the same gated mean (this is exactly the
    W_mean that step4_width_stats.csv reports, so the picture and the table
    cannot disagree)
  - a band at +/- 1 std of the frame-to-frame FWHM, i.e. the fluctuation
    W_std that feeds the probabilistic model's aleatoric term
  - any row whose mean R^2 fell below R2_MIN drawn in red from the UNGATED
    mean, so a reader can see where the Gaussian assumption stops holding
    rather than finding an unexplained hole in the line

Rows where no frame produced a fit at all are left blank -- there is no
width to draw. On the thinnest non-flashing jets that happens for short
stretches, and it is the same optical-resolution limit that leaves n68/n69
without usable ground truth.

Reads:  output/widths/b{batch}_n{exp}.npz  (from 03b*_batch_fit*.py)
        ../../Batch {batch}/n{exp}/Processed Images/*.tif
Writes: output/step10_boundary_overlay.pdf

Usage: python 10_boundary_overlay.py
       python 10_boundary_overlay.py --cases 1:45 1:61 1:70 --frame 180
"""
import argparse
import glob
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from plot_style import set_style, save_figure
set_style()

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
ROOT = os.path.dirname(os.path.dirname(HERE))

FWHM = 2.3548
R2_MIN = 0.80            # same gate as 04_statistics.py -- keep them in step
Z_MAX_MM = 15.0          # the analysis window used everywhere downstream
HALF_W_MM = 7.0          # transverse half-width of the crop

# (batch, exp, label, transverse half-range in mm). The default trio spans
# the whole regime range: a wide flashing cone, a narrower flashing jet, and
# a non-flashing liquid line, which needs its own scale to be visible at all.
DEFAULT_CASES = [
    (1, 45, "d = 0.2 mm,  Ja = 57\nflashing cone", HALF_W_MM),
    (1, 61, "d = 0.3 mm,  Ja = 69\nflashing", HALF_W_MM),
    (1, 70, "d = 0.4 mm,  Ja = 37\nnon-flashing jet", 1.5),
]


def frame_path(batch, exp, index):
    """The index-th frame of an experiment, in sorted order."""
    pat = os.path.join(ROOT, f"Batch {batch}", f"n{exp}", "Processed Images", "*.tif")
    files = sorted(glob.glob(pat))
    if not files:
        raise SystemExit(f"no frames found under {pat}")
    return files[min(index, len(files) - 1)]


def load_case(batch, exp, frame_index):
    npz = os.path.join(OUT, "widths", f"b{batch}_n{exp}.npz")
    if not os.path.exists(npz):
        raise SystemExit(f"missing {npz} -- run 03b*_batch_fit*.py first")
    d = np.load(npz)
    im = np.asarray(Image.open(frame_path(batch, exp, frame_index))).astype(float)

    pix = float(d["pix_mm"])
    sigma, mu, r2 = d["sigma"], d["mu"], d["r2"]

    fin = np.isfinite(sigma)
    ok = fin & np.isfinite(r2) & (r2 >= R2_MIN)
    with warnings.catch_warnings():
        # all-NaN columns are expected wherever no frame yielded a fit
        warnings.simplefilter("ignore", RuntimeWarning)
        gated = np.where(ok, FWHM * sigma * pix, np.nan)
        w_mean, w_std = np.nanmean(gated, axis=0), np.nanstd(gated, axis=0)
        mu_mean = np.nanmean(np.where(ok, mu, np.nan), axis=0)
        w_all = np.nanmean(np.where(fin, FWHM * sigma * pix, np.nan), axis=0)
        mu_all = np.nanmean(np.where(fin, mu, np.nan), axis=0)
        r2_mean = np.nanmean(np.where(np.isfinite(r2), r2, np.nan), axis=0)

    return dict(im=im, pix=pix, nozzle=int(d["nozzle_row"]),
                col=int(d["centerline_col"]), z_mm=d["z_px"] * pix,
                w_mean=w_mean, w_std=w_std, mu_mean=mu_mean,
                w_all=w_all, mu_all=mu_all, r2_mean=r2_mean)


def draw(ax, c, title, xlim):
    # mm are mm in both directions at full scale, so the cone angle is not
    # misread off the figure; the zoomed thin-jet panel has to stretch
    asp = "equal" if abs(xlim - HALF_W_MM) < 1e-6 else "auto"
    pix, nozzle = c["pix"], c["nozzle"]
    half, rows = int(HALF_W_MM / pix), int(Z_MAX_MM / pix)
    col0 = max(0, c["col"] - half)
    col1 = min(c["im"].shape[1], c["col"] + half)
    # direction = -1 throughout this dataset: z increases upward in the image
    sub = c["im"][nozzle - rows:nozzle, col0:col1]

    ax.imshow(sub, cmap="gray", aspect=asp, vmax=np.percentile(sub, 99.5),
              extent=[(col0 - c["col"]) * pix, (col1 - c["col"]) * pix, 0, Z_MAX_MM])

    keep = c["z_mm"] <= Z_MAX_MM
    z = c["z_mm"][keep]
    x0 = (c["mu_mean"][keep] - c["col"]) * pix
    xa = (c["mu_all"][keep] - c["col"]) * pix
    hw, ha, sd = (0.5 * c["w_mean"][keep], 0.5 * c["w_all"][keep],
                  0.5 * c["w_std"][keep])
    good = np.nan_to_num(c["r2_mean"][keep], nan=0.0) >= R2_MIN

    for sgn in (+1, -1):
        ax.fill_betweenx(z, x0 + sgn * (hw - sd), x0 + sgn * (hw + sd),
                         color="#F5A623", alpha=0.30, lw=0)
        ax.plot(np.where(good, x0 + sgn * hw, np.nan), z, color="#F5A623", lw=1.8)
        ax.plot(np.where(~good, xa + sgn * ha, np.nan), z, color="#D0021B",
                lw=1.8, ls=(0, (2, 1.4)))
    ax.plot(x0, z, color="#4A90D9", lw=1.0, ls="--")

    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(0, Z_MAX_MM)
    ax.set_xlabel("x from centreline [mm]", fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=None,
                    help="batch:exp pairs, e.g. 1:45 1:61 1:70")
    ap.add_argument("--frame", type=int, default=180,
                    help="which frame (sorted index) to draw the overlay on")
    args = ap.parse_args()

    if args.cases:
        cases = []
        for tok in args.cases:
            b, e = (int(v) for v in tok.split(":"))
            cases.append((b, e, f"b{b} n{e}", HALF_W_MM))
    else:
        cases = DEFAULT_CASES

    fig, axes = plt.subplots(1, len(cases), figsize=(3.5 * len(cases), 5.0))
    axes = np.atleast_1d(axes)
    for ax, (b, e, label, xlim) in zip(axes, cases):
        title = label if xlim == HALF_W_MM else (
            label + f"\n(note the $\\pm${xlim:g} mm scale)")
        draw(ax, load_case(b, e, args.frame), title, xlim)
    axes[0].set_ylabel("z from nozzle [mm]", fontsize=9)

    handles = [plt.Line2D([], [], color="#F5A623", lw=1.8),
               plt.Line2D([], [], color="#D0021B", lw=1.8, ls=(0, (2, 1.4))),
               plt.Rectangle((0, 0), 1, 1, color="#F5A623", alpha=0.30),
               plt.Line2D([], [], color="#4A90D9", lw=1.0, ls="--")]
    labels = ["fitted boundary, $\\pm$FWHM/2", "$R^2 < 0.80$: fit not trusted",
              "frame-to-frame $\\pm 1\\sigma$", "fitted centreline $\\mu(z)$"]
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "step10_boundary_overlay.pdf")
    save_figure(fig, path)
    print(f"wrote {os.path.basename(path)}")


if __name__ == "__main__":
    main()
