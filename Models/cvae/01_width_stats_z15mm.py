"""
cvae step 1: aggregate the validated Gaussian-fit width database
(../output/widths/*.npz -- both original 30, from your earlier run, and the
new 12, from 03b2_batch_fit_new.py) into per-experiment W_FWHM(z) curves,
restricted to z<=15mm (chamber air circulation makes z>15mm unreliable).

Same method/convention as ../04_statistics.py (W_mean = 2.3548*mean(sigma)*pix,
R2_MIN=0.80 quality gate), just: Z_MAX_MM=15 instead of 25, and covers all 42
experiments (n132 has no npz, so it's naturally absent) instead of just the
original 30. This is the GOLD-STANDARD width reference used to validate the
VAE -- replaces the crude half-max-on-downsampled-image check.

Outputs (cvae/output/):
  step01_width_stats_z15mm.csv   long format: batch, exp, z_mm, W_mean, ...
  step01_quality_table.csv
  step01_mean_profiles.pdf       colored by regime (flashing/non-flashing), not batch
"""
import glob
import os
import re

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from plot_style import set_style, save_figure
set_style()

R2_MIN = 0.80
FWHM = 2.3548
Z_MAX_MM = 15.0
W_MAX_MM = 34.0

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.join(os.path.dirname(HERE), "widthcorrelation")  # Models/cvae -> Models -> widthcorrelation
WID = os.path.join(ANALYSIS, "output", "widths")
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)

nd = pd.read_csv(os.path.join(OUT, "nondim_full.csv")).set_index(["batch", "exp"])

records, quality = [], []
for path in sorted(glob.glob(os.path.join(WID, "*.npz"))):
    m = re.match(r"b(\d+)_n(\d+)", os.path.basename(path))
    batch, exp = int(m.group(1)), int(m.group(2))
    if (batch, exp) not in nd.index:
        continue  # not part of the 42 (e.g. n132, or any other excluded exp)
    d = np.load(path)
    sigma, r2 = d["sigma"], d["r2"]
    pix = float(d["pix_mm"])
    z_mm = d["z_px"] * pix
    ok = (np.isfinite(sigma) & np.isfinite(r2) & (r2 >= R2_MIN)
          & (FWHM * sigma * pix < W_MAX_MM))
    sig = np.where(ok, sigma, np.nan)
    n_ok = ok.sum(axis=0)
    with np.errstate(invalid="ignore"):
        w_mean = FWHM * np.nanmean(sig, axis=0) * pix
        w_std = FWHM * np.nanstd(sig, axis=0) * pix
    valid_frac = n_ok / sigma.shape[0]
    r2_mean = np.nanmean(np.where(np.isfinite(r2), r2, np.nan), axis=0)
    keep = (n_ok >= 30) & (z_mm <= Z_MAX_MM)
    regime = "flashing" if nd.loc[(batch, exp)].excluded == 0 else "non-flashing"
    for j in np.nonzero(keep)[0]:
        records.append(dict(batch=batch, exp=exp, regime=regime,
                             z_mm=round(float(z_mm[j]), 3),
                             W_mean=w_mean[j], W_std=w_std[j],
                             fluct=w_std[j] / w_mean[j] if w_mean[j] > 0 else np.nan,
                             valid_frac=valid_frac[j], r2_mean=r2_mean[j],
                             n_frames=int(n_ok[j])))
    zmask = z_mm <= Z_MAX_MM
    quality.append(dict(batch=batch, exp=exp, regime=regime, n_frames=sigma.shape[0],
                         overall_valid=float(np.round(ok[:, zmask].mean(), 3)) if zmask.any() else 0.0,
                         r2_overall=float(np.round(np.nanmean(r2[:, zmask]), 3)) if zmask.any() else np.nan,
                         z_max_usable=float(np.round(z_mm[keep].max() if keep.any() else 0, 1))))

df = pd.DataFrame(records)
qf = pd.DataFrame(quality).sort_values(["batch", "exp"])
df.to_csv(os.path.join(OUT, "step01_width_stats_z15mm.csv"), index=False)
qf.to_csv(os.path.join(OUT, "step01_quality_table.csv"), index=False)
print(qf.to_string(index=False))
print(f"\n{df[['batch','exp']].drop_duplicates().shape[0]} experiments with usable z<=15mm data "
      f"(of {len(nd)} in nondim_full.csv)")
missing = set(nd.index) - set(zip(df.batch, df.exp))
if missing:
    print(f"NO z<=15mm data at all for: {sorted(missing)}  <- check these")

fig, ax = plt.subplots(figsize=(8, 5))
for (b, e), g in df.groupby(["batch", "exp"]):
    g = g.sort_values("z_mm")
    c = "tab:red" if g.regime.iloc[0] == "flashing" else "tab:blue"
    ax.plot(g.z_mm, g.W_mean, lw=1, color=c, alpha=0.6)
ax.plot([], [], color="tab:red", label="flashing")
ax.plot([], [], color="tab:blue", label="non-flashing")
ax.set_xlabel("z from visible tip [mm]")
ax.set_ylabel("mean W_FWHM [mm]")
ax.set_title("Gaussian-fit width profiles, z<=15mm, all 42 experiments")
ax.legend()
fig.tight_layout()
save_figure(fig, os.path.join(OUT, "step01_mean_profiles.pdf"))
print("saved step01_mean_profiles.pdf")
