"""
Step 4: statistics from the per-frame Gaussian width database (output/widths/*.npz).

Per experiment and per z:
  W_mean   = 2.3548 * mean(sigma)   [FWHM, mm]   over frames with r2 >= R2_MIN
  W_std    = 2.3548 * std(sigma)                 (frame-to-frame fluctuation)
  fluct    = W_std / W_mean                      (fluctuation intensity)
  r2_mean, valid_frac                            (quality)

Outputs:
  output/step4_width_stats.csv      long format: batch, exp, z_mm, stats
  output/step4_quality_table.csv    one row per experiment (for review)
  output/step4_mean_profiles.pdf    all mean W(z) curves
  output/step4_fluctuation.pdf      fluctuation intensity vs z
  output/step4_quality.pdf          mean R2 vs z per experiment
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
Z_MAX_MM = 15.0          # analysis window. Was 25.0 (user decision, 2026-08-04);
                          # reduced 2026-09-16 so the width correlation is fitted and
                          # validated on the SAME window the frame pipeline uses
                          # (the data-quality analysis: beyond 15 mm, circulating air in the
                          # chamber disperses the spray). At 25 mm, 41% of the rows
                          # entering 09_probabilistic_model.py came from a region the
                          # project had already declared untrustworthy. Set back to
                          # 25.0 to reproduce the earlier results.
                          # NOTE this constant governs three things at once: which
                          # rows are kept, the r2_overall experiment gate, and
                          # z_max_usable -- so changing it can change WHICH
                          # experiments pass, not just how many rows each has.
W_MAX_MM = 34.0          # physical validity: FWHM must fit in ~0.8x window
HERE = os.path.dirname(os.path.abspath(__file__))
WID = os.path.join(HERE, "output", "widths")
OUT = os.path.join(HERE, "output")

records, quality = [], []
for path in sorted(glob.glob(os.path.join(WID, "*.npz"))):
    m = re.match(r"b(\d+)_n(\d+)", os.path.basename(path))
    batch, exp = int(m.group(1)), int(m.group(2))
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
    keep = (n_ok >= 30) & (z_mm <= Z_MAX_MM)   # >=30 usable frames, near field only
    for j in np.nonzero(keep)[0]:
        records.append(dict(batch=batch, exp=exp, z_mm=round(float(z_mm[j]), 3),
                            W_mean=w_mean[j], W_std=w_std[j],
                            fluct=w_std[j] / w_mean[j] if w_mean[j] > 0 else np.nan,
                            valid_frac=valid_frac[j], r2_mean=r2_mean[j],
                            n_frames=int(n_ok[j])))
    zmask = z_mm <= Z_MAX_MM     # quality metrics over the retained z-range only
    quality.append(dict(batch=batch, exp=exp, n_frames=sigma.shape[0],
                        overall_valid=float(np.round(ok[:, zmask].mean(), 3)),
                        r2_overall=float(np.round(np.nanmean(r2[:, zmask]), 3)),
                        z_max_usable=float(np.round(z_mm[keep].max() if keep.any() else 0, 1))))

df = pd.DataFrame(records)
qf = pd.DataFrame(quality).sort_values(["batch", "exp"])

# experiment-level quality gate: an experiment whose OVERALL Gaussian-fit R^2
# (across all kept frames/z) is below R2_MIN doesn't just have noisy frames --
# the transverse profile itself doesn't look like a Gaussian there, which is
# a different, worse failure mode than the per-frame r2>=R2_MIN filter above
# already handles (that one drops individual bad frames; this drops whole
# experiments where even the average fit is poor). qf keeps every experiment
# (with a `kept` flag) for visibility; df/step4_width_stats.csv -- what every
# downstream step actually reads -- only gets the ones that pass.
qf["kept"] = qf.r2_overall >= R2_MIN
dropped = qf[~qf.kept]
if len(dropped):
    print(f"dropping {len(dropped)} experiment(s) with overall r2 < {R2_MIN} "
          f"from step4_width_stats.csv (still listed in step4_quality_table.csv):")
    print(dropped[["batch", "exp", "r2_overall"]].to_string(index=False))
df = df.merge(qf[["batch", "exp", "kept"]], on=["batch", "exp"])
df = df[df.kept].drop(columns="kept")

df.to_csv(os.path.join(OUT, "step4_width_stats.csv"), index=False)
qf.to_csv(os.path.join(OUT, "step4_quality_table.csv"), index=False)
print(qf.to_string(index=False))

# ---- figures ----
# color per batch, not hardcoded to two -- extend BATCH_COLORS if a Batch 4
# ever shows up (falls back to a repeating tab10 cycle so it never crashes,
# just reuses a color rather than looking wrong)
BATCH_COLORS = {1: "tab:blue", 2: "tab:red", 3: "tab:green"}
_TAB10 = plt.get_cmap("tab10").colors


def batch_color(b):
    return BATCH_COLORS.get(b, _TAB10[b % len(_TAB10)])


def per_exp(ax, ycol, ylabel):
    for (b, e), g in df.groupby(["batch", "exp"]):
        g = g.sort_values("z_mm")
        ax.plot(g.z_mm, g[ycol], lw=1, color=batch_color(b), alpha=0.7)
    ax.set_xlabel("z from visible tip [mm]")
    ax.set_ylabel(ylabel)
    for b in sorted(df.batch.unique()):
        ax.plot([], [], color=batch_color(b), label=f"Batch {b}")
    ax.legend()

for ycol, ylabel, fname in [
    ("W_mean", "mean W_FWHM [mm]", "step4_mean_profiles.pdf"),
    ("fluct", "fluctuation intensity W'/W [-]", "step4_fluctuation.pdf"),
    ("r2_mean", "mean fit R2 [-]", "step4_quality.pdf"),
]:
    fig, ax = plt.subplots(figsize=(8, 5))
    per_exp(ax, ycol, ylabel)
    ax.set_title(f"{ylabel} — all experiments")
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, fname))
print("figures saved")
