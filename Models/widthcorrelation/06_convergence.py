"""
Step 6: statistical convergence of the fluctuation intensity.

For each experiment, at z = 5 / 10 / 20 mm: compute W'/W from the first N
frames (N = 50..500) and compare with the full-record value. Convergence
metric: relative error vs N, summarized across experiments.

Output: step6_convergence.pdf + console summary.
"""
import glob
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from plot_style import set_style, save_figure
set_style()

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
R2_MIN, FWHM = 0.80, 2.3548
Z_TARGETS_MM = [5.0, 10.0, 20.0]
NS = np.arange(50, 501, 25)

curves = {z: [] for z in Z_TARGETS_MM}
for path in sorted(glob.glob(os.path.join(OUT, "widths", "*.npz"))):
    d = np.load(path)
    sigma, r2, pix = d["sigma"], d["r2"], float(d["pix_mm"])
    z_mm = d["z_px"] * pix
    for zt in Z_TARGETS_MM:
        j = int(np.argmin(np.abs(z_mm - zt)))
        s = sigma[:, j].copy()
        s[~(np.isfinite(r2[:, j]) & (r2[:, j] >= R2_MIN))] = np.nan
        full = np.nanstd(s) / np.nanmean(s)
        if not np.isfinite(full) or full == 0:
            continue
        rel = []
        for N in NS:
            sn = s[:N]
            if np.isfinite(sn).sum() < 20:
                rel.append(np.nan)
                continue
            f = np.nanstd(sn) / np.nanmean(sn)
            rel.append(abs(f - full) / full)
        curves[zt].append(rel)

fig, ax = plt.subplots(figsize=(7, 4.6))
for zt, c in curves.items():
    arr = np.array(c, dtype=float)
    med = np.nanmedian(arr, axis=0)
    p90 = np.nanpercentile(arr, 90, axis=0)
    ax.plot(NS, med * 100, label=f"z={zt:.0f} mm (median)")
    ax.plot(NS, p90 * 100, "--", lw=1, label=f"z={zt:.0f} mm (90th pct)")
    n_ok = NS[np.argmax(med <= 0.10)] if (med <= 0.10).any() else None
    print(f"z={zt:.0f} mm: median error <10% from N={n_ok}; "
          f"at N=250: median {med[NS==250][0]*100:.1f}%, 90th {p90[NS==250][0]*100:.1f}%")
ax.axhline(10, color="gray", lw=0.5)
ax.set_xlabel("number of frames N")
ax.set_ylabel("relative error of W'/W vs full record [$\\%$]")  # bare % = LaTeX comment
ax.set_title("Convergence of fluctuation intensity (30 experiments)")
ax.legend()
fig.tight_layout()
save_figure(fig, os.path.join(OUT, "step6_convergence.pdf"))
print("saved step6_convergence.pdf")
