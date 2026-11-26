"""
Step 5c: verification of the velocity-independence finding.

1. Collapse plot: W/d vs z/d for all 30 experiments, colored by ln(We).
   If curves collapse irrespective of color -> width is We-independent.
2. Per-diameter power-law fit W/d = C (z/d)^a; residuals vs ln(We) with the
   fitted slope printed (a significant slope would mean hidden We dependence).
3. Fluctuation check: mean fluct (z=5-25mm) per experiment vs We and vs
   superheat / classic Ja (which DOES vary ~45% in this subset).

Outputs: step5c_collapse.pdf, step5c_residuals.pdf, step5c_fluct_drivers.pdf
"""
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from plot_style import set_style, save_figure
set_style()

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")

stats = pd.read_csv(os.path.join(OUT, "step4_width_stats.csv"))
nd = pd.read_csv(os.path.join(OUT, "step5a_nondim.csv"))
df = stats.merge(nd, on=["batch", "exp"])
df = df[(df.z_mm >= 0.5) & df.W_mean.notna()]
df["exp_id"] = df.batch.astype(str) + "_" + df.exp.astype(str)
df["zd"] = df.z_mm / df.d_mm
df["Wd"] = df.W_mean / df.d_mm

# ---------- 1. collapse plot ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
norm = plt.Normalize(np.log(df.We).min(), np.log(df.We).max())
for ax, d in zip(axes, [0.2, 0.3]):
    sub = df[df.d_mm == d]
    for eid, g in sub.groupby("exp_id"):
        c = plt.cm.viridis(norm(np.log(g.We.iloc[0])))
        ax.plot(g.zd, g.Wd, color=c, lw=1)
    ax.set_xlabel("z/d")
    ax.set_title(f"d = {d} mm ({sub.exp_id.nunique()} exps)")
axes[0].set_ylabel("W/d")
sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
fig.colorbar(sm, ax=axes, label="ln We")
fig.suptitle("Width collapse: W/d vs z/d, colored by ln We")
save_figure(fig, os.path.join(OUT, "step5c_collapse.pdf"),
            bbox_inches="tight")

# ---------- 2. per-diameter fit + residual slope vs ln We ----------
print("per-diameter power law W/d = C (z/d)^a and residual trend vs ln We:")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, d in zip(axes, [0.2, 0.3]):
    sub = df[df.d_mm == d]
    X = np.column_stack([np.ones(len(sub)), np.log(sub.zd)])
    b, *_ = np.linalg.lstsq(X, np.log(sub.Wd), rcond=None)
    resid = np.log(sub.Wd) - X @ b
    s = np.polyfit(np.log(sub.We), resid, 1)[0]
    r = np.corrcoef(np.log(sub.We), resid)[0, 1]
    print(f"  d={d}: C={np.exp(b[0]):.2f}, a={b[1]:.3f} | "
          f"residual slope vs lnWe = {s:+.4f} (corr {r:+.2f})")
    for eid, g in sub.groupby("exp_id"):
        m = sub.exp_id == eid
        ax.scatter(np.log(g.We.iloc[0]) * np.ones(m.sum()), resid[m.values],
                   s=3, alpha=0.3)
    xx = np.linspace(np.log(sub.We).min(), np.log(sub.We).max(), 10)
    ax.plot(xx, s * (xx - np.log(sub.We).mean()) + resid.mean(), "k--",
            label=f"slope {s:+.3f}")
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel("ln We")
    ax.set_ylabel("residual ln(W/d)")
    ax.set_title(f"d = {d} mm")
    ax.legend()
fig.suptitle("Residuals of W/d = C(z/d)^a vs Weber number")
fig.tight_layout()
save_figure(fig, os.path.join(OUT, "step5c_residuals.pdf"))

# ---------- 3. fluctuation drivers ----------
per = (df[(df.z_mm >= 5)].groupby(["exp_id", "d_mm"])
       .agg(fluct=("fluct", "mean"), We=("We", "first"),
            dT=("Superheat_K", "first"), Ja_cl=("Ja_classic", "first"),
            v=("v_m_s", "first")).reset_index())
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, (x, lab) in zip(axes, [("We", "We (log)"), ("dT", "superheat [K]"),
                               ("Ja_cl", "classic Ja = cp dT/L")]):
    for d, g in per.groupby("d_mm"):
        ax.scatter(g[x], g.fluct, label=f"d={d}", alpha=0.8)
    if x == "We":
        ax.set_xscale("log")
    r = np.corrcoef(np.log(per[x]) if x == "We" else per[x], per.fluct)[0, 1]
    ax.set_xlabel(lab)
    ax.set_title(f"corr = {r:+.2f}")
    ax.legend()
axes[0].set_ylabel("mean fluct (z=5-25mm)")
fig.suptitle("What drives the fluctuation intensity?")
fig.tight_layout()
save_figure(fig, os.path.join(OUT, "step5c_fluct_drivers.pdf"))
print("figures saved")
