"""
Step 5e: does the corrected Jakob number (Ja_PZ) add predictive power?

A: width model  ln(W/d) ~ features, LOEO, with and without ln(Ja_PZ)
B: residuals of the per-diameter collapse fit vs ln(Ja_PZ)
C: per-experiment mean fluctuation vs Ja_PZ (and partial trend within d)

Also prints the feature correlation matrix (collinearity check).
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
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")

stats = pd.read_csv(os.path.join(OUT, "step4_width_stats.csv"))
nd = pd.read_csv(os.path.join(OUT, "step5a_nondim.csv"))
df = stats.merge(nd, on=["batch", "exp"])
df = df[(df.z_mm >= 0.5) & df.W_mean.notna() & df.fluct.notna()].copy()
df["exp_id"] = df.batch.astype(str) + "_" + df.exp.astype(str)
df["ln_zd"] = np.log(df.z_mm / df.d_mm)
df["ln_We"] = np.log(df.We)
df["ln_Oh"] = np.log(df.Oh)
df["ln_Rp"] = np.log(df.Rp)
df["ln_Ja"] = np.log(df.Ja_PZ)
df["y_w"] = np.log(df.W_mean / df.d_mm)

per = (df.groupby("exp_id").first().reset_index())
print("feature correlations across the 30 experiments:")
print(per[["ln_We", "ln_Oh", "ln_Rp", "ln_Ja"]].corr().round(2).to_string())


def ols_fit(X, y):
    Xd = np.column_stack([np.ones(len(X)), X])
    b, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    return b


def ols_pred(b, X):
    return np.column_stack([np.ones(len(X)), X]) @ b


def loeo(feats, ycol, model="ols"):
    pred = np.full(len(df), np.nan)
    for eid in df.exp_id.unique():
        tr, te = (df.exp_id != eid).values, (df.exp_id == eid).values
        if model == "ols":
            b = ols_fit(df.loc[tr, feats].values, df.loc[tr, ycol].values)
            pred[te] = ols_pred(b, df.loc[te, feats].values)
        else:
            mm = HistGradientBoostingRegressor(max_iter=120, random_state=0)
            mm.fit(df.loc[tr, feats].values, df.loc[tr, ycol].values)
            pred[te] = mm.predict(df.loc[te, feats].values)
    y = df[ycol].values
    return 1 - np.nansum((y - pred) ** 2) / np.nansum((y - y.mean()) ** 2)


print("\nA. width model ln(W/d), LOEO R2:")
base = ["ln_zd", "ln_We", "ln_Oh", "ln_Rp"]
for feats, tag, gbm in [(base, "base (We,Oh,Rp)", False),
                        (base + ["ln_Ja"], "base + Ja_PZ", True),
                        (["ln_zd", "ln_Ja", "ln_Oh"], "zd + Ja_PZ + Oh", False),
                        (["ln_zd", "ln_Oh"], "zd + Oh only", False)]:
    r_o = loeo(feats, "y_w", "ols")
    r_g = loeo(feats, "y_w", "gbm") if gbm else float("nan")
    b = ols_fit(df[feats].values, df.y_w.values)
    exps = ", ".join(f"{f.replace('ln_','')}^{e:+.2f}" for f, e in zip(feats, b[1:]))
    print(f"  {tag:20s} OLS {r_o:.3f} | GBM {r_g:.3f} | {exps}")

print("\nB. collapse residuals vs ln(Ja_PZ):")
for d in [0.2, 0.3]:
    sub = df[df.d_mm == d]
    X = np.column_stack([np.ones(len(sub)), np.log(sub.z_mm / sub.d_mm)])
    b, *_ = np.linalg.lstsq(X, sub.y_w.values, rcond=None)
    resid = sub.y_w.values - X @ b
    s = np.polyfit(sub.ln_Ja, resid, 1)[0]
    r = np.corrcoef(sub.ln_Ja, resid)[0, 1]
    print(f"  d={d}: slope {s:+.3f} (corr {r:+.2f})  -> "
          f"{(np.exp(s*(per.ln_Ja.max()-per.ln_Ja.min()))-1)*100:+.0f}% width over Ja range")

print("\nC. fluctuation model, LOEO R2:")
for feats, tag in [(base, "base"), (base + ["ln_Ja"], "base + Ja_PZ")]:
    print(f"  {tag:15s} OLS {loeo(feats,'fluct','ols'):.3f} | GBM {loeo(feats,'fluct','gbm'):.3f}")
pf = (df[df.z_mm >= 5].groupby(["exp_id"])
      .agg(fluct=("fluct", "mean"), Ja=("Ja_PZ", "first"), d=("d_mm", "first"),
           We=("We", "first")).reset_index())
for d, g in pf.groupby("d"):
    print(f"  per-exp corr(fluct, Ja_PZ) within d={d}: "
          f"{np.corrcoef(g.Ja, g.fluct)[0,1]:+.2f}  (n={len(g)})")

fig, ax = plt.subplots(figsize=(5.5, 4.5))
for d, g in pf.groupby("d"):
    ax.scatter(g.Ja, g.fluct, label=f"d={d} mm")
ax.set_xlabel("Ja_PZ")
ax.set_ylabel("mean fluct (z=5-25mm)")
ax.legend()
fig.tight_layout()
save_figure(fig, os.path.join(OUT, "step5e_fluct_vs_Ja.pdf"))
print("figure saved")
