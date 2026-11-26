"""
Step 5b: predictive models for the 30 imaged experiments (Batches 1-2 only).

Targets:
  ln(W_mean/d)   mean FWHM width, nondimensionalized by nozzle diameter
  fluct          fluctuation intensity W'/W

Features: ln(z/d), ln(We), ln(Oh), ln(Rp)      [Ja, DR excluded: ~2% range]

Models:
  OLS power law  -> printable correlation, exponents
  HistGradientBoosting -> nonlinearity check
Validation: leave-one-experiment-out (LOEO). All z-rows of the held-out
experiment are predicted by a model trained on the other 29.

Outputs: output/step5b_metrics.txt, step5b_parity.pdf, step5b_coeffs.csv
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
Z_MIN_MM = 0.5           # skip the first rows at the visible tip

stats = pd.read_csv(os.path.join(OUT, "step4_width_stats.csv"))
nd = pd.read_csv(os.path.join(OUT, "step5a_nondim.csv"))
df = stats.merge(nd, on=["batch", "exp"])
df = df[(df.z_mm >= Z_MIN_MM) & df.W_mean.notna() & df.fluct.notna()]
df["exp_id"] = df.batch.astype(str) + "_" + df.exp.astype(str)
print(f"rows: {len(df)}, experiments: {df.exp_id.nunique()}")

df["ln_zd"] = np.log(df.z_mm / df.d_mm)
df["ln_We"] = np.log(df.We)
df["ln_Oh"] = np.log(df.Oh)
df["ln_Rp"] = np.log(df.Rp)
FEATS = ["ln_zd", "ln_We", "ln_Oh", "ln_Rp"]


def ols_fit(X, y):
    Xd = np.column_stack([np.ones(len(X)), X])
    b, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    return b


def ols_pred(b, X):
    return np.column_stack([np.ones(len(X)), X]) @ b


def loeo(df, feats, ycol, model):
    pred = np.full(len(df), np.nan)
    for eid in df.exp_id.unique():
        tr, te = df.exp_id != eid, df.exp_id == eid
        if model == "ols":
            b = ols_fit(df.loc[tr, feats].values, df.loc[tr, ycol].values)
            pred[te.values] = ols_pred(b, df.loc[te, feats].values)
        else:
            m = HistGradientBoostingRegressor(max_iter=300, random_state=0)
            m.fit(df.loc[tr, feats].values, df.loc[tr, ycol].values)
            pred[te.values] = m.predict(df.loc[te, feats].values)
    y = df[ycol].values
    r2 = 1 - np.nansum((y - pred) ** 2) / np.nansum((y - y.mean()) ** 2)
    return pred, r2


lines = []


def report(msg):
    print(msg)
    lines.append(msg)


# ---------- target 1: ln(W/d) ----------
df["y_w"] = np.log(df.W_mean / df.d_mm)
b = ols_fit(df[FEATS].values, df.y_w.values)
corr = f"W/d = {np.exp(b[0]):.3g} * (z/d)^{b[1]:.3f} * We^{b[2]:.3f} * Oh^{b[3]:.3f} * Rp^{b[4]:.3f}"
r2_in = 1 - ((df.y_w - ols_pred(b, df[FEATS].values)) ** 2).sum() / ((df.y_w - df.y_w.mean()) ** 2).sum()
report(f"[W/d] OLS in-sample:  R2={r2_in:.3f}   {corr}")
pred_o, r2_o = loeo(df, FEATS, "y_w", "ols")
pred_g, r2_g = loeo(df, FEATS, "y_w", "gbm")
report(f"[W/d] LOEO:  OLS R2={r2_o:.3f}   GBM R2={r2_g:.3f}   (in ln space)")
# RMSE in mm on the held-out predictions
rmse_o = np.sqrt(np.mean((np.exp(pred_o) * df.d_mm - df.W_mean) ** 2))
rmse_g = np.sqrt(np.mean((np.exp(pred_g) * df.d_mm - df.W_mean) ** 2))
report(f"[W/d] LOEO RMSE: OLS {rmse_o:.2f} mm, GBM {rmse_g:.2f} mm "
       f"(mean W = {df.W_mean.mean():.2f} mm)")

# ---------- target 2: fluctuation intensity ----------
pred_fo, r2_fo = loeo(df, FEATS, "fluct", "ols")
pred_fg, r2_fg = loeo(df, FEATS, "fluct", "gbm")
report(f"[fluct] LOEO: OLS R2={r2_fo:.3f}   GBM R2={r2_fg:.3f}   "
       f"(mean fluct = {df.fluct.mean():.3f})")

with open(os.path.join(OUT, "step5b_metrics.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
pd.DataFrame([dict(C=np.exp(b[0]), **dict(zip(FEATS, b[1:])), R2_in=r2_in,
                   R2_loeo_ols=r2_o, R2_loeo_gbm=r2_g)]
             ).to_csv(os.path.join(OUT, "step5b_coeffs.csv"), index=False)

# ---------- parity plot (LOEO predictions) ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
W_true, W_pred = df.W_mean, np.exp(pred_g) * df.d_mm
for (b_, e_), g in df.assign(Wp=W_pred).groupby(["batch", "exp"]):
    axes[0].scatter(g.W_mean, g.Wp, s=4, alpha=0.5)
axes[0].plot([0, W_true.max()], [0, W_true.max()], "k--", lw=1)
axes[0].set_xlabel("measured W [mm]")
axes[0].set_ylabel("LOEO-predicted W [mm] (GBM)")
axes[0].set_title(f"Width: LOEO R2 = {r2_g:.3f}")
axes[1].scatter(df.fluct, pred_fg, s=4, alpha=0.4)
axes[1].plot([0, df.fluct.max()], [0, df.fluct.max()], "k--", lw=1)
axes[1].set_xlabel("measured W'/W")
axes[1].set_ylabel("LOEO-predicted W'/W (GBM)")
axes[1].set_title(f"Fluctuation: LOEO R2 = {r2_fg:.3f}")
fig.tight_layout()
save_figure(fig, os.path.join(OUT, "step5b_parity.pdf"))
print("saved metrics, coeffs, parity plot")
