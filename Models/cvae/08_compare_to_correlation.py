"""
cvae step 8: apples-to-apples comparison between the VAE's held-out
width MAE and the established width correlation (W/d = C*(z/d)^a*Ja^b*Oh^c,
LOEO-validated, flashing d=0.2/0.3mm only) -- both evaluated on EXACTLY the
same z<=15mm window and, for the fairest comparison, on the exact same
held-out experiments the VAE was judged on.

Reads output/step09_kfold_summary.csv (5-fold, every experiment held out
exactly once) instead of the older pooled_gaussian_validation_seeds012.csv
(3-seed random subsampling, pre-Batch-3) -- same "seed" concept, renamed
"fold" to match. No structural change needed here beyond the rename: the
correlation's own LOEO fit already holds out each experiment one at a
time regardless of how the VAE was folded, so there's no leakage concern
analogous to 07's baseline-construction issue.

No PyTorch needed -- runs anywhere.

Outputs (output/): step08_correlation_vs_vae.pdf, printed MAE/R2 comparison
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")

widths15 = pd.read_csv(os.path.join(OUT, "step01_width_stats_z15mm.csv"))
nd = pd.read_csv(os.path.join(OUT, "nondim_full.csv"))
pooled = pd.read_csv(os.path.join(OUT, "step09_kfold_summary.csv")).rename(columns={"fold": "seed"})

df = widths15[widths15.regime == "flashing"].merge(nd, on=["batch", "exp"])
df = df[df.z_mm >= 0.5].copy()
df["exp_id"] = df.batch.astype(str) + "_" + df.exp.astype(str)
df["ln_zd"] = np.log(df.z_mm / df.d_mm)
df["ln_Ja"] = np.log(df.Ja_PZ)
df["ln_Oh"] = np.log(df.Oh)
df["y_w"] = np.log(df.W_mean / df.d_mm)
FEATS = ["ln_zd", "ln_Ja", "ln_Oh"]


def ols_fit(X, y):
    Xd = np.column_stack([np.ones(len(X)), X])
    b, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    return b


def ols_pred(b, X):
    return np.column_stack([np.ones(len(X)), X]) @ b


def loeo(df, feats, ycol):
    pred = np.full(len(df), np.nan)
    for eid in df.exp_id.unique():
        tr, te = (df.exp_id != eid).values, (df.exp_id == eid).values
        b = ols_fit(df.loc[tr, feats].values, df.loc[tr, ycol].values)
        pred[te] = ols_pred(b, df.loc[te, feats].values)
    return pred


pred = loeo(df, FEATS, "y_w")
df["W_pred"] = np.exp(pred) * df.d_mm
y = df.y_w.values
r2 = 1 - np.nansum((y - pred) ** 2) / np.nansum((y - y.mean()) ** 2)
mae_all = np.nanmean(np.abs(df.W_pred - df.W_mean))
print(f"Correlation (zd+Ja+Oh), LOEO, z<=15mm, all {df.exp_id.nunique()} flashing experiments:")
print(f"  R2 (ln space) = {r2:.3f}   MAE = {mae_all:.3f} mm  (mean W = {df.W_mean.mean():.2f} mm)")

# per-experiment MAE, for direct comparison against the VAE's per-experiment MAE
per_exp_corr_mae = df.groupby(["batch", "exp"]).apply(
    lambda g: np.mean(np.abs(g.W_pred - g.W_mean))).rename("corr_mae_mm").reset_index()

pooled_flash = pooled[pooled.regime == "flashing"][["batch", "exp", "seed", "mae_mm"]].rename(
    columns={"mae_mm": "vae_mae_mm"})
merged = pooled_flash.merge(per_exp_corr_mae, on=["batch", "exp"])
print(f"\nSame comparison restricted to exactly the {merged[['batch','exp']].drop_duplicates().shape[0]} "
      f"experiments the VAE was validated on (5-fold, each held out exactly once):")
print(merged.to_string(index=False))
print(f"\n  mean VAE MAE (these experiments)         = {merged.vae_mae_mm.mean():.3f} mm")
print(f"  mean correlation MAE (same experiments)  = {merged.corr_mae_mm.mean():.3f} mm")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from plot_style import set_style, save_figure
set_style()

fig, ax = plt.subplots(figsize=(6, 5))
lo, hi = 0, max(merged.vae_mae_mm.max(), merged.corr_mae_mm.max()) * 1.1
ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="equal performance")
ax.scatter(merged.corr_mae_mm, merged.vae_mae_mm, c="tab:purple", s=60, alpha=0.8)
for r in merged.itertuples():
    ax.annotate(f"n{r.exp}", (r.corr_mae_mm, r.vae_mae_mm), xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("width correlation LOEO MAE [mm]  (z/d, Ja, Oh)")
ax.set_ylabel("VAE held-out MAE [mm]")
ax.set_title("VAE vs. established width correlation\n(same experiments, z<=15mm)")
ax.legend()
fig.tight_layout()
save_figure(fig, os.path.join(OUT, "step08_correlation_vs_vae.pdf"))
print("\nsaved step08_correlation_vs_vae.pdf")
