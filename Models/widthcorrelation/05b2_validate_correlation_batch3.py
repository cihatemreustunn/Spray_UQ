"""
Step 5b-2: out-of-sample test of the width correlation against Batch 3.

Does NOT retrain anything -- 05b_model.py's fit (output/step5b_coeffs.csv,
"Batches 1-2 only", the validated/published result) is left untouched. This
just applies those already-fitted coefficients to Batch 3's actual
conditions and checks how far the predictions are from the measured
widths -- a genuine out-of-sample generalization test, since Batch 3 was
never part of the training data.

W/d = C * (z/d)^b_zd * We^b_We * Oh^b_Oh * Rp^b_Rp   (same functional form
and feature set as 05b_model.py; coefficients read from its output, not
refit here)

Reads: output/step5b_coeffs.csv (fitted on Batches 1-2),
       output/step4_width_stats.csv (Batch 3 rows -- n39/n57/n59 are
         excluded from the dataset entirely upstream in
         03a3_geometry_detection_batch3.py's BATCH3_EXPS, because they show measurement-consistency issues, not just a poor
         fit; n36 is separately dropped here by the r2_overall >= 0.8
         gate in 04_statistics.py),
       output/step5a3_nondim_batch3.csv
Output: output/step5b2_batch3_validation.csv, step5b2_batch3_parity.pdf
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
Z_MIN_MM = 0.5  # same cutoff 05b_model.py uses
FEATS = ["ln_zd", "ln_We", "ln_Oh", "ln_Rp"]

coeffs = pd.read_csv(os.path.join(OUT, "step5b_coeffs.csv")).iloc[0]
C = coeffs["C"]
b = np.array([coeffs[f] for f in FEATS])
print(f"correlation (fit on Batches 1-2): W/d = {C:.4g} * "
      f"(z/d)^{b[0]:.3f} * We^{b[1]:.3f} * Oh^{b[2]:.3f} * Rp^{b[3]:.3f}")

stats = pd.read_csv(os.path.join(OUT, "step4_width_stats.csv"))
stats = stats[stats.batch == 3]
nd = pd.read_csv(os.path.join(OUT, "step5a3_nondim_batch3.csv"))
df = stats.merge(nd, on=["batch", "exp"])
df = df[(df.z_mm >= Z_MIN_MM) & df.W_mean.notna()]
print(f"Batch 3 rows: {len(df)}, experiments: {df.exp.nunique()}")

df["ln_zd"] = np.log(df.z_mm / df.d_mm)
df["ln_We"] = np.log(df.We)
df["ln_Oh"] = np.log(df.Oh)
df["ln_Rp"] = np.log(df.Rp)

pred_ln_wd = np.log(C) + (df[FEATS].values @ b)
df["W_pred"] = np.exp(pred_ln_wd) * df.d_mm

r2 = 1 - ((df.W_mean - df.W_pred) ** 2).sum() / ((df.W_mean - df.W_mean.mean()) ** 2).sum()
rmse = np.sqrt(np.mean((df.W_mean - df.W_pred) ** 2))
bias = (df.W_pred - df.W_mean).mean()
print(f"\nBatch 3 out-of-sample: R2={r2:.3f}  RMSE={rmse:.2f} mm  "
      f"mean bias={bias:+.2f} mm  (mean measured W={df.W_mean.mean():.2f} mm)")

per_exp = df.groupby("exp").apply(
    lambda g: pd.Series(dict(
        n_rows=len(g),
        rmse_mm=np.sqrt(np.mean((g.W_mean - g.W_pred) ** 2)),
        bias_mm=(g.W_pred - g.W_mean).mean(),
        d_mm=g.d_mm.iloc[0],
    )), include_groups=False
).reset_index().sort_values("rmse_mm", ascending=False)
print("\nper-experiment RMSE (worst first):")
print(per_exp.to_string(index=False))

df.to_csv(os.path.join(OUT, "step5b2_batch3_validation.csv"), index=False)
per_exp.to_csv(os.path.join(OUT, "step5b2_batch3_per_experiment.csv"), index=False)

fig, ax = plt.subplots(figsize=(6, 6))
for e, g in df.groupby("exp"):
    ax.scatter(g.W_mean, g.W_pred, s=6, alpha=0.5, label=f"n{e}")
lim = [0, max(df.W_mean.max(), df.W_pred.max())]
ax.plot(lim, lim, "k--", lw=1)
ax.set_xlabel("measured W [mm]")
ax.set_ylabel("predicted W [mm] (correlation fit on Batches 1-2 only)")
ax.set_title(f"Batch 3 out-of-sample: R2={r2:.3f}, RMSE={rmse:.2f} mm")
fig.tight_layout()
save_figure(fig, os.path.join(OUT, "step5b2_batch3_parity.pdf"))
print("\nsaved step5b2_batch3_validation.csv, step5b2_batch3_per_experiment.csv, step5b2_batch3_parity.pdf")
