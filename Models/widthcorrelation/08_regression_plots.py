"""
Step 8: regression agreement plots for the width model (meeting figures).

Model: ln(W/d) = c0 + a ln(z/d) + b ln(Ja_PZ) + c ln(Oh)

Figures:
  step8_parity_train_test.pdf  - parity: in-sample (train) vs LOEO (held-out)
  step8_profiles_loeo.pdf      - measured W(z) vs held-out prediction, 6 example
                                 experiments (best / median / worst LOEO RMSE)
  step8_per_experiment.pdf     - held-out RMSE per experiment, sorted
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
df = df[(df.z_mm >= 0.5) & df.W_mean.notna()].copy()
df["exp_id"] = "b" + df.batch.astype(str) + " n" + df.exp.astype(str)
X = np.column_stack([np.log(df.z_mm / df.d_mm), np.log(df.Ja_PZ), np.log(df.Oh)])
y = np.log(df.W_mean / df.d_mm).values
d_mm = df.d_mm.values


def fit(Xa, ya):
    Xd = np.column_stack([np.ones(len(Xa)), Xa])
    b, *_ = np.linalg.lstsq(Xd, ya, rcond=None)
    return b


def predict(b, Xa):
    return np.column_stack([np.ones(len(Xa)), Xa]) @ b


# in-sample (train) predictions
b_all = fit(X, y)
pred_in = predict(b_all, X)
# LOEO (test) predictions
pred_te = np.full(len(df), np.nan)
for eid in df.exp_id.unique():
    m = (df.exp_id != eid).values
    pred_te[~m] = predict(fit(X[m], y[m]), X[~m])

W_meas = df.W_mean.values
W_in = np.exp(pred_in) * d_mm
W_te = np.exp(pred_te) * d_mm


def metrics(Wp):
    r2 = 1 - ((W_meas - Wp) ** 2).sum() / ((W_meas - W_meas.mean()) ** 2).sum()
    rmse = np.sqrt(np.mean((W_meas - Wp) ** 2))
    mape = np.mean(np.abs(Wp - W_meas) / W_meas) * 100
    return r2, rmse, mape


# ---------------- fig 1: parity train vs test ----------------
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharex=True, sharey=True)
for ax, Wp, tag in [(axes[0], W_in, "Training (in-sample) fit"),
                    (axes[1], W_te, "Held-out (LOEO) prediction")]:
    for dv, c in [(0.2, "tab:blue"), (0.3, "tab:red")]:
        m = d_mm == dv
        ax.scatter(W_meas[m], Wp[m], s=6, alpha=0.35, color=c, label=f"d = {dv} mm")
    lim = [0, W_meas.max() * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.plot(lim, [1.2 * v for v in lim], "gray", lw=0.6, ls=":")
    ax.plot(lim, [0.8 * v for v in lim], "gray", lw=0.6, ls=":")
    r2, rmse, mape = metrics(Wp)
    ax.text(0.04, 0.96, f"$R^2$ = {r2:.3f}\nRMSE = {rmse:.2f} mm\nMAPE = {mape:.1f}$\\%$",
            transform=ax.transAxes, va="top",
            bbox=dict(fc="white", ec="gray", alpha=0.8))
    ax.set_xlabel("measured W [mm]")
    ax.set_title(tag)
    ax.legend(loc="lower right")
axes[0].set_ylabel("predicted W [mm]")
fig.suptitle("Width model W/d = C(z/d)$^{0.58}$Ja$^{0.94}$Oh$^{1.9}$ — dotted lines: $\\pm$20$\\%$")
fig.tight_layout()
save_figure(fig, os.path.join(OUT, "step8_parity_train_test.pdf"))

# ---------------- fig 2: held-out W(z) profiles ----------------
per = (pd.DataFrame(dict(exp_id=df.exp_id, err=(W_te - W_meas) ** 2))
       .groupby("exp_id").err.mean().pow(0.5).sort_values())
picks = [per.index[0], per.index[1], per.index[len(per) // 2],
         per.index[len(per) // 2 + 1], per.index[-2], per.index[-1]]
labels = ["best", "2nd best", "median", "median", "2nd worst", "worst"]
fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
for ax, eid, lab in zip(axes.flat, picks, labels):
    m = (df.exp_id == eid).values
    g = df[m].sort_values("z_mm")
    order = np.argsort(df.z_mm.values[m])
    ax.fill_between(g.z_mm, g.W_mean - g.W_std, g.W_mean + g.W_std,
                    alpha=0.25, color="tab:blue", label="measured ±1 std (frames)")
    ax.plot(g.z_mm, g.W_mean, "b-", lw=1.5, label="measured mean")
    ax.plot(df.z_mm.values[m][order], W_te[m][order], "r--", lw=1.8,
            label="held-out prediction")
    rmse = per[eid]
    ax.set_title(f"{eid}  (d={g.d_mm.iloc[0]} mm) — {lab}, RMSE {rmse:.2f} mm")
    if ax is axes.flat[0]:
        ax.legend()
for ax in axes[1]:
    ax.set_xlabel("z [mm]")
for ax in axes[:, 0]:
    ax.set_ylabel("W [mm]")
fig.suptitle("Held-out predictions: each panel's experiment was excluded from training")
fig.tight_layout()
save_figure(fig, os.path.join(OUT, "step8_profiles_loeo.pdf"))

# ---------------- fig 3: per-experiment held-out RMSE ----------------
dd = df.groupby("exp_id").d_mm.first()
fig, ax = plt.subplots(figsize=(11, 4.4))
colors = ["tab:blue" if dd[e] == 0.2 else "tab:red" for e in per.index]
ax.bar(range(len(per)), per.values, color=colors)
ax.set_xticks(range(len(per)))
ax.set_xticklabels(per.index, rotation=60, ha="right")
ax.axhline(per.mean(), color="k", lw=1, ls="--",
           label=f"mean RMSE {per.mean():.2f} mm")
ax.set_ylabel("held-out RMSE [mm]")
ax.set_title("Generalization per experiment (blue: d=0.2 mm, red: d=0.3 mm)")
ax.legend()
fig.tight_layout()
save_figure(fig, os.path.join(OUT, "step8_per_experiment.pdf"))
print("saved 3 figures")
