"""
cvae step 7: trivial-baseline comparison + error-vs-condition scatter.

No PyTorch needed (no model involved for the baseline) -- safe to run
anywhere, including the sandbox.

Baseline: per-regime mean image (flashing / non-flashing), averaged over
every experiment NOT held out FOR THAT FOLD -- i.e. a "trained on real
data" baseline with no per-experiment condition-specific information at
all, just the regime's average shape, but built per-fold using that
fold's own train split (kfold_assignment_k5_seed0.csv), same as the VAE
itself was trained per-fold.

This replaced an older "exclude anything ever held out across 3 random
seeds" scheme once we moved to proper 5-fold k-fold validation (every one
of the 58 experiments is held out exactly once, across SOME fold) --
under true k-fold there's no experiment that's "never held out", so a
single global baseline built the old way would have nothing to build
from. Building one baseline per fold (from that fold's other 4 folds'
experiments) keeps the comparison genuinely held-out and mirrors exactly
how the VAE's own accuracy was measured.

Also plots pooled (5-fold, every experiment held out once) VAE width MAE
vs Ja, Oh, d -- checks for systematic bias with condition rather than
trusting a single mean number.

Inputs:
  output/step09_kfold_summary.csv        (per held-out instance, 5-fold)
  output/kfold_assignment_k5_seed0.csv   (which experiments are in which fold)
  output/step01_width_stats_z15mm.csv    (gold-standard widths)
  output/nondim_full.csv                 (Ja, Oh, d, regime)
  frames_z15mm/*.npy

Outputs (output/):
  step07_baseline_vs_model.csv
  step07_baseline_images.pdf   (grid: rows=fold, cols=regime)
  step07_error_vs_condition.pdf
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, OptimizeWarning

warnings.simplefilter("ignore", OptimizeWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
FRAMES_DIR = os.path.join(HERE, "frames_z15mm")
OUT_SIZE = 128
CROP_MM = 15.0
EFF_PIX = CROP_MM / OUT_SIZE
FWHM = 2.3548
REL_FIT_LEVEL = 0.30
MIN_PEAK_NORM = 0.05
MIN_REGION_PX = 4
R2_REFIT = 0.85


def _gauss_bg(x, A, mu, s, B):
    return B + A * np.exp(-((x - mu) ** 2) / (2 * s ** 2))


def fit_row(prof):
    B = np.percentile(prof, 10)
    ip = np.maximum(prof - B, 0.0)
    k = np.convolve(ip, np.ones(3) / 3.0, mode="same")
    A0 = k.max()
    if A0 < MIN_PEAK_NORM:
        return np.nan
    peak_x = int(np.argmax(k))
    above = ip >= REL_FIT_LEVEL * A0
    lo = peak_x
    while lo > 0 and above[lo - 1]:
        lo -= 1
    hi = peak_x
    while hi < above.size - 1 and above[hi + 1]:
        hi += 1
    xs = np.arange(lo, hi + 1)
    if xs.size < MIN_REGION_PX:
        return np.nan
    valid = ip[xs] > 0
    xs = xs[valid]
    if xs.size < MIN_REGION_PX:
        return np.nan
    y = np.log(ip[xs])
    c2, c1, c0 = np.polyfit(xs.astype(np.float64), y, 2)
    if c2 >= 0:
        return np.nan
    sigma = np.sqrt(-1.0 / (2.0 * c2))
    log_amp = c0 - c1 * c1 / (4.0 * c2)
    if log_amp > 5.0:
        return np.nan
    A, mu = np.exp(log_amp), -c1 / (2.0 * c2)
    xw = np.arange(prof.size)

    def r2_of(Ax, mux, sx, Bx):
        model = Bx + Ax * np.exp(-((xw - mux) ** 2) / (2 * sx ** 2))
        resid = prof - model
        ss_tot = ((prof - prof.mean()) ** 2).sum()
        return 1.0 - (resid ** 2).sum() / ss_tot if ss_tot > 0 else np.nan

    r2 = r2_of(A, mu, sigma, B)
    if r2 < R2_REFIT:
        try:
            popt, _ = curve_fit(_gauss_bg, xw, prof, p0=[A, mu, max(sigma, 3.0), B], maxfev=800)
            A2, mu2, s2, B2 = popt
            s2 = abs(s2)
            r2b = r2_of(A2, mu2, s2, B2)
            if np.isfinite(r2b) and r2b > r2 and 0 < s2 < prof.size:
                sigma = s2
        except RuntimeError:
            pass
    if not (0 < sigma < prof.size):
        return np.nan
    return sigma


def fit_image_profile(img):
    sigmas = np.array([fit_row(img[r].astype(np.float64)) for r in range(OUT_SIZE)])
    z_mm = CROP_MM * (OUT_SIZE - 0.5 - np.arange(OUT_SIZE)) / OUT_SIZE
    return z_mm, FWHM * sigmas * EFF_PIX


def build_baseline_imgs(nd, other_exps):
    """Per-regime mean image (flashing / non-flashing), averaged over the
    experiments in other_exps (a fold's train split, NOT its held-out
    set) -- mean of each experiment's own mean frame, equally weighted
    per experiment (not frame-weighted)."""
    baseline_imgs = {}
    sub_nd = nd[nd.apply(lambda r: (int(r.batch), int(r.exp)) in other_exps, axis=1)]
    for regime, sub in sub_nd.groupby(nd.excluded.map({0: "flashing", 1: "non-flashing"})):
        exp_means = []
        for r in sub.itertuples():
            path = os.path.join(FRAMES_DIR, f"b{r.batch}_n{r.exp}.npy")
            if not os.path.exists(path):
                continue
            arr = np.load(path).astype(np.float32) / 255.0
            exp_means.append(arr.mean(axis=0))
        if exp_means:
            baseline_imgs[regime] = np.mean(exp_means, axis=0)
    return baseline_imgs


def main():
    pooled = pd.read_csv(os.path.join(OUT, "step09_kfold_summary.csv"))
    real = pd.read_csv(os.path.join(OUT, "step01_width_stats_z15mm.csv"))
    nd = pd.read_csv(os.path.join(OUT, "nondim_full.csv"))
    kf = pd.read_csv(os.path.join(OUT, "kfold_assignment_k5_seed0.csv"))

    folds = sorted(kf.fold.unique())
    print(f"{len(kf)} experiments across {len(folds)} folds, each held out exactly once")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from plot_style import set_style, save_figure
    set_style()

    # ---- build ONE baseline per fold (from that fold's other folds only,
    # i.e. its actual train split) so the comparison stays genuinely
    # held-out, mirroring how the VAE itself was validated per-fold.
    fold_baseline_imgs = {}   # fold -> {regime: image}
    fold_baseline_zw = {}     # fold -> {regime: (z_mm, W_mm)}
    for f in folds:
        other_exps = set(zip(kf[kf.fold != f].batch, kf[kf.fold != f].exp))
        sub_nd = nd[nd.apply(lambda r: (int(r.batch), int(r.exp)) in other_exps, axis=1)]
        regime_counts = sub_nd.excluded.map({0: "flashing", 1: "non-flashing"}).value_counts().to_dict()
        imgs = build_baseline_imgs(nd, other_exps)
        fold_baseline_imgs[f] = imgs
        fold_baseline_zw[f] = {regime: fit_image_profile(im) for regime, im in imgs.items()}
        counts_str = ", ".join(f"{r}={n}" for r, n in regime_counts.items())
        print(f"fold {f}: baseline built from {len(other_exps)} other-fold experiments ({counts_str})")

    regimes = sorted({r for imgs in fold_baseline_imgs.values() for r in imgs})
    fig, axes = plt.subplots(len(folds), len(regimes), figsize=(4 * len(regimes), 3.5 * len(folds)))
    if len(folds) == 1:
        axes = axes[None, :]
    if len(regimes) == 1:
        axes = axes[:, None]
    for i, f in enumerate(folds):
        for j, regime in enumerate(regimes):
            ax = axes[i, j]
            im = fold_baseline_imgs[f].get(regime)
            if im is not None:
                ax.imshow(im, cmap="gray")
                ax.set_title(f"fold {f}: {regime}")
            ax.axis("off")
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, "step07_baseline_images.pdf"))

    # ---- per-instance baseline MAE, using THAT instance's own fold's baseline ----
    rows = []
    for r in pooled.itertuples():
        zw = fold_baseline_zw.get(r.fold, {})
        if r.regime not in zw:
            continue
        rg = real[(real.batch == r.batch) & (real.exp == r.exp)].sort_values("z_mm")
        if rg.empty:
            continue
        z_b, w_b = zw[r.regime]
        w_real_interp = np.interp(z_b, rg.z_mm.values, rg.W_mean.values, left=np.nan, right=np.nan)
        mask = np.isfinite(w_real_interp) & np.isfinite(w_b)
        baseline_mae = np.nanmean(np.abs(w_b[mask] - w_real_interp[mask])) if mask.any() else np.nan
        nd_row = nd[(nd.batch == r.batch) & (nd.exp == r.exp)].iloc[0]
        rows.append(dict(fold=r.fold, batch=r.batch, exp=r.exp, d_mm=r.d_mm, regime=r.regime,
                          model_mae_mm=r.mae_mm, baseline_mae_mm=baseline_mae,
                          Ja_PZ=nd_row.Ja_PZ, Oh=nd_row.Oh))

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "step07_baseline_vs_model.csv"), index=False)
    print("\n" + res.to_string(index=False))
    print("\nmean by regime (model vs baseline):")
    print(res.groupby("regime")[["model_mae_mm", "baseline_mae_mm"]].mean().to_string())

    # ---- error vs condition scatter ----
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col, xlabel in zip(axes, ["Ja_PZ", "Oh", "d_mm"], ["Ja", "Oh", "d [mm]"]):
        for regime, c in [("flashing", "tab:red"), ("non-flashing", "tab:blue")]:
            sub = res[res.regime == regime]
            ax.scatter(sub[col], sub.model_mae_mm, color=c, label=regime, alpha=0.8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("width MAE [mm]")
        if col == "Oh":
            ax.set_xscale("log")
    axes[0].legend()
    fig.suptitle("Pooled (5-fold, each experiment held out once) VAE width MAE vs condition")
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, "step07_error_vs_condition.pdf"))
    print("\nsaved step07_baseline_vs_model.csv, step07_baseline_images.pdf, step07_error_vs_condition.pdf")


if __name__ == "__main__":
    main()
