"""
cvae step 19: does the VAE actually get the SHAPE of the width profile
right, not just a single averaged MAE number? Every number reported so far
(04/07/08/09/16) collapses each held-out experiment's whole W(z) curve down
to one scalar MAE -- this script looks at the z-resolved residual instead,
and adds an uncertainty band to the width(z) curve itself.

Two figures:

(a) step19_width_profile_error.pdf -- bins the pooled per-z-row absolute
error (|generated - real| for the VAE, |correlation - real| for the
established width correlation) into z bins and plots the binned mean +/-
IQR, VAE vs correlation, flashing only (the correlation was never fit for
non-flashing sprays -- shown as VAE-alone there). Shows WHERE along the
profile each method is better/worse -- e.g. if the VAE is better near the
nozzle but worse far downstream, a single MAE number can't show that; a
z-resolved curve does.

(b) step19_width_profile_uncertainty.pdf -- one representative held-out
experiment per diameter group: real W(z) vs the VAE's generated W(z) with
a shaded +/-1 std-across-k band (the same generated-sample spread already
computed in 04_validate_gaussian.py, now saved per z-row instead of
thrown away after the scalar MAE), plus the correlation's own prediction
for flashing panels.

No PyTorch needed -- reads the per-z profile CSVs 04_validate_gaussian.py
now saves (rerun 04 --run_name {run_prefix}_f0 .. f{n_folds-1} first if you
only have the older scalar-only step04_gaussian_validation_*.csv from
before that change), pooled the same way 09_aggregate_kfold.py pools the
scalar MAE, plus reuses 08_compare_to_correlation.py's own LOEO fit
(imported as a module, same pattern as 16_combined_comparison.py) instead
of reimplementing it.

Usage: python 19_width_profile_analysis.py --run_prefix cvae_batch3
Reads: output/step04_width_profiles_{run_prefix}_f0.csv .. _f{n_folds-1}.csv,
  plus whatever 08_compare_to_correlation.py reads (step01_width_stats_z15mm.csv,
  nondim_full.csv, step09_kfold_summary.csv).
Outputs: output/step19_width_profile_error.pdf, step19_width_profile_uncertainty.pdf
"""
import argparse
import importlib.util
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_prefix", type=str, default="cvae_batch3")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--n_bins", type=int, default=10, help="number of z bins for the error-vs-z figure")
    args = ap.parse_args()

    dfs = []
    for f in range(args.n_folds):
        run_name = f"{args.run_prefix}_f{f}"
        path = os.path.join(OUT, f"step04_width_profiles_{run_name}.csv")
        if not os.path.exists(path):
            print(f"SKIP {run_name}: {path} not found -- rerun 04_validate_gaussian.py "
                  f"--run_name {run_name} with the updated script that saves this file")
            continue
        d = pd.read_csv(path)
        d["fold"] = f
        dfs.append(d)
    if not dfs:
        raise SystemExit("no step04_width_profiles_*.csv found for the given --run_prefix/--n_folds -- "
                          "rerun 04_validate_gaussian.py for each fold's checkpoint first.")
    prof = pd.concat(dfs, ignore_index=True)
    n_exp = prof[["batch", "exp"]].drop_duplicates().shape[0]
    print(f"pooled {len(prof)} z-rows across {len(dfs)} fold(s), covering {n_exp} distinct held-out experiments")
    dup = prof.groupby(["batch", "exp"]).fold.nunique()
    if (dup > 1).any():
        print(f"WARNING: {int((dup > 1).sum())} experiments appear in more than one fold's profile CSV -- "
              f"partition may not be clean, check --run_prefix/--n_folds")
    prof["vae_abs_err"] = (prof.gen_W_mean - prof.real_W).abs()

    # reuse 08's own LOEO correlation fit (imported as a module) instead of
    # reimplementing it -- same pattern as 16_combined_comparison.py
    print("\n--- running 08_compare_to_correlation.py's LOEO fit (imported as a module) ---")
    spec = importlib.util.spec_from_file_location("compare_to_corr", os.path.join(HERE, "08_compare_to_correlation.py"))
    corr_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(corr_mod)
    print("--- done, back to step19 ---\n")
    corr_df = corr_mod.df[["batch", "exp", "d_mm", "z_mm", "W_mean", "W_pred"]].copy()
    corr_df["corr_abs_err"] = (corr_df.W_pred - corr_df.W_mean).abs()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from plot_style import set_style, PALETTE, save_figure
    set_style()

    # keep the same method->color mapping as 16_combined_comparison.py
    # (baseline=PALETTE[0], correlation=PALETTE[1], VAE=PALETTE[2]) for a consistent
    # visual language across the paper's evaluation figures
    VAE_C, CORR_C, REAL_C = PALETTE[2], PALETTE[1], "0.25"

    # ---------------- Figure (a): z-resolved error, binned ----------------
    bins = np.linspace(0, 15, args.n_bins + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])

    def bin_stats(z, err):
        idx = np.clip(np.digitize(z, bins) - 1, 0, len(centers) - 1)
        means = np.full(len(centers), np.nan)
        q25 = np.full(len(centers), np.nan)
        q75 = np.full(len(centers), np.nan)
        for i in range(len(centers)):
            v = err[idx == i]
            if len(v):
                means[i], q25[i], q75[i] = np.mean(v), np.percentile(v, 25), np.percentile(v, 75)
        return means, q25, q75

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, regime in zip(axes, ["flashing", "non-flashing"]):
        sub = prof[prof.regime == regime]
        m, q25, q75 = bin_stats(sub.z_mm.to_numpy(), sub.vae_abs_err.to_numpy())
        ax.fill_between(centers, q25, q75, color=VAE_C, alpha=0.2)
        ax.plot(centers, m, "o-", color=VAE_C, lw=2, ms=4, label="VAE")
        if regime == "flashing":
            cm, cq25, cq75 = bin_stats(corr_df.z_mm.to_numpy(), corr_df.corr_abs_err.to_numpy())
            ax.fill_between(centers, cq25, cq75, color=CORR_C, alpha=0.2)
            ax.plot(centers, cm, "s--", color=CORR_C, lw=2, ms=4, label="correlation")
        n_exp_regime = sub[["batch", "exp"]].drop_duplicates().shape[0]
        ax.set_xlabel("z [mm]")
        ax.set_ylabel("width abs. error [mm]")
        ax.set_title(f"{regime} ($n={n_exp_regime}$ experiments)")
        ax.legend()
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, "step19_width_profile_error.pdf"))
    print("saved step19_width_profile_error.pdf")

    print("\noverall (unbinned) mean abs width error:")
    for regime in ["flashing", "non-flashing"]:
        v = prof[prof.regime == regime].vae_abs_err.mean()
        print(f"  VAE          {regime:13s} = {v:.3f} mm")
    print(f"  correlation  flashing      = {corr_df.corr_abs_err.mean():.3f} mm")

    # ---------------- Figure (b): representative width(z) + VAE uncertainty band ----------------
    # one representative experiment per diameter group, closest to that group's median Ja
    # (same "closest-to-median-Ja per diameter" convention as 10_gallery_and_sweep.py)
    nd = corr_mod.nd[["batch", "exp", "Ja_PZ"]].drop_duplicates()
    picks = []
    for d, g in prof.groupby("d_mm"):
        exps = g[["batch", "exp", "regime"]].drop_duplicates().merge(nd, on=["batch", "exp"], how="left")
        med_ja = exps.Ja_PZ.median()
        pick = exps.iloc[(exps.Ja_PZ - med_ja).abs().to_numpy().argmin()]
        picks.append((int(pick.batch), int(pick.exp), pick.regime, d))

    fig, axes = plt.subplots(1, len(picks), figsize=(4.3 * len(picks), 4), squeeze=False)
    axes = axes[0]
    for ax, (b, e, regime, d) in zip(axes, picks):
        g = prof[(prof.batch == b) & (prof.exp == e)].sort_values("z_mm")
        ax.plot(g.z_mm, g.real_W, color=REAL_C, lw=2, label="real")
        ax.plot(g.z_mm, g.gen_W_mean, color=VAE_C, lw=2, label="VAE (mean)")
        ax.fill_between(g.z_mm, g.gen_W_mean - g.gen_W_std, g.gen_W_mean + g.gen_W_std,
                         color=VAE_C, alpha=0.25, label=r"VAE ($\pm1\sigma$ across $k$)")
        if regime == "flashing":
            cg = corr_df[(corr_df.batch == b) & (corr_df.exp == e)].sort_values("z_mm")
            if not cg.empty:
                ax.plot(cg.z_mm, cg.W_pred, color=CORR_C, ls="--", lw=1.8, label="correlation")
        ax.set_xlabel("z [mm]")
        ax.set_ylabel("$W_{FWHM}$ [mm]")
        ax.set_title(f"b{b} n{e} $d={d}$mm ({regime})")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, "step19_width_profile_uncertainty.pdf"))
    print("saved step19_width_profile_uncertainty.pdf")


if __name__ == "__main__":
    main()
