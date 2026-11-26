"""
cvae step 14: patch the sweep comparison with the smoothness/patchiness metric
that 13_aggregate_sweep.py couldn't see.

Context: 04_validate_gaussian.py computes gen_fit_r2 (how well a Gaussian
profile fits each generated image -- the same metric that earlier showed
latent_dim=4, free_bits=0.05 fixed a real patchiness problem, 0.906->0.971)
and saves it per-run to output/step04_gaussian_validation_{run_name}.csv --
but only logs width_mae_{regime} to MLflow (see 04_validate_gaussian.py,
~line 244). It never logs gen_fit_r2. So 13_aggregate_sweep.py, which pulls
everything from MLflow, picked a "winning" config (latent_dim=5,
free_bits=0.02) entirely blind to smoothness -- which is almost certainly
why the production gallery came out patchier than the earlier
latent_dim=4/free_bits=0.05 diagnostic run, despite winning on MAE/SSIM/
calibration.

This script doesn't need MLflow or any retraining -- gen_fit_r2 already
exists on disk in every sweep trial's step04 CSV. It averages gen_fit_r2
per run_name (across that run's held-out experiments) and merges it onto
step13_sweep_summary.csv (produced by 13_aggregate_sweep.py -- run that
first) so you can re-rank configs with smoothness included instead of
ignored.

Usage: python 14_add_smoothness_to_sweep.py [--run_prefix cvae_sweep]
Reads: output/step13_sweep_summary.csv, output/step04_gaussian_validation_{run_prefix}*.csv
Outputs: output/step14_sweep_summary_with_smoothness.csv
"""
import argparse
import glob
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_prefix", type=str, default="cvae_sweep")
    args = ap.parse_args()

    summary_path = os.path.join(OUT, "step13_sweep_summary.csv")
    if not os.path.exists(summary_path):
        raise SystemExit(f"{summary_path} not found -- run 13_aggregate_sweep.py first.")
    summary = pd.read_csv(summary_path)

    pattern = os.path.join(OUT, f"step04_gaussian_validation_{args.run_prefix}*.csv")
    files = sorted(glob.glob(pattern))
    print(f"found {len(files)} step04 CSVs matching {pattern}")
    if not files:
        raise SystemExit("no step04 CSVs found -- check --run_prefix and that you're running "
                          "this from Models/cvae/ with the sweep's output/ present.")

    rows = []
    for f in files:
        run_name = os.path.basename(f)[len("step04_gaussian_validation_"):-len(".csv")]
        d = pd.read_csv(f)
        if "gen_fit_r2" not in d.columns:
            print(f"  WARNING: {f} has no gen_fit_r2 column, skipping")
            continue
        rows.append(dict(
            run_name=run_name,
            gen_fit_r2_mean=d["gen_fit_r2"].mean(),
            gen_fit_r2_min=d["gen_fit_r2"].min(),
            n_experiments=len(d),
        ))
    smooth = pd.DataFrame(rows)
    print(f"computed gen_fit_r2 for {len(smooth)} runs "
          f"(mean={smooth.gen_fit_r2_mean.mean():.3f}, "
          f"range {smooth.gen_fit_r2_mean.min():.3f}-{smooth.gen_fit_r2_mean.max():.3f})")

    merged = summary.merge(smooth, on="run_name", how="left")
    missing = merged.gen_fit_r2_mean.isna().sum()
    if missing:
        print(f"WARNING: {missing}/{len(merged)} runs in the summary have no matching "
              f"step04 CSV (likely didn't finish 04_validate_gaussian.py) -- their "
              f"smoothness is unknown, treat with caution")

    out_path = os.path.join(OUT, "step14_sweep_summary_with_smoothness.csv")
    merged.sort_values("width_mae_flashing", na_position="last").to_csv(out_path, index=False)
    print(f"saved {out_path}")

    have_both = merged.dropna(subset=["width_mae_flashing", "gen_fit_r2_mean"])
    print(f"\n{len(have_both)} runs have both MAE and smoothness -- "
          f"top 15 by width_mae_flashing, with gen_fit_r2 shown alongside:")
    cols = ["run_name", "latent_dim", "free_bits", "lr", "batch_size", "embed_dim",
            "width_mae_flashing", "ssim_overall", "calib_ratio_flashing",
            "gen_fit_r2_mean", "gen_fit_r2_min"]
    cols = [c for c in cols if c in have_both.columns]
    print(have_both.sort_values("width_mae_flashing")[cols].head(15).to_string(index=False))

    print("\ntop 15 by gen_fit_r2_mean (smoothest generations), for comparison:")
    print(have_both.sort_values("gen_fit_r2_mean", ascending=False)[cols].head(15).to_string(index=False))

    # is there an actual MAE-vs-smoothness tradeoff, or did we just pick badly?
    corr = have_both[["width_mae_flashing", "gen_fit_r2_mean"]].corr().iloc[0, 1]
    print(f"\ncorrelation(width_mae_flashing, gen_fit_r2_mean) = {corr:.3f} "
          f"(negative = lower MAE tends to come with LOWER smoothness, i.e. a real "
          f"tradeoff; near zero = they're independent and we can pick a config good "
          f"at both without compromise)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from plot_style import set_style, save_figure
    set_style()

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for ld in sorted(have_both.latent_dim.dropna().unique()):
        sub = have_both[have_both.latent_dim == ld]
        ax.scatter(sub.gen_fit_r2_mean, sub.width_mae_flashing, label=f"latent_dim={int(ld)}",
                   alpha=0.7, s=30)
    ax.set_xlabel("gen_fit_r2 (smoothness -- higher = less patchy)")
    ax.set_ylabel("width MAE, flashing [mm] (lower = better)")
    ax.set_title(f"Smoothness vs accuracy tradeoff across the sweep ({args.run_prefix}*, n={len(have_both)})")
    ax.legend()
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, "step14_mae_vs_smoothness.pdf"))
    print("saved step14_mae_vs_smoothness.pdf")


if __name__ == "__main__":
    main()
