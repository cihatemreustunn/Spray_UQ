"""
cvae step 17: pack all four sweep-quality axes (accuracy, smoothness,
calibration, image-match) into ONE figure instead of the separate
13_aggregate_sweep.py (MAE vs. hyperparameters) and
14_add_smoothness_to_sweep.py (MAE vs. smoothness) scatter plots.

x = gen_fit_r2 (smoothness, higher = less patchy)
y = width_mae_flashing (accuracy, lower = better)
color = calib_ratio_flashing, diverging around 1.0 (the calibration
  ideal) so overconfident (<1) and underconfident (>1) configs are visually
  distinguishable at a glance, not just different shades of one color
size = ssim_overall (image-match quality, bigger = better)

This is the figure that actually shows WHY a winning config won -- e.g.
the current best (latent_dim=5, free_bits=0.02) needs to visibly be near
the top on all four axes at once (small MAE, high smoothness, near-white
color, large marker), not just win on the one axis another figure happened
to plot.

No PyTorch/MLflow needed -- reads the CSV 14_add_smoothness_to_sweep.py
already produces (run that first, which itself needs 13_aggregate_sweep.py
run first -- see those scripts' docstrings).

Usage: python 17_sweep_quality_combined.py [--run_prefix cvae_sweep] [--highlight RUN_NAME]
Reads: output/step14_sweep_summary_with_smoothness.csv
Outputs: output/step17_sweep_quality_combined.pdf
"""
import argparse
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_prefix", type=str, default="cvae_sweep",
                     help="only used to label the figure -- the CSV itself already has "
                          "whatever run_prefix 14_add_smoothness_to_sweep.py was run with")
    ap.add_argument("--highlight", type=str, default=None,
                     help="run_name to mark with a star (e.g. the config you're about to "
                          "promote to production) -- defaults to the best width_mae_flashing")
    args = ap.parse_args()

    path = os.path.join(OUT, "step14_sweep_summary_with_smoothness.csv")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found -- run 13_aggregate_sweep.py then "
                          f"14_add_smoothness_to_sweep.py first.")
    df = pd.read_csv(path)
    need = ["width_mae_flashing", "gen_fit_r2_mean", "calib_ratio_flashing", "ssim_overall"]
    df = df.dropna(subset=need)
    print(f"{len(df)} runs have all four metrics (width_mae_flashing, gen_fit_r2_mean, "
          f"calib_ratio_flashing, ssim_overall)")
    if df.empty:
        raise SystemExit("nothing to plot -- no runs have all four metrics populated.")

    highlight = args.highlight or df.loc[df.width_mae_flashing.idxmin(), "run_name"]
    print(f"highlighting: {highlight}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from plot_style import set_style, tex_safe, save_figure
    set_style()

    # size = SSIM, linearly mapped to marker area between 25 and 220 pt^2
    s_lo, s_hi = 25, 220
    ssim_norm = (df.ssim_overall - df.ssim_overall.min()) / (df.ssim_overall.max() - df.ssim_overall.min() + 1e-12)
    sizes = s_lo + ssim_norm * (s_hi - s_lo)

    # color = calibration ratio, diverging around the 1.0 ideal
    vmin, vmax = df.calib_ratio_flashing.min(), df.calib_ratio_flashing.max()
    vmin, vmax = min(vmin, 0.9), max(vmax, 1.1)  # always show at least a little of both sides of 1.0
    norm = TwoSlopeNorm(vmin=vmin, vcenter=1.0, vmax=vmax)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    sc = ax.scatter(df.gen_fit_r2_mean, df.width_mae_flashing, c=df.calib_ratio_flashing,
                     s=sizes, cmap="coolwarm", norm=norm, alpha=0.8, edgecolors="k", linewidths=0.4)
    fig.colorbar(sc, ax=ax, label="calibration ratio (1.0 = ideal)")

    hi = df[df.run_name == highlight]
    if not hi.empty:
        ax.scatter(hi.gen_fit_r2_mean, hi.width_mae_flashing, s=350, marker="*",
                   facecolors="none", edgecolors="black", linewidths=1.5, zorder=5)
        ax.annotate(tex_safe(highlight), (hi.gen_fit_r2_mean.iloc[0], hi.width_mae_flashing.iloc[0]),
                    xytext=(8, 8), textcoords="offset points", fontsize=9)

    ax.set_xlabel("$\\mathrm{gen\\_fit\\_r2}$ (smoothness, higher = less patchy)")
    ax.set_ylabel("width MAE, flashing [mm] (lower = better)")
    ax.set_title(f"Sweep quality across all four axes ({tex_safe(args.run_prefix)}*, n={len(df)})")

    # marker-size legend for SSIM, since matplotlib has no automatic one
    for ssim_val, label_frac in [(df.ssim_overall.min(), 0.0), (df.ssim_overall.mean(), 0.5), (df.ssim_overall.max(), 1.0)]:
        ax.scatter([], [], s=s_lo + label_frac * (s_hi - s_lo), color="gray", alpha=0.6,
                   edgecolors="k", linewidths=0.4, label=f"SSIM={ssim_val:.2f}")
    ax.legend(title="marker size", loc="upper right", labelspacing=1.3, fontsize=8)

    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, "step17_sweep_quality_combined.pdf"))
    print("saved step17_sweep_quality_combined.pdf")


if __name__ == "__main__":
    main()
