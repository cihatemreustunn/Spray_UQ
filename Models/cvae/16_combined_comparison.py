"""
cvae step 16: the single "does this work" comparison figure for the paper --
baseline vs. established width correlation vs. VAE, width MAE by regime,
in one figure instead of three separate ones (07's baseline comparison,
08's correlation comparison, and the implicit "VAE alone" numbers scattered
across both). Per-experiment points are shown too (not just the mean), so
the spread is visible, not just a bar height.

The correlation only applies to the flashing regime (it was never fit for
non-flashing sprays), so the non-flashing panel only has two methods
(baseline, VAE) -- shown as a real gap, not papered over.

Reuses 08_compare_to_correlation.py's own LOEO correlation fit (imported as
a module, not reimplemented here) so there's exactly one place that logic
lives -- same pattern already used elsewhere in this repo for
02_train_conditional_vae_embed.py.

No PyTorch needed -- run this after 07_baseline_and_scatter.py and
09_aggregate_kfold.py have produced their CSVs (08's own import handles
its own prerequisites).

Usage: python 16_combined_comparison.py
Reads: output/step07_baseline_vs_model.csv (via 07), plus whatever
  08_compare_to_correlation.py reads (step09_kfold_summary.csv,
  step01_width_stats_z15mm.csv, nondim_full.csv)
Outputs: output/step16_combined_comparison.pdf
"""
import importlib.util
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")


def main():
    b7_path = os.path.join(OUT, "step07_baseline_vs_model.csv")
    if not os.path.exists(b7_path):
        raise SystemExit(f"{b7_path} not found -- run 07_baseline_and_scatter.py first.")
    b7 = pd.read_csv(b7_path)

    # import 08 as a module rather than reimplementing its LOEO correlation
    # fit -- this also runs 08's own prints/figure as a side effect, same
    # tradeoff already accepted elsewhere in this repo (e.g. every script
    # that imports 02_train_conditional_vae_embed.py this way).
    print("--- running 08_compare_to_correlation.py's LOEO fit (imported as a module) ---")
    spec = importlib.util.spec_from_file_location("compare_to_corr", os.path.join(HERE, "08_compare_to_correlation.py"))
    corr_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(corr_mod)
    print("--- done, back to step16 ---\n")

    corr = corr_mod.merged.rename(columns={"seed": "fold"})[["batch", "exp", "fold", "corr_mae_mm"]]
    df = b7.merge(corr, on=["batch", "exp", "fold"], how="left")  # NaN corr_mae_mm for non-flashing, expected

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from plot_style import set_style, PALETTE, save_figure
    set_style()

    regimes = ["flashing", "non-flashing"]
    methods_by_regime = {
        "flashing": [("baseline_mae_mm", "baseline"), ("corr_mae_mm", "correlation"), ("model_mae_mm", "VAE")],
        "non-flashing": [("baseline_mae_mm", "baseline"), ("model_mae_mm", "VAE")],
    }
    rng = np.random.RandomState(0)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), sharey=False)
    for ax, regime in zip(axes, regimes):
        sub = df[df.regime == regime]
        methods = methods_by_regime[regime]
        box_data = [sub[col].dropna().values for col, _ in methods]
        bp = ax.boxplot(box_data, positions=range(len(methods)), widths=0.5,
                         showfliers=False, patch_artist=True)
        for patch, color in zip(bp["boxes"], PALETTE):
            patch.set_facecolor(color)
            patch.set_alpha(0.35)
        for i, (col, _) in enumerate(methods):
            vals = sub[col].dropna().values
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(np.full(len(vals), i) + jitter, vals, color=PALETTE[i], s=22, alpha=0.75, zorder=3)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([m[1] for m in methods])
        ax.set_ylabel("width MAE [mm]")
        ax.set_title(f"{regime} ($n={len(sub)}$ held-out instances)")
        for i, (col, _) in enumerate(methods):
            m = sub[col].mean()
            ax.annotate(f"{m:.2f}", (i, ax.get_ylim()[1] * 0.97), ha="center", va="top", fontsize=9,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, "step16_combined_comparison.pdf"))
    print("saved step16_combined_comparison.pdf")

    print("\nmean MAE by method and regime:")
    for regime in regimes:
        sub = df[df.regime == regime]
        for col, name in methods_by_regime[regime]:
            print(f"  {regime:13s} {name:12s} mean={sub[col].mean():.3f}mm  n={sub[col].notna().sum()}")


if __name__ == "__main__":
    main()
