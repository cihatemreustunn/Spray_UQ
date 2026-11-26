"""
cvae step 18: a standard binned reliability diagram for uncertainty
calibration, replacing 11_uncertainty_calibration.py's per-experiment line
plots as the paper figure (those remain useful as a diagnostic, but a
reviewer expects the conventional predicted-vs-actual binned plot).

Pools per-z-row (predicted gen_std, actual real_std) pairs across ALL held-
out experiments -- one point per (experiment, z-row), not one point per
experiment -- giving enough points (~n_experiments x ~128 rows) to bin
meaningfully. Bins by predicted (generated) std into equal-count quantile
bins, plots the mean actual (real) std per bin with a shaded IQR band, and
the y=x reference line (perfect calibration). A model that's systematically
overconfident sits above the line (real std exceeds predicted); inflated/
underconfident sits below it.

No PyTorch needed -- reads the per-row CSV 11_uncertainty_calibration.py
now saves (added specifically to feed this script -- rerun 11 first if you
only have the older per-experiment-only CSV from before that change).

Usage: python 18_calibration_reliability.py --run_name cvae_final3_f0
  (repeatable: --run_name cvae_final3_f0 --run_name cvae_final3_f1 ... to
  pool across multiple folds for more points, since each fold only has
  ~10-12 held-out experiments on its own)
Reads: output/step11_calibration_profiles_{run_name}.csv (one or more)
Outputs: output/step18_calibration_reliability.pdf
"""
import argparse
import os


import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", type=str, action="append", required=True,
                     help="repeatable; pools rows across every run_name given")
    ap.add_argument("--n_bins", type=int, default=10)
    args = ap.parse_args()

    dfs = []
    for run_name in args.run_name:
        path = os.path.join(OUT, f"step11_calibration_profiles_{run_name}.csv")
        if not os.path.exists(path):
            print(f"SKIP {run_name}: {path} not found -- rerun 11_uncertainty_calibration.py "
                  f"--run_name {run_name} with the updated script that saves this file")
            continue
        d = pd.read_csv(path)
        d["run_name"] = run_name
        dfs.append(d)
    if not dfs:
        raise SystemExit("no per-row calibration profile CSVs found for the given --run_name(s).")
    df = pd.concat(dfs, ignore_index=True)
    print(f"pooled {len(df)} (real_std, gen_std) row-pairs across {len(dfs)} run(s), "
          f"{df[['batch', 'exp']].drop_duplicates().shape[0]} distinct experiments")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from plot_style import set_style, save_figure
    set_style()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, regime in zip(axes, ["flashing", "non-flashing"]):
        sub = df[df.regime == regime].copy()
        if sub.empty or len(sub) < args.n_bins:
            ax.axis("off")
            ax.set_title(f"{regime}: not enough points")
            continue
        sub["bin"] = pd.qcut(sub.gen_std, q=args.n_bins, duplicates="drop")
        agg = sub.groupby("bin", observed=True).agg(
            pred=("gen_std", "mean"),
            actual_mean=("real_std", "mean"),
            actual_q25=("real_std", lambda x: x.quantile(0.25)),
            actual_q75=("real_std", lambda x: x.quantile(0.75)),
            n=("real_std", "size"),
        ).reset_index(drop=True)

        ax.scatter(sub.gen_std, sub.real_std, s=8, alpha=0.15, color="gray", zorder=1)
        lo, hi = 0, max(sub.gen_std.max(), sub.real_std.max()) * 1.05
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="perfect calibration", zorder=2)
        ax.fill_between(agg.pred, agg.actual_q25, agg.actual_q75, alpha=0.25, zorder=3)
        ax.plot(agg.pred, agg.actual_mean, "o-", lw=2, ms=5, zorder=4, label=f"binned mean ($n_{{bins}}={len(agg)}$)")
        ax.set_xlabel("predicted std (generated)")
        ax.set_ylabel("actual std (real frame-to-frame)")
        ax.set_title(f"{regime} ($n={len(sub)}$ points)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, "step18_calibration_reliability.pdf"))
    print("saved step18_calibration_reliability.pdf")


if __name__ == "__main__":
    main()
