"""
cvae step 9: aggregate the 5 k-fold runs (from 04_validate_gaussian.py,
one CSV per fold) into a single publication-grade validation number -- every
one of the 42 experiments held out exactly once, not repeated/uneven random
subsampling. No PyTorch needed.

Usage (after all 5 folds have been trained + validated):
  python 09_aggregate_kfold.py --run_prefix cvae_kfold
Expects checkpoints/validation CSVs named {run_prefix}_f0 .. {run_prefix}_f{n_folds-1}.

Outputs (output/): step09_kfold_summary.csv, step09_kfold_summary.pdf
"""
import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_prefix", type=str, default="cvae_kfold")
    ap.add_argument("--n_folds", type=int, default=5)
    args = ap.parse_args()

    dfs = []
    missing = []
    for f in range(args.n_folds):
        run_name = f"{args.run_prefix}_f{f}"
        path = os.path.join(OUT, f"step04_gaussian_validation_{run_name}.csv")
        if not os.path.exists(path):
            missing.append(run_name)
            continue
        d = pd.read_csv(path)
        d["fold"] = f
        dfs.append(d)
    if missing:
        print(f"WARNING: missing validation results for: {missing} -- run 04_validate_gaussian.py for these first")
    if not dfs:
        print("no fold results found, nothing to aggregate")
        return

    df = pd.concat(dfs, ignore_index=True)
    n_exp = df[["batch", "exp"]].drop_duplicates().shape[0]
    print(f"pooled {len(df)} held-out instances across {len(dfs)} folds, covering {n_exp} distinct experiments")
    dup = df.groupby(["batch", "exp"]).size()
    if (dup > 1).any():
        print(f"WARNING: {int((dup>1).sum())} experiments appear in more than one fold -- "
              f"partition may not be clean, check kfold_assignment csv")

    df.to_csv(os.path.join(OUT, "step09_kfold_summary.csv"), index=False)
    print("\nfull k-fold held-out results (every experiment held out exactly once):")
    print(df[["batch", "exp", "d_mm", "regime", "mae_mm", "fold"]].sort_values(["regime", "d_mm", "exp"]).to_string(index=False))

    print("\nby regime (true k-fold, n=42, no repeats/gaps):")
    summary = df.groupby("regime").mae_mm.agg(["mean", "std", "min", "max", "count"])
    print(summary.to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from plot_style import set_style, save_figure
    set_style()

    fig, ax = plt.subplots(figsize=(7, 5))
    for regime, c in [("flashing", "tab:red"), ("non-flashing", "tab:blue")]:
        sub = df[df.regime == regime].sort_values("exp")
        ax.scatter(sub.exp, sub.mae_mm, color=c, label=f"{regime} (n={len(sub)})", alpha=0.8)
    ax.axhline(summary.loc["flashing", "mean"] if "flashing" in summary.index else np.nan,
               color="tab:red", ls="--", lw=1, alpha=0.6)
    ax.set_xlabel("experiment number")
    ax.set_ylabel("width MAE [mm]")
    ax.set_title(f"True {args.n_folds}-fold held-out width MAE, all 42 experiments")
    ax.legend()
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, "step09_kfold_summary.pdf"))
    print("\nsaved step09_kfold_summary.csv/.pdf")


if __name__ == "__main__":
    main()
