"""cvae step 20: does the differentiable width estimator measure the same thing
as the validated Gaussian fit?

RUN THIS BEFORE ANY PHYSICS-INFORMED TRAINING.

The residual head's target is `frame_width - experiment_mean_width`, both
measured with sprayvae.physics.row_widths. Those numbers only mean something if
that estimator tracks the Gaussian fits in step01_width_stats_z15mm.csv -- the
gold standard behind every reported MAE. If it does not,
the physics terms optimise a quantity the paper never reports.

The two are NOT expected to match exactly: the gold standard fits at native
camera resolution with an R^2 >= 0.80 gate, this integrates every row of the
128x128 resample. What is required is a CONSISTENT scale factor, because the
target is a difference of two widths measured the same way, so a constant
factor cancels and a varying one does not. The verdict is driven by the spread
of the per-experiment ratio, not by its distance from 1.0.

Exits non-zero on failure, so it can gate a Slurm chain.

Usage:
  python 20_physics_stats_sanity.py
  python 20_physics_stats_sanity.py --no_cache      # recompute, ignore any cache
"""
import argparse
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys

import numpy as np
import pandas as pd

# repo root on sys.path so `sprayvae` imports regardless of where this script
# was launched from (not needed after `pip install -e .`).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sprayvae import OUT_DIR, compute_physics_stats  # noqa: E402
from sprayvae.diagnostics import (  # noqa: E402
    format_agreement_report,
    width_estimator_agreement,
)
from sprayvae.paths import FRAMES_DIR  # noqa: E402

GOLD_CSV = os.path.join(OUT_DIR, "step01_width_stats_z15mm.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z_min_mm", type=float, default=0.5,
                     help="near-nozzle cut, matched to the correlation fits")
    ap.add_argument("--no_cache", action="store_true",
                     help="recompute the width statistics instead of reading the cache")
    args = ap.parse_args()

    if not os.path.isdir(FRAMES_DIR):
        sys.exit(f"frames not found: {FRAMES_DIR}\n"
                 f"rebuild with 00_build_frames_all.py then 00_build_frames_z15mm_batch3.py")
    if not os.path.exists(GOLD_CSV):
        sys.exit(f"gold-standard widths not found: {GOLD_CSV}\n"
                 f"generate them with 01_width_stats_z15mm.py")

    keys = sorted(tuple(map(int, os.path.splitext(f)[0][1:].split("_n")))
                  for f in os.listdir(FRAMES_DIR) if f.startswith("b") and f.endswith(".npy"))
    cache = None if args.no_cache else os.path.join(OUT_DIR, "physics_width_stats.csv")
    print(f"measuring {len(keys)} experiments with physics.row_widths "
          f"({'no cache' if args.no_cache else 'cache: ' + os.path.basename(cache)}) ...")
    stats = compute_physics_stats(keys, cache_path=cache)

    gold = pd.read_csv(GOLD_CSV)
    per_exp, summary = width_estimator_agreement(stats, gold, z_min_mm=args.z_min_mm)

    out_csv = os.path.join(OUT_DIR, "step20_width_estimator_agreement.csv")
    per_exp.to_csv(out_csv, index=False)

    print()
    print(per_exp.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()
    print(format_agreement_report(per_exp, summary))
    print(f"\nwrote {out_csv}")

    # Best-effort, same pattern as the scipy.optimize and mlflow fallbacks
    # elsewhere in this repo: the verdict and the CSV are the result, and a
    # missing plotting dependency must not be able to mask either of them or
    # flip the exit code a Slurm chain is gating on.
    if len(per_exp) >= 2:
        try:
            _plot(per_exp, summary)
        except Exception as e:  # noqa: BLE001
            print(f"(plot skipped: {type(e).__name__}: {e})")

    sys.exit(0 if summary["passed"] else 1)


def _plot(per_exp, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        from plot_style import set_style, save_figure
        set_style()
    except ImportError:
        def save_figure(fig, path, **kw):  # plain fallback: still a 300-DPI PDF
            fig.savefig(os.path.splitext(path)[0] + ".pdf", dpi=300, **kw)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    ok = ~per_exp.is_outlier
    lo = 0
    hi = max(per_exp.gold_mm.max(), per_exp.soft_mm.max()) * 1.1
    ax1.plot([lo, hi], [lo, hi], "k--", lw=1, label="1:1")
    k = summary["ratio_mean"]
    ax1.plot([lo, hi], [lo * k, hi * k], color="tab:blue", lw=1,
              label=f"fitted factor {k:.3f}")
    ax1.scatter(per_exp.gold_mm[ok], per_exp.soft_mm[ok], s=45, c="tab:blue", alpha=0.8)
    if (~ok).any():
        ax1.scatter(per_exp.gold_mm[~ok], per_exp.soft_mm[~ok], s=70, c="tab:red",
                     marker="x", label="outlier")
        for r in per_exp[~ok].itertuples():
            ax1.annotate(f"n{r.exp}", (r.gold_mm, r.soft_mm), xytext=(4, 4),
                          textcoords="offset points", color="tab:red")
    ax1.set_xlabel("gold-standard Gaussian fit  W_mean [mm]")
    ax1.set_ylabel("physics.row_widths  W_mean [mm]")
    ax1.set_title("per-experiment mean width")
    ax1.legend()

    ax2.axhline(summary["ratio_mean"], color="tab:blue", lw=1,
                 label=f"mean {summary['ratio_mean']:.3f}")
    ax2.scatter(range(len(per_exp)), per_exp.ratio,
                 c=np.where(per_exp.is_outlier, "tab:red", "tab:blue"), s=40)
    ax2.set_xlabel("experiment index")
    ax2.set_ylabel("ratio  row_widths / gold")
    ax2.set_title(f"ratio spread: CV = {summary['ratio_cv']:.4f} "
                   f"(limit {summary['thresholds']['max_ratio_cv']})")
    ax2.legend()

    fig.tight_layout()
    path = os.path.join(OUT_DIR, "step20_width_estimator_agreement.pdf")
    save_figure(fig, path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
