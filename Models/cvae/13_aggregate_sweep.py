"""
cvae step 13: aggregate a hyperparameter sweep (run_sweep.py) into one
comparison table + plots, pulling params and metrics directly from MLflow
rather than re-parsing scattered per-run CSVs -- this is exactly what the
SQLite-backed tracking store was set up for.

No PyTorch needed (only the mlflow client) -- safe to run anywhere.

Reads: every MLflow run in the "cvae" experiment whose tags.run_name
starts with --run_prefix (default "cvae_sweep", matching run_sweep.py).
For each: params (latent_dim, free_bits, lr, batch_size, embed_dim) and
the LATEST value of every logged metric (train/val recon+kl from
training, width_mae_{regime} from 04, active_units(+frac) from 05,
ssim_{regime}/ssim_overall from 06, calib_ratio_{regime}/
calib_profile_corr_{regime} from 11).

Usage: python 13_aggregate_sweep.py [--run_prefix cvae_sweep]
Outputs (output/): step13_sweep_summary.csv, step13_sweep_scatter.pdf
"""
import argparse
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)

# repo root on sys.path so `sprayvae` imports regardless of where this script
# was launched from (not needed after `pip install -e .`).
import sys as _sys  # noqa: E402
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in _sys.path:
    _sys.path.insert(0, _REPO)
import sprayvae as cvae_mod  # noqa: E402  (drop-in for the old importlib module object)

PARAM_COLS = ["latent_dim", "free_bits", "lr", "batch_size", "embed_dim", "epochs", "fold"]
METRIC_COLS = [
    "train_recon", "train_kl", "val_recon", "val_kl",
    "width_mae_flashing", "width_mae_non-flashing",
    "active_units", "active_units_frac",
    "ssim_flashing", "ssim_non-flashing", "ssim_overall",
    "calib_ratio_flashing", "calib_ratio_non-flashing",
    "calib_profile_corr_flashing", "calib_profile_corr_non-flashing",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_prefix", type=str, default="cvae_sweep")
    args = ap.parse_args()

    if not cvae_mod.HAS_MLFLOW:
        raise SystemExit("mlflow isn't installed (pip install mlflow) -- required to aggregate a sweep.")

    import mlflow
    mlflow.set_tracking_uri(cvae_mod.MLFLOW_TRACKING_URI)
    client = mlflow.tracking.MlflowClient()
    exp = client.get_experiment_by_name("cvae")
    if exp is None:
        raise SystemExit("no 'cvae' experiment found in the MLflow store yet -- run some training first.")

    runs = client.search_runs(
        exp.experiment_id,
        filter_string=f"tags.run_name LIKE '{args.run_prefix}%'",
        max_results=5000,
    )
    print(f"found {len(runs)} runs tagged run_name LIKE '{args.run_prefix}%'")

    rows = []
    for r in runs:
        run_name = r.data.tags.get("run_name", r.info.run_id)
        row = {"run_name": run_name, "status": r.info.status}
        for p in PARAM_COLS:
            row[p] = r.data.params.get(p)
        for m in METRIC_COLS:
            row[m] = r.data.metrics.get(m)
        rows.append(row)

    df = pd.DataFrame(rows)
    # numeric coercion -- mlflow params are logged as strings
    for c in ["latent_dim", "free_bits", "lr", "batch_size", "embed_dim", "epochs", "fold"] + METRIC_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    out_csv = os.path.join(OUT, "step13_sweep_summary.csv")
    df.sort_values("width_mae_flashing", na_position="last").to_csv(out_csv, index=False)
    print(f"saved {out_csv} ({len(df)} rows)")

    have_mae = df.dropna(subset=["width_mae_flashing"])
    print(f"\n{len(have_mae)}/{len(df)} runs have a width_mae_flashing value "
          f"(others: training/04 not finished, or failed -- check sweep_run_log.csv / sweep_logs/)")
    if not have_mae.empty:
        print("\ntop 10 by width_mae_flashing (lower = better):")
        cols = ["run_name", "latent_dim", "free_bits", "lr", "batch_size", "embed_dim",
                "width_mae_flashing", "active_units_frac", "ssim_overall",
                "calib_ratio_flashing"]
        cols = [c for c in cols if c in have_mae.columns]
        print(have_mae.sort_values("width_mae_flashing")[cols].head(10).to_string(index=False))

    if have_mae.empty:
        print("\nnothing to plot yet.")
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from plot_style import set_style, save_figure
    set_style()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for ax, xcol, xlabel in zip(axes, ["latent_dim", "free_bits", "lr"],
                                 ["latent_dim", "free_bits", "learning rate"]):
        for ld in sorted(have_mae.latent_dim.dropna().unique()):
            sub = have_mae[have_mae.latent_dim == ld]
            ax.scatter(sub[xcol], sub.width_mae_flashing, label=f"latent_dim={int(ld)}", alpha=0.6, s=25)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("width MAE, flashing [mm]")
        if xcol == "lr":
            ax.set_xscale("log")
    axes[0].legend()
    fig.suptitle(f"Sweep results: width MAE vs hyperparameters ({args.run_prefix}*, fold 0, n={len(have_mae)})")
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, "step13_sweep_scatter.pdf"))
    print("\nsaved step13_sweep_scatter.pdf")

    # MAE vs SSIM tradeoff -- is the best-MAE config also visually clean, or a tradeoff?
    if "ssim_overall" in have_mae.columns and have_mae.ssim_overall.notna().any():
        fig, ax = plt.subplots(figsize=(6, 5))
        sc = ax.scatter(have_mae.ssim_overall, have_mae.width_mae_flashing,
                         c=have_mae.latent_dim, cmap="viridis", s=30, alpha=0.7)
        fig.colorbar(sc, label="latent_dim")
        ax.set_xlabel("SSIM(real avg, generated mean), overall")
        ax.set_ylabel("width MAE, flashing [mm]")
        ax.set_title("Accuracy vs image-match tradeoff across the sweep")
        fig.tight_layout()
        save_figure(fig, os.path.join(OUT, "step13_sweep_mae_vs_ssim.pdf"))
        print("saved step13_sweep_mae_vs_ssim.pdf")


if __name__ == "__main__":
    main()
