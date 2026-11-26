"""
cvae step 12: per-epoch train/val loss curves, to check whether
training has actually converged by the epoch count used for reporting
(60, so far -- never directly verified).

No PyTorch needed -- reads output/train_history_{run_name}.csv, written by
02_train_conditional_vae_embed.py starting from the version with per-epoch
CSV logging added. Older checkpoints trained before that change have no
history file and can't be back-filled (the per-epoch numbers were only ever
printed to stdout, not saved) -- they need a fresh run to get a curve.

Usage:
  python 12_loss_curves.py --run_name cvae_kfold_f0
  python 12_loss_curves.py --run_name cvae_kfold_f0 --run_name cvae_ld4_beta3e3 ...  (repeatable)

Outputs (output/):
  step12_loss_curves_{run_name}.pdf   per run: train/val recon, KL, total vs epoch
  step12_loss_curves_overlay.pdf      if >1 --run_name given: val recon overlaid
"""
import argparse
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")


def plot_one(run_name, ax_recon, ax_kl, ax_total, warmup_epochs=15):
    from plot_style import tex_safe
    run_name_safe = tex_safe(run_name)
    path = os.path.join(OUT, f"train_history_{run_name}.csv")
    if not os.path.exists(path):
        print(f"SKIP {run_name}: no {os.path.basename(path)} -- rerun training with the "
              f"logging-enabled script to generate one")
        return None
    df_full = pd.read_csv(path)
    has_val = df_full.val_recon.notna().any()
    # epoch 0 (and sometimes 1) is a known artifact: beta~0 and BatchNorm
    # running stats are still essentially untrained, so eval-mode output can
    # be a near-constant blob that coincidentally scores very low weighted-MSE
    # against a mostly-dark background -- not a real optimum. Drop it from the
    # plot/best-epoch search so it doesn't masquerade as the best checkpoint;
    # it's kept in the underlying CSV for the record.
    df = df_full[df_full.epoch >= 2].reset_index(drop=True)

    ax_recon.plot(df.epoch, df.train_recon, "C0-", label="train recon")
    if has_val:
        ax_recon.plot(df.epoch, df.val_recon, "C1-", label="val recon")
    ax_recon.axvline(warmup_epochs, color="gray", ls=":", lw=1, label="KL warm-up ends")
    ax_recon.set_ylabel("reconstruction loss")
    ax_recon.set_title(f"{run_name_safe}: reconstruction (epoch 0-1 omitted, see note)")
    ax_recon.legend()

    ax_kl.plot(df.epoch, df.train_kl, "C0-", label="train KL")
    if has_val:
        ax_kl.plot(df.epoch, df.val_kl, "C1-", label="val KL")
    ax_kl.axvline(warmup_epochs, color="gray", ls=":", lw=1)
    ax_kl.set_yscale("log")
    ax_kl.set_ylabel("KL (nats, summed over latent dims, log scale)")
    ax_kl.set_title(f"{run_name_safe}: KL")
    ax_kl.legend()

    ax_total.plot(df.epoch, df.train_total, "C0-", label="train total (recon+beta*KL)")
    if has_val:
        ax_total.plot(df.epoch, df.val_total, "C1-", label="val total")
    ax_total.axvline(warmup_epochs, color="gray", ls=":", lw=1)
    ax_total.set_xlabel("epoch")
    ax_total.set_ylabel("total loss")
    ax_total.set_title(f"{run_name_safe}: total objective")
    ax_total.legend()

    if has_val:
        best_epoch = int(df.loc[df.val_recon.idxmin(), "epoch"])
        best_val = df.val_recon.min()
        last_val = df.val_recon.iloc[-1]
        n = len(df)
        # crude convergence read: compare val recon over the last 20% of
        # training to the best value seen anywhere -- still improving vs
        # plateaued vs overfitting (val recon rising again after a minimum)
        tail = df.iloc[int(n * 0.8):]
        still_falling = tail.val_recon.iloc[-1] < tail.val_recon.iloc[0] * 0.99
        print(f"{run_name}: {n} epochs logged. best val recon={best_val:.5f} at epoch {best_epoch}, "
              f"final (epoch {int(df.epoch.iloc[-1])}) val recon={last_val:.5f}  "
              f"({'still decreasing' if still_falling else 'flat/plateaued'} over the last 20% of epochs)")
        if best_epoch < n - 1:
            print(f"  -> best val recon was NOT at the final epoch (epoch {best_epoch} of {n-1}) "
                  f"-- possible overfitting past that point, or just noise; check the plot")
    else:
        print(f"{run_name}: {len(df)} epochs logged, no_holdout run (no val curve)")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", type=str, action="append", required=True,
                     help="repeatable; one panel-set per run_name")
    ap.add_argument("--warmup_epochs", type=int, default=15)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from plot_style import set_style, tex_safe, save_figure
    set_style()

    dfs = {}
    for run_name in args.run_name:
        fig, (ax_r, ax_k, ax_t) = plt.subplots(3, 1, figsize=(7, 10), sharex=True)
        df = plot_one(run_name, ax_r, ax_k, ax_t, args.warmup_epochs)
        if df is None:
            plt.close(fig)
            continue
        fig.tight_layout()
        out_path = os.path.join(OUT, f"step12_loss_curves_{run_name}.pdf")
        save_figure(fig, out_path)
        plt.close(fig)
        print(f"saved {out_path}")
        dfs[run_name] = df

    if len(dfs) > 1:
        fig, ax = plt.subplots(figsize=(8, 5))
        for run_name, df in dfs.items():
            if df.val_recon.notna().any():
                ax.plot(df.epoch, df.val_recon, label=tex_safe(run_name))
        ax.axvline(args.warmup_epochs, color="gray", ls=":", lw=1, label="KL warm-up ends")
        ax.set_xlabel("epoch")
        ax.set_ylabel("val reconstruction loss")
        ax.set_title("val reconstruction loss across runs")
        ax.legend()
        fig.tight_layout()
        out_path = os.path.join(OUT, "step12_loss_curves_overlay.pdf")
        save_figure(fig, out_path)
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()
