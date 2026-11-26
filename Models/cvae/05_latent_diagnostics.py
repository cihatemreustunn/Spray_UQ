"""
cvae step 5: latent-space diagnostics. Run LOCALLY (needs PyTorch).

1. Active-units analysis: average per-dimension KL divergence (encoder mu/
   logvar vs N(0,1) prior) over the whole dataset, WITHOUT the free-bits
   floor applied (that's a training-time clamp, not a diagnostic). Dims
   sitting near 0 nats have collapsed to the prior (unused); dims with
   non-trivial KL are doing real work. Directly justifies (or challenges)
   the latent_dim=12 choice -- if only e.g. 5 of 12 are active, the
   architecture has more capacity than the data needs.

2. PCA of per-experiment mean latent code (mu averaged over that
   experiment's frames), colored by regime and sized by diameter. If z
   clusters cleanly by regime, that means the "residual texture" latent is
   leaking condition information the embedding pathway should already be
   carrying alone -- worth knowing either way.

Usage: python 05_latent_diagnostics.py --run_name cvae_embed_v2_15mm
Outputs (output/): step05_active_units_{run_name}.pdf/.csv,
                    step05_latent_pca_{run_name}.pdf/_scores.csv,
                    step05_pdf_active_dims_{run_name}.pdf
(filenames include run_name -- previously didn't, so re-running this for a
different checkpoint silently overwrote the prior run's diagnostics; fixed
so multiple runs/sweep trials can be compared side by side.)
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
FRAMES_DIR = os.path.join(HERE, "frames_z15mm")
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)

# repo root on sys.path so `sprayvae` imports regardless of where this script
# was launched from (not needed after `pip install -e .`).
import sys as _sys  # noqa: E402
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in _sys.path:
    _sys.path.insert(0, _REPO)
import sprayvae as cvae_mod
from sprayvae import load_checkpoint  # noqa: E402  # noqa: E402  (drop-in for the old importlib module object)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", type=str, default="cvae_embed_v2_15mm")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = os.path.join(HERE, "checkpoints", args.run_name, "last.pt")
    ck = load_checkpoint(ckpt_path, device=device)
    model = ck.build_model(device)
    model.eval()
    cond_mean, cond_std = ck.cond_mean, ck.cond_std
    val_exps = set(ck.val_exps)
    print(f"loaded {ckpt_path}, epoch {ck.meta.epoch}, latent_dim={model.latent_dim}")

    nd = cvae_mod.load_nondim().set_index(["batch", "exp"])
    all_exps = sorted({tuple(map(int, os.path.splitext(f)[0][1:].split("_n")))
                        for f in os.listdir(FRAMES_DIR) if f.startswith("b")})

    kl_sum = np.zeros(model.latent_dim)
    n_frames_total = 0
    per_exp_mu = {}
    per_exp_brightness = {}
    mu_samples = []       # subsampled per-frame mu, for aggregate-posterior PDF plots
    regime_samples = []

    with torch.no_grad():
        for (b, e) in all_exps:
            arr = np.load(os.path.join(FRAMES_DIR, f"b{b}_n{e}.npy")).astype(np.float32) / 255.0
            cond_raw = nd.loc[(b, e), cvae_mod.COND_COLS].values.astype(np.float32)
            cond_n = ((cond_raw - cond_mean) / cond_std).astype(np.float32)
            ims = torch.from_numpy(arr[:, None]).to(device)
            conds = torch.from_numpy(cond_n[None]).to(device).repeat(ims.shape[0], 1)
            mu, logvar = model.encode(ims, conds)
            mu_np, logvar_np = mu.cpu().numpy(), logvar.cpu().numpy()
            kl_dim = -0.5 * (1 + logvar_np - mu_np ** 2 - np.exp(logvar_np))  # (n, latent_dim), no free-bits clamp
            kl_sum += kl_dim.sum(axis=0)
            n_frames_total += ims.shape[0]
            per_exp_mu[(b, e)] = mu_np.mean(axis=0)
            per_exp_brightness[(b, e)] = arr.mean()

            regime = "flashing" if nd.loc[(b, e)].excluded == 0 else "non-flashing"
            mu_samples.append(mu_np[::5])  # every 5th frame, keeps the histogram light
            regime_samples += [regime] * mu_np[::5].shape[0]

    kl_mean = kl_sum / n_frames_total
    mu_samples = np.concatenate(mu_samples, axis=0)
    regime_samples = np.array(regime_samples)
    active = kl_mean > 0.01  # nats; dims near 0 have collapsed to the prior
    print("\nper-dimension mean KL (nats), no free-bits floor:")
    for i, k in enumerate(kl_mean):
        print(f"  dim {i:2d}: {k:.4f}  {'ACTIVE' if active[i] else 'collapsed'}")
    print(f"\n{active.sum()} / {model.latent_dim} dimensions active (KL > 0.01 nats)")

    pd.DataFrame({"dim": np.arange(model.latent_dim), "kl_mean": kl_mean, "active": active}) \
        .to_csv(os.path.join(OUT, f"step05_active_units_{args.run_name}.csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from plot_style import set_style, tex_safe, save_figure
    set_style()
    run_name_safe = tex_safe(args.run_name)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(np.arange(model.latent_dim), kl_mean,
           color=["tab:green" if a else "tab:gray" for a in active])
    ax.axhline(0.01, color="k", ls="--", lw=1, label="active threshold")
    ax.set_xlabel("latent dimension")
    ax.set_ylabel("mean KL [nats]")
    ax.set_title(f"Active-units analysis [{run_name_safe}]: {active.sum()}/{model.latent_dim} active")
    ax.legend()
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, f"step05_active_units_{args.run_name}.pdf"))

    # ---- PCA of per-experiment mean mu ----
    exps = list(per_exp_mu.keys())
    M = np.stack([per_exp_mu[k] for k in exps])  # (n_exp, latent_dim)
    Mc = M - M.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Mc, full_matrices=False)
    pcs = Mc @ Vt[:2].T
    var_ratio = (S[:2] ** 2) / (S ** 2).sum()

    fig, ax = plt.subplots(figsize=(7, 6))
    for (b, e), (x, y) in zip(exps, pcs):
        r = nd.loc[(b, e)]
        c = "tab:red" if r.excluded == 0 else "tab:blue"
        marker = {0.2: "o", 0.3: "s", 0.4: "^"}.get(round(float(r.d_mm), 1), "o")
        held = (b, e) in val_exps
        ax.scatter(x, y, color=c, marker=marker, s=90 if held else 50,
                   edgecolors="k" if held else "none", linewidths=1.2, alpha=0.85)
        ax.annotate(f"{e}", (x, y), xytext=(3, 3), textcoords="offset points")
    for c, lab in [("tab:red", "flashing"), ("tab:blue", "non-flashing")]:
        ax.scatter([], [], color=c, label=lab)
    for m, lab in [("o", "d=0.2"), ("s", "d=0.3"), ("^", "d=0.4")]:
        ax.scatter([], [], color="gray", marker=m, label=lab)
    ax.scatter([], [], facecolors="none", edgecolors="k", linewidths=1.2, s=90, label="held-out (this run)")
    # $\\%$, not a bare %: a bare percent is a LaTeX COMMENT under
    # text.usetex=True and silently truncates the label at that point.
    ax.set_xlabel(f"PC1 ({100 * var_ratio[0]:.0f}$\\%$ var)")
    ax.set_ylabel(f"PC2 ({100 * var_ratio[1]:.0f}$\\%$ var)")
    ax.set_title(f"PCA of per-experiment mean latent code [{run_name_safe}]")
    ax.legend(loc="best")
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, f"step05_latent_pca_{args.run_name}.pdf"))

    # ---- what does PC1/PC2 actually correlate with? quantitative, not just eyeballing ----
    pca_rows = []
    for (b, e), (x, y) in zip(exps, pcs):
        r = nd.loc[(b, e)]
        pca_rows.append(dict(batch=b, exp=e, PC1=x, PC2=y, d_mm=r.d_mm, Ja_PZ=r.Ja_PZ, Oh=r.Oh,
                              regime=("flashing" if r.excluded == 0 else "non-flashing"),
                              mean_brightness=per_exp_brightness[(b, e)],
                              held_out=(b, e) in val_exps))
    pca_df = pd.DataFrame(pca_rows)
    pca_df.to_csv(os.path.join(OUT, f"step05_latent_pca_scores_{args.run_name}.csv"), index=False)
    print("\nPC1/PC2 correlation with physical/image quantities (across all 42 experiments):")
    for col in ["Ja_PZ", "Oh", "d_mm", "mean_brightness"]:
        c1 = np.corrcoef(pca_df.PC1, pca_df[col])[0, 1]
        c2 = np.corrcoef(pca_df.PC2, pca_df[col])[0, 1]
        print(f"  {col:16s}  corr(PC1)={c1:+.2f}   corr(PC2)={c2:+.2f}")
    # within flashing only, since d/regime dominates the full-dataset correlation
    fl = pca_df[pca_df.regime == "flashing"]
    print("  within flashing only:")
    for col in ["Ja_PZ", "Oh", "d_mm", "mean_brightness"]:
        c1 = np.corrcoef(fl.PC1, fl[col])[0, 1]
        print(f"    {col:14s}  corr(PC1)={c1:+.2f}")

    # ---- aggregate-posterior PDF vs prior N(0,1), for the two most-active dims ----
    top2 = np.argsort(kl_mean)[::-1][:2]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    xs = np.linspace(-4, 4, 200)
    prior_pdf = np.exp(-xs ** 2 / 2) / np.sqrt(2 * np.pi)
    for ax, d in zip(axes, top2):
        for regime, c in [("flashing", "tab:red"), ("non-flashing", "tab:blue")]:
            vals = mu_samples[regime_samples == regime, d]
            ax.hist(vals, bins=40, density=True, alpha=0.45, color=c, label=regime)
        ax.plot(xs, prior_pdf, "k--", lw=1.5, label="prior N(0,1)")
        ax.set_title(f"dim {d}  (mean KL={kl_mean[d]:.3f} nats)")
        ax.set_xlabel("mu")
        ax.legend()
    fig.suptitle(f"Aggregate posterior vs prior, most-active dims [{run_name_safe}]\n"
                 f"(samples are encoder means over real frames, colored by regime)")
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, f"step05_pdf_active_dims_{args.run_name}.pdf"))

    print(f"\nsaved step05_active_units_{args.run_name}.csv/.pdf, "
          f"step05_latent_pca_{args.run_name}.pdf/_scores.csv, "
          f"step05_pdf_active_dims_{args.run_name}.pdf")

    mlflow_run = cvae_mod.mlflow_start_or_resume(args.run_name)
    if mlflow_run:
        import mlflow
        mlflow.log_metric("active_units", int(active.sum()))
        mlflow.log_metric("active_units_frac", float(active.sum()) / model.latent_dim)
        mlflow.log_artifact(os.path.join(OUT, f"step05_active_units_{args.run_name}.pdf"))
        mlflow.end_run()
        print(f"mlflow: logged active_units ({int(active.sum())}/{model.latent_dim}) to run '{args.run_name}'")


if __name__ == "__main__":
    main()
