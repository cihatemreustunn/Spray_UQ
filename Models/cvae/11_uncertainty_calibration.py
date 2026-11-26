"""
cvae step 11: uncertainty CALIBRATION check, not just plausibility.
Run LOCALLY (needs PyTorch).

Earlier (step 06) we looked at WHERE generated sample-to-sample variance
concentrates (shear layer vs core) and it looked physically sensible. This
script checks the MAGNITUDE: does the generated per-pixel std across K
samples match the REAL per-pixel std across that experiment's own 501
frames (true frame-to-frame variability), or is the model's uncertainty
systematically too large/small? A model can have the right spatial pattern
of uncertainty while still being over- or under-confident in scale --
that's what this checks, and no analysis so far has.

Uses a k-fold checkpoint (recommend fold 0) so the compared experiments are
genuinely held out.

Method: for each held-out experiment, compute the pixelwise std map from
the real frames and from K generated samples, restrict to pixels that are
part of the spray (mean intensity above a threshold, to avoid dark
background dominating the average), and report the ratio
gen_std / real_std -- 1.0 is perfect calibration, <1 is overconfident,
>1 is underconfident (inflated diversity).

Also reports profile_corr: the Pearson correlation between the real and
generated per-z uncertainty profiles. This catches a failure mode the
ratio alone can't: visual inspection of the ssim-loss sweep plots showed
several experiments where the real uncertainty peaks sharply near the
nozzle and decays with z (physically sensible -- that's the primary
breakup/turbulent region), while the generated uncertainty is flat or
even trends the opposite way -- yet the *ratio* still landed close to 1.0
because the average magnitudes happened to coincide. A high ratio alone
is necessary but not sufficient for "calibrated"; profile_corr checks
whether the spatial structure is actually right.

Usage: python 11_uncertainty_calibration.py --run_name cvae_kfold_f0 --k 40
Outputs (output/): step11_calibration_{run_name}.csv/.pdf, plus
  step11_calibration_profiles_{run_name}.csv (per-z-row real/gen std pairs,
  finer-grained than the per-experiment summary -- feeds
  18_calibration_reliability.py's binned reliability diagram).
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse

import numpy as np
import pandas as pd
import torch

from sprayvae.calibration import calibration_metrics

HERE = os.path.dirname(os.path.abspath(__file__))
FRAMES_DIR = os.path.join(HERE, "frames_z15mm")
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)
BRIGHT_THRESH = 0.08  # normalized [0,1] intensity; pixels below this are "background", excluded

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
    ap.add_argument("--run_name", type=str, default="cvae_kfold_f0")
    ap.add_argument("--k", type=int, default=40)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = os.path.join(HERE, "checkpoints", args.run_name, "last.pt")
    ck = load_checkpoint(ckpt_path, device=device)
    model = ck.build_model(device)
    model.eval()
    cond_mean, cond_std = ck.cond_mean, ck.cond_std
    val_exps = ck.val_exps
    print(f"loaded {ckpt_path}, held-out: {val_exps}")

    nd = cvae_mod.load_nondim().set_index(["batch", "exp"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from plot_style import set_style, tex_safe, save_figure
    set_style()
    run_name_safe = tex_safe(args.run_name)

    rows = []
    profile_rows = []  # per-z-row (real_std, gen_std) pairs -- finer granularity than the
    # per-experiment mean, saved for 18_calibration_reliability.py to pool into a proper
    # binned reliability diagram (predicted vs actual, not just one ratio per experiment)

    # grid layout instead of one long row -- with a k-fold checkpoint's full held-out set
    # (often 10-12+ experiments) a single row crammed into one figure width is illegible.
    # ncols=4, as many rows as needed; one shared legend instead of one per panel.
    n_exps = len(val_exps)
    ncols = min(4, n_exps)
    nrows = int(np.ceil(n_exps / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.1 * nrows), squeeze=False)
    axes_flat = axes.flatten()
    handles = None

    with torch.no_grad():
        for i, (b, e) in enumerate(val_exps):
            r = nd.loc[(b, e)]
            real = np.load(os.path.join(FRAMES_DIR, f"b{b}_n{e}.npy")).astype(np.float32) / 255.0
            real_std_map = real.std(axis=0)
            real_mean_map = real.mean(axis=0)

            cond_raw = r[cvae_mod.COND_COLS].values.astype(np.float32)
            cond_n = ((cond_raw - cond_mean) / cond_std).astype(np.float32)
            cond_t = torch.from_numpy(cond_n[None]).to(device).repeat(args.k, 1)
            z = torch.randn(args.k, model.latent_dim, device=device)
            gen = model.decode(z, cond_t).cpu().numpy()[:, 0]
            gen_std_map = gen.std(axis=0)

            # magnitude ratio + shape correlation (see calibration.py docstring)
            cm = calibration_metrics(real_std_map, gen_std_map, real_mean_map,
                                      bright_thresh=BRIGHT_THRESH)
            ratio, profile_corr = cm["ratio_gen_over_real"], cm["profile_corr"]
            real_std_mean, gen_std_mean = cm["real_std_mean"], cm["gen_std_mean"]
            mask, z_real, z_gen, z_mm = cm["mask"], cm["z_real"], cm["z_gen"], cm["z_mm"]

            regime = "flashing" if r.excluded == 0 else "non-flashing"
            rows.append(dict(batch=b, exp=e, d_mm=r.d_mm, regime=regime,
                              real_std_mean=real_std_mean, gen_std_mean=gen_std_mean,
                              ratio_gen_over_real=ratio, profile_corr=profile_corr,
                              n_spray_px=int(mask.sum())))
            print(f"b{b}_n{e} ({regime}, d={r.d_mm}): real std={real_std_mean:.4f}  "
                  f"gen std={gen_std_mean:.4f}  ratio={ratio:.2f}  profile_corr={profile_corr:.2f}")

            valid_rows = np.isfinite(z_real) & np.isfinite(z_gen)
            for zi in np.where(valid_rows)[0]:
                profile_rows.append(dict(batch=b, exp=e, regime=regime, row=int(zi), z_mm=float(z_mm[zi]),
                                          real_std=float(z_real[zi]), gen_std=float(z_gen[zi])))

            ax = axes_flat[i]
            l1, = ax.plot(z_mm, z_real, "C1-", label="real (frame-to-frame)")
            l2, = ax.plot(z_mm, z_gen, "C0-", label=f"generated ($k={args.k}$)")
            handles = (l1, l2)
            if i % ncols == 0:
                ax.set_ylabel("mean std, spray px")
            if i >= n_exps - ncols:
                ax.set_xlabel("z [mm]")
            ax.set_title(f"b{b} n{e} $d={r.d_mm}$\nratio={ratio:.2f}, corr={profile_corr:.2f}", fontsize=9)

    for j in range(n_exps, len(axes_flat)):
        axes_flat[j].axis("off")

    # title + legend in the reserved top margin at fixed figure coords -- NOT positioned
    # relative to axes[0,0]'s own position, since that excludes its 2-line title's own
    # extent and caused the legend to overlap the row-0 titles on the first attempt; and
    # not fig.suptitle, which reserves its own margin on top of an explicit rect and
    # doubles up the gap. tight_layout(rect=...) already confines all axes+titles to
    # y<=0.86, so anything placed above that is guaranteed clear of them.
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    if handles is not None:
        fig.legend(handles, [h.get_label() for h in handles], loc="lower center", ncol=2,
                   bbox_to_anchor=(0.5, 0.885), frameon=False)
    fig.text(0.5, 0.95,
              f"Uncertainty calibration: generated vs real std magnitude [{run_name_safe}]",
              ha="center", va="bottom", fontsize=plt.rcParams["figure.titlesize"])
    save_figure(fig, os.path.join(OUT, f"step11_calibration_{args.run_name}.pdf"))

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, f"step11_calibration_{args.run_name}.csv"), index=False)
    pd.DataFrame(profile_rows).to_csv(
        os.path.join(OUT, f"step11_calibration_profiles_{args.run_name}.csv"), index=False)
    print("\n" + res.to_string(index=False))
    print("\nmean ratio (gen/real) and profile_corr by regime:")
    print(res.groupby("regime")[["ratio_gen_over_real", "profile_corr"]].agg(["mean", "std"]).to_string())
    print("\n(ratio ~1.0 = well-calibrated magnitude, <1 = overconfident, >1 = inflated/underconfident)")
    print("(profile_corr ~1.0 = generated uncertainty peaks/decays where real does; ~0 or negative = "
          "right average magnitude but wrong spatial structure -- a ratio near 1.0 alone does NOT imply this)")
    print(f"\nsaved step11_calibration_{args.run_name}.csv/.pdf, "
          f"step11_calibration_profiles_{args.run_name}.csv")

    mlflow_run = cvae_mod.mlflow_start_or_resume(args.run_name)
    if mlflow_run and not res.empty:
        import mlflow
        means = res.groupby("regime")[["ratio_gen_over_real", "profile_corr"]].mean()
        for regime, row in means.iterrows():
            mlflow.log_metric(f"calib_ratio_{regime}", row.ratio_gen_over_real)
            mlflow.log_metric(f"calib_profile_corr_{regime}", row.profile_corr)
        mlflow.log_artifact(os.path.join(OUT, f"step11_calibration_{args.run_name}.pdf"))
        mlflow.end_run()
        print(f"mlflow: logged calibration ratio + profile_corr by regime to run '{args.run_name}'")


if __name__ == "__main__":
    main()
