"""
cvae step 4: validation of generated widths with the validated Gaussian-fit
width methodology (rather than a crude half-max threshold).

Ground truth: ../output/widths/*.npz fit with 03b_batch_fit.py /
03b2_batch_fit_new.py (native-resolution, per-row log-parabola fit),
aggregated to W_FWHM(z), z<=15mm, in output/step01_width_stats_z15mm.csv.
This is the gold-standard reference -- NOT a width remeasured on the
downsampled 128x128 crop.

Generated side: same log-parabola method, adapted to run on the 128x128
crop (native fit_frame needs native-res geometry/window_mask that generated
images don't have). Runs on every row of the crop; EFF_PIX = 15/128 mm/px
is ~2x coarser than the native 0.056mm/px fit, so treat generated-vs-real
MAE as a coarser-resolution comparison, not apples-to-apples pixel fidelity.

For each held-out experiment (from the checkpoint's val_exps):
  1. generate K samples from (Ja, Oh, d) alone
  2. fit W_FWHM(z) to each generated sample, average across the K
  3. compare to the gold-standard real W_FWHM(z) for that experiment, z<=15mm
  4. report MAE, and R2_mean of the generated-side fits (fit quality check)

Run LOCALLY after training. Usage:
  python 04_validate_gaussian.py --run_name cvae_embed_v1 --k 12
Outputs: output/step04_gaussian_validation.csv, output/step04_width_curves.pdf, plus
  output/step04_width_profiles_{run_name}.csv (per-z-row real/generated width, finer
  grained than the per-experiment scalar MAE above -- one row per z-bin per held-out
  experiment, with both the generated mean AND the generated std-across-k width at
  that z, so a full W(z) profile with an uncertainty band can be plotted, and the
  z-resolved error can be compared against the width correlation's own z-dependence
  instead of collapsing everything to one MAE number. Feeds 19_width_profile_analysis.py.)
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import numpy as np
import pandas as pd
import torch


HERE = os.path.dirname(os.path.abspath(__file__))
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
# the width fit itself now lives in sprayvae/width.py -- it used to be defined
# here and a second, slightly different copy exists in 07_baseline_and_scatter.py.
# One definition, unit-testable, shared with the characterization test.
from sprayvae.width import fit_image_profile, normalize_cond  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", type=str, default="cvae_embed_v1")
    ap.add_argument("--k", type=int, default=12)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = os.path.join(HERE, "checkpoints", args.run_name, "last.pt")
    ck = load_checkpoint(ckpt_path, device=device)
    model = ck.build_model(device)
    model.eval()
    cond_mean, cond_std = ck.cond_mean, ck.cond_std
    val_exps = ck.val_exps
    print(f"loaded {ckpt_path}, epoch {ck.meta.epoch}, held-out: {val_exps}")

    nd = cvae_mod.load_nondim().set_index(["batch", "exp"])
    real = pd.read_csv(os.path.join(OUT, "step01_width_stats_z15mm.csv"))

    def generate(cond_raw, k):
        cond_n = normalize_cond(cond_raw, cond_mean, cond_std)
        cond_t = torch.from_numpy(cond_n[None].astype(np.float32)).to(device).repeat(k, 1)
        z = torch.randn(k, model.latent_dim, device=device)
        with torch.no_grad():
            xh = model.decode(z, cond_t)
        return xh.cpu().numpy()[:, 0]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from plot_style import set_style, tex_safe, save_figure
    set_style()
    run_name_safe = tex_safe(args.run_name)

    rows = []
    profile_rows = []  # per-z-row (real_W, gen_W_mean, gen_W_std) -- finer grained than
    # the per-experiment mae_mm above, saved for 19_width_profile_analysis.py to build a
    # z-resolved error comparison and a width(z)-with-uncertainty-band figure.
    fig, axes = plt.subplots(1, len(val_exps), figsize=(4.2 * len(val_exps), 4), squeeze=False)
    axes = axes[0]
    for i, (b, e) in enumerate(val_exps):
        r = nd.loc[(b, e)]
        cond_raw = r[cvae_mod.COND_COLS].values.astype(np.float32)
        rg = real[(real.batch == b) & (real.exp == e)].sort_values("z_mm")
        ax = axes[i]
        if rg.empty:
            ax.set_title(f"b{b} n{e}: no z<=15mm\nGaussian-fit ground truth")
            ax.axis("off")
            print(f"b{b}_n{e} (d={r.d_mm}): SKIPPED, no gold-standard width in z<=15mm")
            continue

        samples = generate(cond_raw, args.k)
        gen_curves, gen_r2 = [], []
        for s in samples:
            z_g, w_g, r2_g = fit_image_profile(s)
            gen_curves.append(w_g)
            gen_r2.append(r2_g)
        z_g = z_g  # shared grid
        w_gen_mean = np.nanmean(gen_curves, axis=0)
        w_gen_std = np.nanstd(gen_curves, axis=0)
        r2_gen_mean = np.nanmean(gen_r2)
        frac_fit = np.mean(np.isfinite(gen_curves))

        w_real_interp = np.interp(z_g, rg.z_mm.values, rg.W_mean.values,
                                   left=np.nan, right=np.nan)
        mask = np.isfinite(w_real_interp) & np.isfinite(w_gen_mean)
        mae = np.nanmean(np.abs(w_gen_mean[mask] - w_real_interp[mask])) if mask.any() else np.nan

        regime = "flashing" if r.excluded == 0 else "non-flashing"
        rows.append(dict(batch=b, exp=e, d_mm=r.d_mm, regime=regime,
                          mae_mm=mae, gen_fit_r2=r2_gen_mean, gen_fit_frac=frac_fit,
                          n_z_compared=int(mask.sum())))
        print(f"b{b}_n{e} (d={r.d_mm}, {regime}): width MAE = {mae:.2f} mm  "
              f"(generated-side fit r2={r2_gen_mean:.2f}, {frac_fit:.0%} rows fit)")

        for zi in np.where(mask)[0]:
            profile_rows.append(dict(batch=b, exp=e, d_mm=r.d_mm, regime=regime,
                                      z_mm=float(z_g[zi]), real_W=float(w_real_interp[zi]),
                                      gen_W_mean=float(w_gen_mean[zi]), gen_W_std=float(w_gen_std[zi])))

        ax.plot(rg.z_mm, rg.W_mean, "C1-", lw=2, label="real (native Gaussian fit)")
        ax.plot(z_g, w_gen_mean, "C0-", lw=1.5, label=f"mean of {args.k} generated")
        ax.set_xlabel("z [mm]")
        ax.set_ylabel("W_FWHM [mm]")
        ax.set_title(f"b{b} n{e} d={r.d_mm} {regime}\nMAE={mae:.2f}mm")
        ax.legend()

    fig.suptitle(f"Gaussian-fit validation, held-out experiments, z<=15mm [{run_name_safe}]")
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, f"step04_width_curves_{args.run_name}.pdf"))

    res = pd.DataFrame(rows)
    res["run_name"] = args.run_name
    out_csv = os.path.join(OUT, f"step04_gaussian_validation_{args.run_name}.csv")
    res.to_csv(out_csv, index=False)
    print("\n" + res.to_string(index=False))
    if not res.empty:
        print("\nby regime:")
        print(res.groupby("regime").mae_mm.agg(["mean", "std", "count"]).to_string())

    prof = pd.DataFrame(profile_rows)
    prof["run_name"] = args.run_name
    prof_csv = os.path.join(OUT, f"step04_width_profiles_{args.run_name}.csv")
    prof.to_csv(prof_csv, index=False)
    print(f"\nsaved {os.path.basename(out_csv)}, step04_width_curves_{args.run_name}.pdf, "
          f"{os.path.basename(prof_csv)} ({len(prof)} z-rows)")

    mlflow_run = cvae_mod.mlflow_start_or_resume(args.run_name)
    if mlflow_run and not res.empty:
        import mlflow
        for regime, mae in res.groupby("regime").mae_mm.mean().items():
            mlflow.log_metric(f"width_mae_{regime}", mae)
        mlflow.log_artifact(os.path.join(OUT, f"step04_width_curves_{args.run_name}.pdf"))
        mlflow.end_run()
        print(f"mlflow: logged width MAE by regime to run '{args.run_name}'")


if __name__ == "__main__":
    main()
