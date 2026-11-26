"""
cvae step 6: uncertainty maps + residual maps for held-out
experiments. Run LOCALLY (needs PyTorch).

For each held-out experiment (from the checkpoint's val_exps):
  - generate K samples from (Ja, Oh, d) alone
  - mean image = pixelwise mean across the K samples (the model's best
    single guess at this condition)
  - std image = pixelwise std across the K samples (aleatoric uncertainty --
    physically should be higher in the shear-layer/edge region, where
    frame-to-frame intermittency is real, than in the core)
  - residual = |real average frame - generated mean| (where the model is
    actually wrong, not just uncertain)
  - image-match SSIM(real avg, generated mean) -- a quantitative version of
    "does this look patchy/wrong", added to support comparing many
    hyperparameter sweep configs without eyeballing every panel by hand.
    Reuses the same differentiable ssim_map() losses.py already uses for
    the optional SSIM training loss, just applied once here as a plain
    (no-grad) evaluation metric.

4-panel figure per experiment: real avg | generated mean | std map | residual.

Usage: python 06_uncertainty_residual.py --run_name cvae_embed_v2_15mm --k 24
Outputs: output/step06_uncertainty_residual_{run_name}.pdf
         output/step06_ssim_{run_name}.csv
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse

import numpy as np
import pandas as pd
import torch

from sprayvae.losses import ssim_map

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
    ap.add_argument("--k", type=int, default=24)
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

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from plot_style import set_style, tex_safe, save_figure
    set_style()
    run_name_safe = tex_safe(args.run_name)

    fig, axes = plt.subplots(len(val_exps), 4, figsize=(12, 3 * len(val_exps)))
    if len(val_exps) == 1:
        axes = axes[None, :]
    col_titles = ["real avg frame", f"generated mean (k={args.k})", "generated std (uncertainty)", "|real - gen mean| (residual)"]

    ssim_rows = []
    with torch.no_grad():
        for row_i, (b, e) in enumerate(val_exps):
            r = nd.loc[(b, e)]
            cond_raw = r[cvae_mod.COND_COLS].values.astype(np.float32)
            cond_n = (cond_raw - cond_mean) / cond_std
            cond_t = torch.from_numpy(cond_n[None].astype(np.float32)).to(device).repeat(args.k, 1)
            z = torch.randn(args.k, model.latent_dim, device=device)
            samples = model.decode(z, cond_t).cpu().numpy()[:, 0]

            gen_mean = samples.mean(axis=0)
            gen_std = samples.std(axis=0)
            real_avg = np.load(os.path.join(FRAMES_DIR, f"b{b}_n{e}.npy")).astype(np.float32).mean(axis=0) / 255.0
            residual = np.abs(real_avg - gen_mean)

            # SSIM(real avg, generated mean) -- both already in [0,1], no
            # plume masking (whole-image structural match), same convention
            # ssim_map() uses for the optional training loss term.
            x = torch.from_numpy(gen_mean[None, None].astype(np.float32))
            y = torch.from_numpy(real_avg[None, None].astype(np.float32))
            ssim_val = float(ssim_map(x, y).mean())

            regime = "flashing" if r.excluded == 0 else "non-flashing"
            ssim_rows.append(dict(batch=b, exp=e, d_mm=r.d_mm, regime=regime, ssim_mean=ssim_val))

            panels = [real_avg, gen_mean, gen_std, residual]
            cmaps = ["gray", "gray", "inferno", "inferno"]
            for j, (panel, cmap) in enumerate(zip(panels, cmaps)):
                ax = axes[row_i, j]
                ax.imshow(panel, cmap=cmap)
                ax.axis("off")
                if row_i == 0:
                    ax.set_title(col_titles[j])
                if j == 0:
                    ax.text(-0.15, 0.5, f"b{b} n{e}\nd={r.d_mm} {regime} ssim={ssim_val:.3f}",
                            rotation=0, ha="right", va="center", transform=ax.transAxes)

    fig.suptitle(f"Uncertainty + residual maps, held-out experiments [{run_name_safe}]")
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, f"step06_uncertainty_residual_{args.run_name}.pdf"))
    print(f"saved step06_uncertainty_residual_{args.run_name}.pdf")

    ssim_df = pd.DataFrame(ssim_rows)
    ssim_df.to_csv(os.path.join(OUT, f"step06_ssim_{args.run_name}.csv"), index=False)
    print("\nSSIM(real avg, generated mean) by held-out experiment:")
    print(ssim_df.to_string(index=False))
    print("\nmean by regime:")
    print(ssim_df.groupby("regime").ssim_mean.mean().to_string())

    mlflow_run = cvae_mod.mlflow_start_or_resume(args.run_name)
    if mlflow_run and not ssim_df.empty:
        import mlflow
        for regime, val in ssim_df.groupby("regime").ssim_mean.mean().items():
            mlflow.log_metric(f"ssim_{regime}", val)
        mlflow.log_metric("ssim_overall", ssim_df.ssim_mean.mean())
        mlflow.log_artifact(os.path.join(OUT, f"step06_uncertainty_residual_{args.run_name}.pdf"))
        mlflow.end_run()
        print(f"mlflow: logged SSIM by regime to run '{args.run_name}'")


if __name__ == "__main__":
    main()
