"""cvae step 21: what does each latent dimension actually encode?

The latent-space diagnostics report that the dominant latent component correlates ~0.47
with mean image brightness and only ~0.03 with Ja, and concludes the residual
latent is mostly capturing inter-experiment brightness/exposure variation. That
is an honest read, but it rests on one PCA component and two correlations.

This replaces it with a per-dimension accounting against four kinds of factor:

  conditions   ln_Ja, ln_Oh, ln_d -- the condition embedding already handles
               these, so the latent should NOT need to encode them
  artifact     per-frame mean brightness -- a camera/exposure nuisance
  physics      per-frame gold-standard width (from the validated Gaussian fits
               in widthcorrelation/output/widths/*.npz, native resolution,
               r2 >= 0.80 gate -- NOT the differentiable estimator, which step
               20 showed does not reproduce these)
  physics      width residual = per-frame width minus that experiment's mean,
               i.e. the frame-to-frame variation the latent ought to carry

Analysis only: no retraining, no change to any checkpoint.

Usage:
  python 21_latent_attribution.py --run_name cvae_final3_prod
  python 21_latent_attribution.py --run_name cvae_final3_prod --max_frames 60
"""
import argparse
import glob
import os
import re

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sprayvae import load_checkpoint, load_nondim  # noqa: E402
from sprayvae.diagnostics import (  # noqa: E402
    format_attribution_report,
    latent_attribution,
)
from sprayvae.paths import CVAE_DIR, FRAMES_DIR, OUT_DIR, WIDTHCORR_DIR, checkpoint_file  # noqa: E402

R2_MIN, FWHM, Z_MAX_MM, W_MAX_MM = 0.80, 2.3548, 15.0, 25.0
COND_COLS = ["ln_Ja", "ln_Oh", "ln_d"]


def gold_per_frame_width(batch, exp):
    """Per-frame mean width in mm from the validated fits, same conventions as
    01_width_stats_z15mm.py (r2 gate, z<=15mm, W cap). Returns (n_frames,)."""
    path = os.path.join(WIDTHCORR_DIR, "output", "widths", f"b{batch}_n{exp}.npz")
    if not os.path.exists(path):
        return None
    d = np.load(path)
    sigma, r2, pix = d["sigma"], d["r2"], float(d["pix_mm"])
    z_mm = d["z_px"] * pix
    w = FWHM * sigma * pix
    ok = np.isfinite(sigma) & np.isfinite(r2) & (r2 >= R2_MIN) & (w < W_MAX_MM)
    ok &= (z_mm <= Z_MAX_MM)[None, :]
    with np.errstate(invalid="ignore"):
        per_frame = np.nanmean(np.where(ok, w, np.nan), axis=1)
    return per_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="cvae_final3_prod")
    ap.add_argument("--max_frames", type=int, default=80,
                     help="frames sampled per experiment (evenly spaced, deterministic)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = load_checkpoint(checkpoint_file(args.run_name), device=device)
    model = ck.build_model(device)
    model.eval()
    cond_mean, cond_std = ck.cond_mean, ck.cond_std
    nd = load_nondim().set_index(["batch", "exp"])
    print(f"{args.run_name}: latent_dim={model.latent_dim}, device={device}")

    Z, rows = [], []
    for path in sorted(glob.glob(os.path.join(FRAMES_DIR, "*.npy"))):
        m = re.match(r"b(\d+)_n(\d+)", os.path.basename(path))
        b, e = int(m.group(1)), int(m.group(2))
        if (b, e) not in nd.index:
            continue
        gold = gold_per_frame_width(b, e)
        frames = np.load(path)
        if gold is None or len(gold) != len(frames):
            print(f"  skip b{b}_n{e}: no matching per-frame fits")
            continue
        idx = np.linspace(0, len(frames) - 1, min(args.max_frames, len(frames))).astype(int)
        im = torch.from_numpy(frames[idx].astype(np.float32) / 255.0)[:, None].to(device)
        raw = nd.loc[(b, e), COND_COLS].values.astype(np.float64)
        cn = torch.from_numpy(((raw - cond_mean) / cond_std).astype(np.float32)).to(device)
        with torch.no_grad():
            mu, _ = model.encode(im, cn.repeat(len(idx), 1))
        Z.append(mu.cpu().numpy())

        gsel = gold[idx]
        finite = np.isfinite(gsel)
        gmean = float(np.nanmean(gold)) if np.isfinite(gold).any() else np.nan
        for j, k in enumerate(idx):
            rows.append(dict(batch=b, exp=e, frame=int(k),
                              ln_Ja=raw[0], ln_Oh=raw[1], ln_d=raw[2],
                              brightness=float(frames[k].mean() / 255.0),
                              width_gold=float(gsel[j]) if finite[j] else np.nan,
                              width_resid=float(gsel[j] - gmean) if finite[j] else np.nan))

    if not Z:
        sys.exit(
            "no experiment had usable per-frame Gaussian fits.\n"
            f"  frames   : {FRAMES_DIR}\n"
            f"  fits     : {os.path.join(WIDTHCORR_DIR, 'output', 'widths')}\n"
            "Both must exist, and each .npz's frame count must match its .npy. "
            "Regenerate the fits with Models/widthcorrelation/03b*_batch_fit*.py.")

    z = np.concatenate(Z)
    meta = pd.DataFrame(rows)
    keep = meta.width_resid.notna().values
    z, meta = z[keep], meta[keep].reset_index(drop=True)
    print(f"encoded {len(z)} frames from {meta.groupby(['batch','exp']).ngroups} experiments "
          f"({(~keep).sum()} dropped for no usable fit)")

    factors = {c: meta[c].values for c in
               ["ln_Ja", "ln_Oh", "ln_d", "brightness", "width_gold", "width_resid"]}
    groups = (meta.batch.astype(str) + "_" + meta.exp.astype(str)).values

    # Two levels, because they answer different questions and conflating them
    # inflates everything: ln_Ja/ln_Oh/ln_d/brightness/width_gold are constant
    # within an experiment, so the ungrouped fit largely measures "which
    # experiment is this frame from".
    for label, grp, note in (
            ("BETWEEN + WITHIN (ungrouped)", None,
             "includes 'which experiment' -- read with care"),
            ("WITHIN EXPERIMENT ONLY", groups,
             "frame-to-frame variation only -- this is the physics question")):
        df = latent_attribution(z, factors, groups=grp)
        suffix = "ungrouped" if grp is None else "within"
        out_csv = os.path.join(
            OUT_DIR, f"step21_latent_attribution_{args.run_name}_{suffix}.csv")
        df.to_csv(out_csv)
        print()
        print("=" * 78)
        print(f"{label}   ({note})")
        print("=" * 78)
        print(df.to_string(float_format=lambda v: f"{v:.3f}"))
        print()
        print(format_attribution_report(df, artifact_factors=("brightness",),
                                         physics_factors=("width_resid",)))
        print(f"wrote {out_csv}")
        try:
            _plot(df, f"{args.run_name}_{suffix}")
        except Exception as exc:  # noqa: BLE001
            print(f"(plot skipped: {type(exc).__name__}: {exc})")


def _plot(df, run_name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, os.path.dirname(CVAE_DIR))
    try:
        from plot_style import set_style, save_figure
        set_style()
    except ImportError:
        def save_figure(fig, path, **kw):  # plain fallback: still a 300-DPI PDF
            fig.savefig(os.path.splitext(path)[0] + ".pdf", dpi=300, **kw)

    cols = [c for c in df.columns
            if c not in ("all_factors", "unexplained", "latent_std", "is_collapsed")]
    M = df[cols].values
    fig, ax = plt.subplots(figsize=(1.35 * len(cols) + 2.5, 0.62 * len(df) + 2.2))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=35, ha="right")
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels([f"dim {i}" + ("  (collapsed)" if df.is_collapsed.iloc[i] else "")
                        for i in range(len(df))])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                     color="white" if M[i, j] < 0.6 else "black", fontsize=9)
    ax.set_title(f"latent attribution: variance of each dimension explained\n({run_name})")
    fig.colorbar(im, ax=ax, label="$R^2$")
    fig.tight_layout()
    path = os.path.join(OUT_DIR, f"step21_latent_attribution_{run_name}.pdf")
    save_figure(fig, path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
