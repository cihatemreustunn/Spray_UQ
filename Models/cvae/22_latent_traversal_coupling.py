"""cvae step 22: does traversing a latent dimension reproduce the physical
brightness-width coupling?

Step 21 found that, within an experiment, latent dim 0 is 80% explained by
frame brightness. On its own that reads like the camera artifact the latent-space diagnostics
section 6 warns about -- but in the real frames, brightness and width move
TOGETHER (median r = +0.64 within flashing experiments, 32 of 56 above +0.5,
one negative). Brighter frames are wider frames, which is physics: a denser,
wider spray scatters more light.

So the question is not "is the latent brightness?" but "is the latent's
brightness dial physically coupled the way the real data is?". This walks each
dimension across the prior, decodes, measures brightness and width of every
generated frame with the same Gaussian fit the validation pipeline uses, and
compares the resulting coupling against the measured reference.

A dimension that brightens AND widens has learned the coupling. One that
brightens while narrowing is a rendering knob that happens to correlate.

Analysis only. Usage:
  python 22_latent_traversal_coupling.py --run_name cvae_final3_prod
  python 22_latent_traversal_coupling.py --ref_r 0.64 --n_steps 15
"""
import argparse
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sprayvae import load_checkpoint, load_nondim  # noqa: E402
from sprayvae.diagnostics import traversal_coupling  # noqa: E402
from sprayvae.paths import CVAE_DIR, OUT_DIR, checkpoint_file  # noqa: E402
from sprayvae.width import fit_image_profile, normalize_cond  # noqa: E402

Z_MIN_MM = 0.5
COND_COLS = ["ln_Ja", "ln_Oh", "ln_d"]
# Measured in the real frames: median within-experiment corr(brightness, width),
# flashing regime. See the latent-space diagnostics for the revised reading.
DEFAULT_REF_R = 0.64


def measure(img):
    """Mean brightness and mean fitted width of one generated 128x128 frame."""
    z_mm, w_mm, _r2 = fit_image_profile(img.astype(np.float64))
    keep = (z_mm >= Z_MIN_MM) & np.isfinite(w_mm)
    width = float(np.nanmean(w_mm[keep])) if keep.any() else np.nan
    return float(img.mean()), width


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="cvae_final3_prod")
    ap.add_argument("--n_steps", type=int, default=13, help="traversal points per dimension")
    ap.add_argument("--span", type=float, default=2.5, help="traversal range in prior sigmas")
    ap.add_argument("--n_cond", type=int, default=6,
                     help="flashing experiments to traverse at (spread across the Ja range)")
    ap.add_argument("--ref_r", type=float, default=DEFAULT_REF_R)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = load_checkpoint(checkpoint_file(args.run_name), device=device)
    model = ck.build_model(device)
    model.eval()
    cond_mean, cond_std = ck.cond_mean, ck.cond_std

    gold = pd.read_csv(os.path.join(OUT_DIR, "step01_width_stats_z15mm.csv"))
    flash = sorted({(int(b), int(e)) for b, e in
                    zip(gold[gold.regime == "flashing"].batch,
                        gold[gold.regime == "flashing"].exp)})
    nd = load_nondim().set_index(["batch", "exp"])
    flash = [k for k in flash if k in nd.index]
    order = sorted(flash, key=lambda k: float(nd.loc[k].Ja_PZ))
    picks = [order[i] for i in np.linspace(0, len(order) - 1,
                                            min(args.n_cond, len(order))).astype(int)]
    ts = np.linspace(-args.span, args.span, args.n_steps)
    print(f"{args.run_name}: latent_dim={model.latent_dim}, traversing +/-{args.span} sigma "
          f"in {args.n_steps} steps at {len(picks)} conditions, device={device}")

    rows = []
    for dim in range(model.latent_dim):
        for (b, e) in picks:
            raw = np.array([nd.loc[(b, e)][c] for c in COND_COLS], dtype=np.float64)
            cn = normalize_cond(raw, cond_mean, cond_std).astype(np.float32)
            cond = torch.from_numpy(cn)[None].repeat(len(ts), 1).to(device)
            z = torch.zeros(len(ts), model.latent_dim)
            z[:, dim] = torch.from_numpy(ts.astype(np.float32))
            with torch.no_grad():
                imgs = model.decode(z.to(device), cond).cpu().numpy()[:, 0]
            for t, im in zip(ts, imgs):
                br, w = measure(im)
                rows.append(dict(dim=dim, batch=b, exp=e, t=float(t),
                                  brightness=br, width_mm=w))
    df = pd.DataFrame(rows)

    sdf = traversal_coupling(df, ref_r=args.ref_r)

    print()
    print(f"  reference coupling in real frames: r = {args.ref_r:+.2f} "
          f"(median within-experiment, flashing)")
    print("  Correlations are computed WITHIN each condition. Pooling conditions "
          "measures\n  'wider sprays are brighter across experiments', which is "
          "already known and\n  says nothing about the traversal.")
    print()
    print(f"  {'dim':>4}{'within r':>10}{'+/-':>8}{'pooled r':>10}"
          f"{'brightness swing':>18}{'width swing [mm]':>18}   verdict")
    for r in sdf.itertuples():
        print(f"  {r.dim:>4}{r.within_r_median:>10.3f}"
              f"{f'{r.n_positive}/{r.n_negative}':>8}{r.pooled_r:>10.3f}"
              f"{r.brightness_swing_median:>18.4f}{r.width_swing_median:>18.3f}   {r.verdict}")

    coupled = sdf[sdf.verdict == "COUPLED"]
    inactive = sdf[sdf.verdict == "inactive"]
    print()
    if len(coupled):
        print(f"  READING: {len(coupled)} dimension(s) reproduce the physical coupling "
              f"(dims {list(coupled.dim)}) -- brightness and width move together, in the "
              f"same direction as the real frames. That dimension is carrying spray "
              f"physics, not exposure.")
    else:
        print("  READING: no dimension reproduces the coupling within a condition. The "
              "latent's brightness content is a rendering artifact, and the earlier "
              "latent-space caveat stands as written.")
    if len(inactive):
        print(f"  {len(inactive)} dimension(s) barely change the image at all "
              f"(dims {list(inactive.dim)}): a pooled correlation there reflects the "
              f"between-condition spread, not the traversal.")

    out = os.path.join(OUT_DIR, f"step22_traversal_coupling_{args.run_name}.csv")
    sdf.to_csv(out, index=False)
    df.to_csv(os.path.join(OUT_DIR, f"step22_traversal_points_{args.run_name}.csv"), index=False)
    print(f"\nwrote {out}")

    try:
        _plot(df, sdf, args.run_name, args.ref_r)
    except Exception as exc:  # noqa: BLE001
        print(f"(plot skipped: {type(exc).__name__}: {exc})")


def _plot(df, sdf, run_name, ref_r):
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

    dims = sorted(df.dim.unique())
    fig, axes = plt.subplots(1, len(dims), figsize=(2.9 * len(dims) + 1, 3.6),
                              squeeze=False, sharey=True)
    for ax, dim in zip(axes[0], dims):
        s = df[df.dim == dim].dropna(subset=["width_mm"])
        sc = ax.scatter(s.brightness, s.width_mm, c=s.t, cmap="coolwarm", s=22)
        row = sdf[sdf.dim == dim].iloc[0]
        ax.set_title(f"dim {dim}   within $r$ = {row.within_r_median:+.2f}\n"
                     f"$\\Delta W$ = {row.width_swing_median:.3f} mm  ({row.verdict})")
        ax.set_xlabel("generated brightness")
    axes[0][0].set_ylabel("generated $W$ [mm]")
    fig.colorbar(sc, ax=axes[0][-1], label="latent value ($\\sigma$)")
    fig.suptitle(f"latent traversal: brightness-width coupling, within condition  "
                 f"(real frames: $r$ = {ref_r:+.2f})   [{run_name}]", y=1.02)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, f"step22_traversal_coupling_{run_name}.pdf")
    save_figure(fig, path, bbox_inches="tight")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
