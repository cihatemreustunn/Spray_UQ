"""cvae step 23: did the VAE recover the correlation's scaling law?

The established correlation is  W/d = C (z/d)^a Ja^b Oh^c, fitted to the
gold-standard Gaussian widths. The VAE was never shown it -- it sees only
(ln Ja, ln Oh, ln d) and pixels.

So: generate images at the real experiments' conditions, measure their widths
with the SAME Gaussian fit the validation pipeline uses (04_validate_gaussian's
fit_image_profile -- offline, so no differentiability needed and none of step
20's problems apply), fit the same power law to those generated widths, and
compare exponent by exponent against the correlation refitted on the same
window.

If the exponents agree, the network learned the validated scaling from images
alone. If they do not, that is equally reportable and considerably more honest
than a qualitative "the Ja sweep looks monotonic".

Flashing only, z >= 0.5 mm -- the domain the correlation is validated on and
the same cut 08_compare_to_correlation.py uses.

Analysis only. Usage:
  python 23_effective_exponents.py --run_name cvae_final3_prod --k 12
"""
import argparse
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import warnings

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sprayvae import load_checkpoint, load_nondim  # noqa: E402
from sprayvae.diagnostics import compare_power_laws, fit_width_power_law  # noqa: E402
from sprayvae.paths import CVAE_DIR, OUT_DIR, checkpoint_file  # noqa: E402
from sprayvae.width import fit_image_profile, normalize_cond  # noqa: E402

Z_MIN_MM = 0.5
COND_COLS = ["ln_Ja", "ln_Oh", "ln_d"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="cvae_final3_prod")
    ap.add_argument("--k", type=int, default=12, help="generated samples per condition")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = load_checkpoint(checkpoint_file(args.run_name), device=device)
    model = ck.build_model(device)
    model.eval()
    cond_mean, cond_std = ck.cond_mean, ck.cond_std

    gold = pd.read_csv(os.path.join(OUT_DIR, "step01_width_stats_z15mm.csv"))
    gold = gold[(gold.regime == "flashing") & (gold.z_mm >= Z_MIN_MM)]
    nd = load_nondim().set_index(["batch", "exp"])
    keys = sorted({(int(b), int(e)) for b, e in zip(gold.batch, gold.exp)})
    print(f"{args.run_name}: {len(keys)} flashing experiments, k={args.k} samples each, "
          f"device={device}")

    gen = torch.Generator().manual_seed(args.seed)   # CPU generator: device-independent z
    rows = []
    for (b, e) in keys:
        r = nd.loc[(b, e)]
        raw = np.array([r[c] for c in COND_COLS], dtype=np.float64)
        cn = normalize_cond(raw, cond_mean, cond_std).astype(np.float32)
        cond = torch.from_numpy(cn)[None].repeat(args.k, 1).to(device)
        z = torch.randn(args.k, model.latent_dim, generator=gen).to(device)
        with torch.no_grad():
            imgs = model.decode(z, cond).cpu().numpy()[:, 0]
        prof = np.stack([fit_image_profile(im.astype(np.float64))[1] for im in imgs])
        z_mm = fit_image_profile(imgs[0].astype(np.float64))[0]
        with warnings.catch_warnings():        # all-NaN z-rows are expected
            warnings.simplefilter("ignore", RuntimeWarning)
            w_mean = np.nanmean(prof, axis=0)
        for j, zz in enumerate(z_mm):
            if zz >= Z_MIN_MM and np.isfinite(w_mean[j]):
                rows.append(dict(batch=b, exp=e, z_mm=float(zz), W=float(w_mean[j]),
                                  d_mm=float(r.d_mm), Ja=float(r.Ja_PZ), Oh=float(r.Oh)))
    gen_df = pd.DataFrame(rows)
    print(f"generated widths: {len(gen_df)} (z, W) points across "
          f"{gen_df.groupby(['batch','exp']).ngroups} experiments")

    gold_j = gold.merge(nd.reset_index()[["batch", "exp", "d_mm", "Ja_PZ", "Oh"]],
                         on=["batch", "exp"])
    # Cluster by experiment. Each experiment contributes ~64 z-rows off ONE
    # spray; treating them as independent understates the standard errors by
    # 5-17x and manufactures disagreement between exponents that match to
    # within 7%.
    gold_g = (gold_j.batch.astype(str) + "_" + gold_j.exp.astype(str)).values
    gen_g = (gen_df.batch.astype(str) + "_" + gen_df.exp.astype(str)).values
    fit_gold = fit_width_power_law(gold_j.z_mm, gold_j.W_mean, gold_j.d_mm,
                                    gold_j.Ja_PZ, gold_j.Oh, groups=gold_g)
    fit_vae = fit_width_power_law(gen_df.z_mm, gen_df.W, gen_df.d_mm,
                                   gen_df.Ja, gen_df.Oh, groups=gen_g)
    cmp = compare_power_laws(fit_gold, fit_vae)

    label = {"a": "z/d", "b": "Ja", "c": "Oh"}
    print()
    print("  W/d = C (z/d)^a Ja^b Oh^c      [flashing, z >= 0.5 mm]")
    print(f"  {'':<6}{'correlation (gold)':>26}{'VAE-generated':>22}{'z':>8}   verdict")
    for k in ("a", "b", "c"):
        v = cmp[k]
        print(f"  {label[k]:<6}{fit_gold[k]:>16.3f} +/-{fit_gold[k+'_se']:<7.3f}"
              f"{fit_vae[k]:>13.3f} +/-{fit_vae[k+'_se']:<7.3f}{v['z_score']:>8.2f}   "
              f"{'match' if v['agrees'] else 'DIFFER'}")
    print(f"  {'C':<6}{fit_gold['C']:>16.3g}{'':<10}{fit_vae['C']:>13.3g}")
    print(f"  {'R2':<6}{fit_gold['r2']:>16.3f}{'':<10}{fit_vae['r2']:>13.3f}"
          f"        n={fit_gold['n']} / {fit_vae['n']} rows from "
          f"{fit_gold['n_groups']} / {fit_vae['n_groups']} experiments")
    print("  standard errors are cluster-robust (by experiment): the z-rows of one "
          "spray\n  are one observation, not 64.")
    print("  relative difference: " + ", ".join(
        f"{label[k]} {100*(fit_vae[k]-fit_gold[k])/fit_gold[k]:+.1f}%" for k in "abc"))
    for name, f in (("gold", fit_gold), ("VAE", fit_vae)):
        if f["ill_conditioned"]:
            print(f"\n  WARNING: the {name} design is ill-conditioned "
                  f"(condition number {f['cond_number']:.0f}, "
                  f"{f['n_conditions']} distinct conditions). The individual exponents trade "
                  f"off against each other here and should not be read separately.")

    n_match = sum(cmp[k]["agrees"] for k in cmp)
    print()
    print(f"  READING: {n_match}/3 exponents statistically indistinguishable. " + (
        "The network recovered the validated scaling from images alone."
        if n_match == 3 else
        "The network recovered none of the correlation's exponents -- its width response to "
        "the conditions is a different function from the fitted power law."
        if n_match == 0 else
        "The network reproduces part of the scaling; the differing exponent(s) are "
        "where its learned physics departs from the correlation."))

    out = os.path.join(OUT_DIR, f"step23_effective_exponents_{args.run_name}.csv")
    pd.DataFrame([{"source": "gold", **fit_gold}, {"source": "vae", **fit_vae}]).to_csv(out, index=False)
    gen_df.to_csv(os.path.join(OUT_DIR, f"step23_generated_widths_{args.run_name}.csv"), index=False)
    print(f"\nwrote {out}")

    try:
        _plot(fit_gold, fit_vae, cmp, gold_j, gen_df, args.run_name)
    except Exception as exc:  # noqa: BLE001
        print(f"(plot skipped: {type(exc).__name__}: {exc})")


def _plot(fg, fv, cmp, gold_j, gen_df, run_name):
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    labels = ["$z/d$", "$Ja$", "$Oh$"]
    xs = np.arange(3)
    g = [fg[k] for k in "abc"]; ge = [fg[k + "_se"] for k in "abc"]
    v = [fv[k] for k in "abc"]; ve = [fv[k + "_se"] for k in "abc"]
    ax1.errorbar(xs - 0.08, g, yerr=[2 * s for s in ge], fmt="o", capsize=4,
                  color="tab:blue", label="correlation (gold widths)")
    ax1.errorbar(xs + 0.08, v, yerr=[2 * s for s in ve], fmt="s", capsize=4,
                  color="tab:orange", label="VAE-generated widths")
    ax1.set_xticks(xs); ax1.set_xticklabels(labels)
    ax1.set_ylabel("fitted exponent  ($\\pm 2\\sigma$)")
    ax1.set_title("effective scaling exponents")
    ax1.legend()
    ax1.axhline(0, color="k", lw=0.6, alpha=0.4)

    gj = gold_j.groupby(["batch", "exp"]).apply(
        lambda s: pd.Series({"gold": s.W_mean.mean()}), include_groups=False)
    gv = gen_df.groupby(["batch", "exp"]).W.mean().rename("vae")
    m = gj.join(gv, how="inner").dropna()
    lo, hi = 0, max(m.gold.max(), m.vae.max()) * 1.1
    ax2.plot([lo, hi], [lo, hi], "k--", lw=1, label="1:1")
    ax2.scatter(m.gold, m.vae, s=42, c="tab:purple", alpha=0.8)
    ax2.set_xlabel("gold-standard mean $W$ [mm]")
    ax2.set_ylabel("VAE-generated mean $W$ [mm]")
    ax2.set_title("per-experiment mean width")
    ax2.legend()

    fig.tight_layout()
    path = os.path.join(OUT_DIR, f"step23_effective_exponents_{run_name}.pdf")
    save_figure(fig, path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
