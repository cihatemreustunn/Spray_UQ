"""cvae step 25: does the GENERATED distribution match the real one?

Every validation in this repo so far scores a conditional mean.
04_validate_gaussian.py averages K samples into one width curve per experiment
and reports MAE against the gold standard; 06 reports SSIM between a real
average and a generated mean; 11 reports the ratio of generated to real pixel
std. None of those compares distributions, and the calibration analysis is explicit
that the stochastic component is the part that is not yet trusted.

This script supplies the missing comparison, in the form the generative-model
literature uses (PIGPVAE, Appl. Intell. 55:894, Figs 7-8 and Table 1): real and
generated samples overlaid in a shared PCA and t-SNE embedding, kernel-density
overlays of the marginals, and a table of MMD / correlation difference /
marginal distribution difference.

THREE DELIBERATE DEPARTURES FROM THAT TEMPLATE
----------------------------------------------
1. Per condition, not pooled. The interpretability analysis's warning is the governing
   constraint: with ~80 frames from each of 56 experiments, anything pooled
   across experiments mostly measures WHICH EXPERIMENT a frame came from,
   because ln_Ja, ln_Oh, ln_d and mean width are all constant within an
   experiment. A pooled real-vs-generated overlay would be reporting how well
   the condition embedding spreads experiments apart -- which the width MAE
   already measures -- and would look impressive while saying nothing about
   frame-to-frame variability. So each panel is ONE condition, and the metrics
   are computed within a condition and pooled afterwards. `--pooled` adds the
   paper-style single pooled panel for comparison; it is off by default and its
   caption says what it does not show.

2. Geometry, not intensity. Section 12.2 showed brightness is physically real
   here (brighter frames are wider, median r = +0.64), but the paper's claim is
   about generating spray SHAPE from nondimensional conditions, so the features
   are dimensionless geometry: W/d at fixed axial stations, a per-frame
   spreading exponent (the correlation's own `a`), a near-field cone half-angle,
   and a scale-free profile shape ratio. `--include_intensity` adds mean
   brightness for a cross-check; a distribution match driven by that feature
   would be restating section 12.2 rather than testing the generator.

3. Both sides measured with the SAME operator. Real frames are fitted through
   width.fit_image_profile on the same 128x128 crop the decoder writes, NOT read
   from the native-resolution gold standard in
   ../widthcorrelation/output/widths/*.npz. The two fits disagree by a
   resolution-dependent bias (see 04_validate_gaussian.py's docstring); for a
   mean that is a caveat, but for a distribution comparison it would appear as a
   shift between the two clouds and be read as model error. The real-side
   features therefore are NOT the gold standard and must not be quoted as
   validation numbers -- they exist to be differenced against generated
   features measured identically.

Analysis only: no retraining, no checkpoint written. CPU is fine.

Usage:
  python 25_distribution_comparison.py --run_name cvae_final3_prod
  python 25_distribution_comparison.py --run_name cvae_final3_prod --n_conditions 8 --k 300
  python 25_distribution_comparison.py --run_name cvae_final2_f0 --held_out_only

Outputs (all in output/):
  step25_features_{run}.csv      per-frame features, real and generated
  step25_metrics_{run}.csv       MMD / CD / MDD per condition, plus a pooled row
  step25_embedding_{run}.pdf     PCA and t-SNE overlays, one column per condition
  step25_density_{run}.pdf       KDE overlays of the marginals
  step25_metrics_{run}.pdf       the metrics by condition and regime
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
try:  # noqa: E402
    from sprayvae.distribution import (  # noqa: E402
        DEFAULT_STATIONS_MM,
        distribution_metrics,
        feature_names,
        frame_features,
        load_real_features,
        standardise,
    )
except ImportError as _exc:  # noqa: E402
    raise SystemExit(
        f"{_exc}\n\n"
        "This script needs a newer sprayvae/distribution.py than the one on this "
        "machine.\nThe shared feature extraction and mean-comparison helpers live in "
        "the package now,\nso copying across only the numbered script leaves the two "
        "halves out of step.\n\nCopy BOTH sprayvae/distribution.py and "
        "sprayvae/__init__.py over as well, then rerun."
    ) from _exc
from sprayvae.paths import CVAE_DIR, FRAMES_DIR, OUT_DIR, checkpoint_file  # noqa: E402
from sprayvae.width import normalize_cond  # noqa: E402

COND_COLS = ["ln_Ja", "ln_Oh", "ln_d"]

#: Features whose marginals get a density panel. The full vector is wider than a
#: readable figure, and these four carry the physics: one absolute width, the
#: spreading exponent, the near-field angle, and the scale-free shape.
DENSITY_FEATURES = ("w_over_d_z5mm", "spread_exponent", "cone_half_angle_deg", "shape_ratio")

REAL_COLOR = "#D55E00"      # Okabe-Ito vermillion; "Original" in the paper figures
GEN_COLOR = "#0072B2"       # Okabe-Ito blue; "Generated"


# ----------------------------------------------------------------- selection


def maximin_conditions(keys, points, n):
    """Pick n conditions spread as widely as possible through condition space.

    Farthest-point (maximin) sampling in standardised ln space, seeded at the
    point closest to the centroid and therefore fully deterministic. Chosen over
    "the first n experiments" or a random draw because the two regimes sit in
    two clusters 28 gap-widths apart: a random six could
    easily miss the non-flashing group entirely, and a distribution comparison
    that only ever looks at flashing sprays would not be testing the part of the
    model the paper claims is novel.
    """
    P = np.asarray(points, dtype=np.float64)
    sd = P.std(axis=0)
    S = (P - P.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    n = min(int(n), len(P))
    chosen = [int(np.argmin(np.linalg.norm(S, axis=1)))]
    while len(chosen) < n:
        d = np.min(np.linalg.norm(S[:, None, :] - S[None, chosen, :], axis=2), axis=1)
        d[chosen] = -1.0
        chosen.append(int(np.argmax(d)))
    return [keys[i] for i in chosen]


# ------------------------------------------------------------------ features


def generate(model, cond_raw, cond_mean, cond_std, k, device, seed, z_scale=1.0):
    """k samples from (Ja, Oh, d) alone, z drawn from the prior.

    A genuine generation test, the same protocol 04_validate_gaussian.py uses --
    not reconstruction, so the encoder never sees a real frame. The CPU
    generator makes z identical on GPU and CPU, matching 23_effective_exponents.

    z_scale widens the prior to z ~ N(0, z_scale^2 I). It is NOT a correct
    sampler and is not meant to be: it is the cheapest possible test of whether
    the generated spread is too narrow merely because the decoder's response to
    z is too shallow. If a modest z_scale pulls MMD and MDD down without
    wrecking the fit fraction, the under-dispersion is a scaling problem and
    The calibration analysis's "separately-calibrated noise model at inference" route
    is viable; if the metrics do not improve, or improve only while the frames
    stop admitting a width fit, the variation is not in the latent at all and
    only retraining can add it. Either answer is worth the one flag.

    Anything found this way is a diagnostic, not a result to publish as the
    model's calibration -- inflating the prior means sampling where the
    posterior never was.
    """
    cn = normalize_cond(np.asarray(cond_raw, dtype=np.float64), cond_mean, cond_std)
    cond = torch.from_numpy(cn.astype(np.float32))[None].repeat(k, 1).to(device)
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(k, model.latent_dim, generator=g).to(device) * float(z_scale)
    with torch.no_grad():
        return model.decode(z, cond).cpu().numpy()[:, 0].astype(np.float64)


# ------------------------------------------------------------------- figures


def _embed(R, G, seed):
    """2-D PCA and t-SNE of one condition's pooled real+generated features.

    Both are fitted on the pooled cloud so real and generated land in ONE
    coordinate system -- embedding them separately would produce two pictures
    that cannot be overlaid. Standardised by the real sample first, so the
    projection does not depend on the model being examined.
    """
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    # Frames whose width fit failed have no geometry to embed, and sklearn
    # rejects NaN rather than ignoring them. distribution_metrics() drops them
    # too, so the figure and the table describe the same frames.
    R = np.atleast_2d(R)[np.isfinite(np.atleast_2d(R)).all(axis=1)]
    G = np.atleast_2d(G)[np.isfinite(np.atleast_2d(G)).all(axis=1)]
    if len(R) < 3 or len(G) < 3:
        return None, None, len(R)

    Rs, Gs, _ = standardise(R, G)
    P = np.vstack([Rs, Gs])
    if not np.isfinite(P).all():
        return None, None, len(Rs)
    n = len(P)
    pca = PCA(n_components=2, random_state=seed).fit_transform(P) if n > 2 else None
    # perplexity must stay below the sample size; sklearn raises rather than
    # clamping, and a condition with few fittable frames would otherwise crash
    # the whole figure.
    tsne = None
    if n > 10:
        perp = max(5.0, min(30.0, (n - 1) / 3.0))
        tsne = TSNE(n_components=2, random_state=seed, perplexity=perp,
                    init="pca").fit_transform(P)
    return pca, tsne, len(Rs)


def plot_embeddings(per_cond, run_name, seed, out_path):
    import matplotlib.pyplot as plt

    cols = list(per_cond)
    fig, axes = plt.subplots(2, len(cols), figsize=(3.0 * len(cols), 6.2), squeeze=False)
    for j, key in enumerate(cols):
        c = per_cond[key]
        pca, tsne, n_real = _embed(c["real"], c["gen"], seed)
        for i, (emb, label) in enumerate(((pca, "PCA"), (tsne, "t-SNE"))):
            ax = axes[i][j]
            if emb is None:
                ax.text(0.5, 0.5, "too few\nfittable frames", ha="center",
                        va="center", transform=ax.transAxes)
                ax.set_xticks([]); ax.set_yticks([])
            else:
                ax.scatter(emb[n_real:, 0], emb[n_real:, 1], s=9, alpha=0.45,
                           c=GEN_COLOR, label="Generated", edgecolors="none")
                ax.scatter(emb[:n_real, 0], emb[:n_real, 1], s=11, alpha=0.75,
                           c=REAL_COLOR, label="Original", edgecolors="none")
                ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(label)
            if i == 0:
                ax.set_title(c["title"], fontsize=9)
            if i == 0 and j == 0 and emb is not None:
                ax.legend(loc="upper left", markerscale=1.4, fontsize=7)
    fig.suptitle(f"Real vs generated geometry, per condition [{run_name}]\n"
                 "each panel is ONE experiment: frame-to-frame variability at fixed (Ja, Oh, d)",
                 fontsize=10)
    fig.tight_layout()
    from plot_style import save_figure
    save_figure(fig, out_path)
    plt.close(fig)
    print(f"wrote {os.path.basename(out_path)}")


def plot_densities(per_cond, names, run_name, out_path, which=DENSITY_FEATURES):
    from scipy.stats import gaussian_kde

    import matplotlib.pyplot as plt

    rows = [f for f in which if f in names]
    cols = list(per_cond)
    fig, axes = plt.subplots(len(rows), len(cols),
                             figsize=(2.9 * len(cols), 2.3 * len(rows)), squeeze=False)
    for i, feat in enumerate(rows):
        fi = names.index(feat)
        for j, key in enumerate(cols):
            ax = axes[i][j]
            c = per_cond[key]
            drew = False
            for arr, color, label in ((c["real"][:, fi], REAL_COLOR, "Original"),
                                      (c["gen"][:, fi], GEN_COLOR, "Generated")):
                v = arr[np.isfinite(arr)]
                if v.size < 5 or np.ptp(v) <= 0:
                    continue
                xs = np.linspace(v.min(), v.max(), 200)
                try:
                    ys = gaussian_kde(v)(xs)
                except np.linalg.LinAlgError:
                    continue          # degenerate (near-constant) sample
                ax.plot(xs, ys, color=color, lw=1.4, label=label)
                ax.fill_between(xs, ys, color=color, alpha=0.28)
                drew = True
            if not drew:
                ax.text(0.5, 0.5, "no density", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8)
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(feat.replace("_", " "), fontsize=8)
            if i == 0:
                ax.set_title(c["title"], fontsize=9)
            if i == 0 and j == 0 and drew:
                ax.legend(fontsize=7)
    fig.suptitle(f"Marginal densities of geometric features, per condition [{run_name}]",
                 fontsize=10)
    fig.tight_layout()
    from plot_style import save_figure
    save_figure(fig, out_path)
    plt.close(fig)
    print(f"wrote {os.path.basename(out_path)}")


def plot_metrics(df, run_name, out_path):
    import matplotlib.pyplot as plt

    d = df[df.condition != "POOLED"].copy()
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    for ax, col, title in zip(axes, ("mmd", "cd_mean", "mdd"),
                              ("MMD (Gaussian kernel)",
                               "correlation difference (per pair)",
                               "marginal distribution difference")):
        if col not in d.columns:
            continue
        # x must be each row's position in `d`, NOT its position within its
        # regime group. np.arange(len(g)) per group restarts at 0, so the single
        # non-flashing point landed on the first flashing label and every
        # flashing point was shifted one tick left of its own -- the figure read
        # as if a condition were missing when nothing was.
        pos = {c: i for i, c in enumerate(d.condition)}
        for regime, g in d.groupby("regime"):
            ax.scatter([pos[c] for c in g.condition], g[col], s=46, label=regime,
                       c=REAL_COLOR if regime == "flashing" else GEN_COLOR)
        ax.set_xticks(np.arange(len(d)))
        ax.set_xticklabels(d.condition, rotation=60, ha="right", fontsize=7)
        ax.set_xlim(-0.5, len(d) - 0.5)
        ax.set_title(title, fontsize=10)
        ax.axhline(0, color="k", lw=0.6, alpha=0.4)
        if col == "mdd":
            ax.set_ylim(0, 1)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Distribution agreement per condition, lower is better [{run_name}]",
                 fontsize=10)
    fig.tight_layout()
    from plot_style import save_figure
    save_figure(fig, out_path)
    plt.close(fig)
    print(f"wrote {os.path.basename(out_path)}")


def plot_pooled(per_cond, run_name, seed, out_path):
    """The paper-style single pooled panel, for comparison only.

    Kept behind a flag and captioned with what it hides: pooled across
    conditions, the dominant structure is experiment identity, so real and
    generated overlapping here says the condition embedding places experiments
    correctly -- which 04's width MAE already measures -- and says nothing about
    variability at a fixed condition.
    """
    import matplotlib.pyplot as plt

    R = np.vstack([c["real"] for c in per_cond.values()])
    G = np.vstack([c["gen"] for c in per_cond.values()])
    pca, tsne, n_real = _embed(R, G, seed)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2))
    for ax, emb, label in zip(axes, (pca, tsne), ("PCA", "t-SNE")):
        if emb is None:
            ax.text(0.5, 0.5, "too few\nfittable frames", ha="center",
                    va="center", transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
            continue
        ax.scatter(emb[n_real:, 0], emb[n_real:, 1], s=7, alpha=0.35,
                   c=GEN_COLOR, label="Generated", edgecolors="none")
        ax.scatter(emb[:n_real, 0], emb[:n_real, 1], s=9, alpha=0.6,
                   c=REAL_COLOR, label="Original", edgecolors="none")
        ax.set_title(label)
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].legend(fontsize=8)
    fig.suptitle(f"POOLED across conditions [{run_name}] -- dominated by experiment "
                 "identity;\nnot evidence about variability at fixed (Ja, Oh, d)",
                 fontsize=9)
    fig.tight_layout()
    from plot_style import save_figure
    save_figure(fig, out_path)
    plt.close(fig)
    print(f"wrote {os.path.basename(out_path)}")


# ---------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="cvae_final3_prod")
    ap.add_argument("--k", type=int, default=200,
                    help="generated samples per condition (needs to be a sample, not the 12 "
                         "that suffice for a mean)")
    ap.add_argument("--max_real", type=int, default=150,
                    help="real frames per experiment; 0 uses all of them")
    ap.add_argument("--n_conditions", type=int, default=6,
                    help="conditions to compare, chosen maximin over condition space")
    ap.add_argument("--all_conditions", action="store_true",
                    help="every experiment (slow: the real-side fit is the cost)")
    ap.add_argument("--held_out_only", action="store_true",
                    help="restrict to the checkpoint's own held-out experiments -- the only "
                         "honest choice for a fold checkpoint, since a production "
                         "--no_holdout model trained on every experiment")
    ap.add_argument("--include_intensity", action="store_true",
                    help="add mean brightness as a feature (cross-check only, see docstring)")
    ap.add_argument("--pooled", action="store_true",
                    help="also draw the paper-style pooled panel")
    ap.add_argument("--z_scale", type=float, default=1.0,
                    help="sample z ~ N(0, z_scale^2 I) instead of the prior. A DIAGNOSTIC "
                         "for the under-dispersion (see generate()'s docstring), not a "
                         "calibration: sweep it and watch whether MMD/MDD fall while "
                         "gen_usable_frac holds up")
    ap.add_argument("--n_perm", type=int, default=0,
                    help="permutation replicates for the MMD p-value (0 skips it)")
    ap.add_argument("--refresh_cache", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    stations = DEFAULT_STATIONS_MM
    names = list(feature_names(stations, args.include_intensity))
    # A z_scale run is a different experiment, not a better version of the
    # baseline, so it gets its own file names rather than overwriting them.
    tag = args.run_name if args.z_scale == 1.0 else f"{args.run_name}_z{args.z_scale:g}"
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    ck = load_checkpoint(checkpoint_file(args.run_name), device=device)
    model = ck.build_model(device)
    model.eval()
    print(f"{args.run_name}: epoch {ck.meta.epoch}, mode {ck.meta.mode}, "
          f"{len(ck.train_exps)} train / {len(ck.val_exps)} held-out, device={device}")

    nd_flat = load_nondim()
    nd = nd_flat.set_index(["batch", "exp"])

    if args.held_out_only:
        if not ck.val_exps:
            raise SystemExit(
                f"--held_out_only but {args.run_name} has no held-out experiments "
                f"(mode {ck.meta.mode!r}). A --no_holdout production model trained on "
                f"everything; use a fold checkpoint, or drop the flag and read the "
                f"result as in-sample.")
        keys = [tuple(map(int, k)) for k in ck.val_exps]
    else:
        keys = [tuple(map(int, k)) for k in ck.train_exps] or \
               sorted({(int(b), int(e)) for b, e in zip(nd_flat.batch, nd_flat.exp)})
    keys = [k for k in keys if os.path.exists(os.path.join(FRAMES_DIR, f"b{k[0]}_n{k[1]}.npy"))]
    if not keys:
        raise SystemExit(f"no frame files found under {FRAMES_DIR}")

    if not args.all_conditions and len(keys) > args.n_conditions:
        pts = nd.loc[keys, COND_COLS].values.astype(float)
        keys = maximin_conditions(keys, pts, args.n_conditions)
    print(f"comparing {len(keys)} conditions: "
          + ", ".join(f"b{b} n{e}" for b, e in keys))

    # regime from the width-stats table when available (same source
    # 23_effective_exponents uses); the d_mm rule is exact for this dataset
    # but is a fallback, not the authority.
    regime_of = {}
    stats_csv = os.path.join(OUT_DIR, "step01_width_stats_z15mm.csv")
    if os.path.exists(stats_csv):
        s = pd.read_csv(stats_csv)
        if "regime" in s.columns:
            regime_of = {(int(b), int(e)): r for b, e, r
                         in zip(s.batch, s.exp, s.regime)}

    real_feats = load_real_features(
        keys, {k: float(nd.loc[k].d_mm) for k in keys}, stations_mm=stations,
        max_frames=args.max_real, include_intensity=args.include_intensity,
        refresh=args.refresh_cache)

    per_cond, metric_rows, feat_rows = {}, [], []
    for (b, e) in keys:
        r = nd.loc[(b, e)]
        d_mm = float(r.d_mm)
        # 0.35 rather than <= 0.3: d_mm read from CSV or arithmetic can be
        # 0.30000000000000004, and an exact <= then silently reclassifies every
        # 0.3 mm experiment as non-flashing. The nozzles are 0.2/0.3/0.4 mm, so
        # a midpoint cut is unambiguous.
        regime = regime_of.get((b, e), "flashing" if d_mm < 0.35 else "non-flashing")
        cond_raw = np.array([r[c] for c in COND_COLS], dtype=np.float64)

        imgs = generate(model, cond_raw, ck.cond_mean, ck.cond_std, args.k,
                        device, args.seed, z_scale=args.z_scale)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN rows expected
            G = frame_features(imgs, d_mm, stations_mm=stations,
                               include_intensity=args.include_intensity)
        R = real_feats[(b, e)]

        m = distribution_metrics(R, G, names=names, n_perm=args.n_perm, seed=args.seed)
        label = f"b{b} n{e}"
        per_cond[(b, e)] = dict(real=R, gen=G,
                                title=f"{label}\nd={d_mm} mm, {regime}")
        metric_rows.append(dict(condition=label, batch=b, exp=e, d_mm=d_mm,
                                regime=regime, Ja_PZ=float(r.Ja_PZ), Oh=float(r.Oh),
                                **{k: v for k, v in m.items() if not isinstance(v, list)}))
        print(f"  {label} d={d_mm} {regime:<13} MMD={m['mmd']:.3f} "
              f"CD={m['cd_mean']:.3f} MDD={m['mdd']:.3f} "
              f"(real {m['n_real']}, gen {m['n_gen']}, "
              f"gen fittable {m['gen_usable_frac']:.0%})")
        # A low fittable fraction is itself the result, not a missing number: a
        # generated frame with no measurable width profile has failed, and
        # reporting only the survivors' metrics would flatter the model.
        if m["gen_usable_frac"] < 0.5:
            print(f"    WARNING: only {m['gen_usable_frac']:.0%} of generated frames at "
                  f"{label} admit a width fit at all. The metrics below describe the "
                  f"survivors; the failures are the more important finding.")

        for src, F in (("real", R), ("generated", G)):
            for i, row in enumerate(F):
                feat_rows.append(dict(batch=b, exp=e, d_mm=d_mm, regime=regime,
                                      source=src, frame=i, **dict(zip(names, row))))

    met = pd.DataFrame(metric_rows)
    # Pooled row: the MEAN of the per-condition metrics, not a metric on pooled
    # frames. Averaging within-condition numbers keeps the question "does
    # variability match at a fixed condition"; pooling the frames first would
    # replace it with "are experiments placed correctly".
    #
    # Only metric and count columns are averaged. A mean d_mm or a mean Ja would
    # be a number describing no experiment, sitting in a row that otherwise
    # reads like one.
    skip = {"condition", "batch", "exp", "d_mm", "regime", "Ja_PZ", "Oh"}
    num = met.drop(columns=[c for c in skip if c in met.columns]).mean(numeric_only=True)
    met = pd.concat([met, pd.DataFrame([{"condition": "POOLED", "regime": "all",
                                         **num.to_dict()}])], ignore_index=True)
    met["run_name"] = args.run_name
    met_csv = os.path.join(OUT_DIR, f"step25_metrics_{tag}.csv")
    met.to_csv(met_csv, index=False)

    feats = pd.DataFrame(feat_rows)
    feats["run_name"] = args.run_name
    feats.to_csv(os.path.join(OUT_DIR, f"step25_features_{tag}.csv"), index=False)

    show = [c for c in ("condition", "d_mm", "regime", "mmd", "cd_mean", "mdd",
                        "pvalue", "n_real", "n_gen", "gen_usable_frac") if c in met.columns]
    print("\n" + met[show].to_string(index=False))
    by = met[met.condition != "POOLED"].groupby("regime")[["mmd", "cd_mean", "mdd"]].mean()
    print("\nby regime (mean of per-condition values):")
    print(by.to_string())
    print("\n  MMD 0 = the two clouds are indistinguishable to the kernel; CD 0 = the")
    print("  features co-vary identically; MDD 0 = every marginal coincides, 1 = no")
    print("  overlap at all. All three are computed WITHIN a condition, so they measure")
    print("  frame-to-frame variability, not how far apart the experiments sit.")

    try:
        _figures(per_cond, met, names, args, tag)
    except Exception as exc:  # noqa: BLE001
        print(f"(figures skipped: {type(exc).__name__}: {exc})")

    mlflow_run = _mlflow(args.run_name)
    if mlflow_run:
        import mlflow
        pooled = met[met.condition == "POOLED"].iloc[0]
        for k in ("mmd", "cd_mean", "mdd"):
            if np.isfinite(pooled.get(k, np.nan)):
                mlflow.log_metric(f"dist_{k}", float(pooled[k]))
        for regime, row in by.iterrows():
            for k in ("mmd", "cd_mean", "mdd"):
                if np.isfinite(row[k]):
                    mlflow.log_metric(f"dist_{k}_{regime}", float(row[k]))
        mlflow.end_run()
        print(f"mlflow: logged distribution metrics to run '{args.run_name}'")

    print(f"\nwrote {os.path.basename(met_csv)} and step25_features_{tag}.csv")


def _mlflow(run_name):
    from sprayvae import mlflow_start_or_resume
    return mlflow_start_or_resume(run_name)


def _figures(per_cond, met, names, args, tag):
    import matplotlib
    matplotlib.use("Agg")

    sys.path.insert(0, os.path.dirname(CVAE_DIR))
    try:
        from plot_style import set_style, tex_safe
        set_style()
        run_label = tex_safe(args.run_name)
    except ImportError:
        run_label = args.run_name

    plot_embeddings(per_cond, run_label, args.seed,
                    os.path.join(OUT_DIR, f"step25_embedding_{tag}.pdf"))
    plot_densities(per_cond, names, run_label,
                   os.path.join(OUT_DIR, f"step25_density_{tag}.pdf"))
    plot_metrics(met, run_label,
                 os.path.join(OUT_DIR, f"step25_metrics_{tag}.pdf"))
    if args.pooled:
        plot_pooled(per_cond, run_label, args.seed,
                    os.path.join(OUT_DIR, f"step25_pooled_{tag}.pdf"))


if __name__ == "__main__":
    main()
