"""cvae step 27: does the model put the AVERAGE spray where the experiment does?

This is the companion to 25_distribution_comparison.py and it asks a different
question on purpose.

Step 25 compares clouds of frames at one condition, which is what the
generative-model literature does, and on this dataset the answer is a clear no:
the generated frames are 3-10x too alike. But that is not the claim being
published. The calibration analysis already fixes the claim -- "present this model as
a validated conditional mean / regime-transition predictor ... present the
stochastic/generative component as exploratory and currently uncalibrated" --
and under that claim frame-to-frame flicker is nuisance variation the average is
meant to remove. Step 25 measures the part that is not being claimed; this
script measures the part that is.

WHAT CHANGES WHEN YOU MOVE UP A LEVEL
-------------------------------------
Each condition contributes ONE mean spray instead of a cloud of frames, and the
56 conditions become the sample. Three consequences, all of them improvements:

  * A mean has a standard error. "Do these two averages agree" is a question
    with an answer; "do these two clouds agree" was only ever answerable as a
    distance with no natural scale. Every comparison below is therefore
    reported against the measurement uncertainty of the means themselves.

  * The pairs are PAIRED -- same condition, two methods -- so the honest
    statistics are the paired ones. A parity plot and an R2 against the 1:1
    line say more, and say it more directly, than any distributional distance
    between two point clouds of 56.

  * PCA and t-SNE finally do something defensible. In step 25 they embed
    frames, where the generated cloud is nearly degenerate; t-SNE in particular
    expands dense clusters aggressively, so it manufactures visual separation
    out of exactly the under-dispersion it is supposed to be revealing, and
    the separation it shows is louder than the evidence. Here the points are 56
    condition means against 56, spread across the whole measured range, which
    is what those methods are for. t-SNE is still the weakest panel at n=112
    and is off by default (--tsne turns it on); the parity plots are the
    evidence.

TWO WAYS TO AVERAGE, AND THEY ARE NOT THE SAME
----------------------------------------------
"The average spray" is ambiguous and the ambiguity is measurable, so both are
computed for both sides:

  mean-of-fits  fit every frame, then average the fitted features.
  fit-of-mean   average the frames into one image, then fit that image once.

They differ whenever the width measurement is nonlinear over the frame
distribution, which a Gaussian fit to a flickering plume certainly is. The
fit-of-mean is the more natural object for a conditional-mean claim (it is the
average picture, which is what the model outputs when you average its samples),
while the mean-of-fits is what 04_validate_gaussian.py effectively reports. The
`mean_of_fits_vs_fit_of_mean` columns record the gap so that a later
disagreement between this script and step 04 has an explanation on file rather
than becoming a mystery.

Analysis only: no retraining, no checkpoint written. CPU is fine.

Usage:
  python 27_mean_spray_comparison.py --run_name cvae_final3_prod
  python 27_mean_spray_comparison.py --run_name cvae_final2_f0 --held_out_only
  python 27_mean_spray_comparison.py --run_name cvae_final3_prod --tsne --n_images 8

Outputs (all in output/):
  step27_condition_means_{run}.csv   one row per condition, both averaging routes
  step27_feature_agreement_{run}.csv per feature: R2, slope, bias, frac within 2 SE
  step27_parity_{run}.pdf            the evidence: real mean vs generated mean
  step27_population_pca_{run}.pdf     PCA overlay ACROSS conditions,
                                     flashing vs non-flashing marked
  step27_population_density_{run}.pdf marginal densities ACROSS conditions
  step27_mean_images_{run}.pdf       average real image vs average generated image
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
        condition_mean,
        feature_names,
        frame_features,
        load_real_features,
        load_real_frames,
        paired_comparison,
        shape_features,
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
from sprayvae.width import fit_image_profile, normalize_cond  # noqa: E402

COND_COLS = ["ln_Ja", "ln_Oh", "ln_d"]

#: Features given their own parity panel. All eight go in the CSV; these four
#: carry the physics and fit on a readable page -- one absolute width, the
#: spreading exponent, the near-field angle, the scale-free shape.
KEY_FEATURES = ("w_over_d_z5mm", "spread_exponent", "cone_half_angle_deg", "shape_ratio")
# The paper's parity figure (Fig. 3) shows the three features its caption
# describes; shape_ratio stays in the CSVs and the population-density panels.
PARITY_FEATURES = ("w_over_d_z5mm", "spread_exponent", "cone_half_angle_deg")

REAL_COLOR = "#D55E00"
GEN_COLOR = "#0072B2"


def generate(model, cond_raw, cond_mean_, cond_std, k, device, seed):
    """k samples from (Ja, Oh, d) alone, z from the prior -- generation, not
    reconstruction, the same protocol 04_validate_gaussian.py uses. The CPU
    generator keeps z identical on GPU and CPU."""
    cn = normalize_cond(np.asarray(cond_raw, dtype=np.float64), cond_mean_, cond_std)
    cond = torch.from_numpy(cn.astype(np.float32))[None].repeat(k, 1).to(device)
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(k, model.latent_dim, generator=g).to(device)
    with torch.no_grad():
        return model.decode(z, cond).cpu().numpy()[:, 0].astype(np.float64)


def fit_of_mean(frames, d_mm, stations, include_intensity):
    """Average the frames into one image, then fit that image once."""
    img = np.asarray(frames, dtype=np.float64).mean(axis=0)
    z_mm, w_mm, _ = fit_image_profile(img)
    return img, shape_features(z_mm, w_mm, d_mm, stations_mm=stations,
                               image=img, include_intensity=include_intensity)


def ssim_scalar(a, b):
    from sprayvae.losses import ssim_map

    x = torch.from_numpy(np.asarray(a, dtype=np.float32))[None, None]
    y = torch.from_numpy(np.asarray(b, dtype=np.float32))[None, None]
    with torch.no_grad():
        return float(ssim_map(x, y).mean())


# ------------------------------------------------------------------- figures


def plot_parity(df, names, run_label, out_path, which=PARITY_FEATURES):
    """Real mean vs generated mean, one panel per feature, with 1:1.

    The central figure. A point on the dashed line is a condition whose average
    spray the model reproduces; the error bars are 2 standard errors of each
    mean, so a point whose bars cross the line is one where the disagreement
    could be sampling noise. The fitted line's slope is the range compression
    The scaling-law comparison reported for width alone -- below 1 means wide sprays
    come out too narrow and narrow ones too wide.
    """
    import matplotlib.pyplot as plt

    feats = [f for f in which if f in names]
    stations = stations_in(names)
    fig, axes = plt.subplots(1, len(feats), figsize=(3.6 * len(feats), 3.9),
                             squeeze=False)
    for i, (ax, feat) in enumerate(zip(axes[0], feats)):
        r = df[f"real_{feat}"].values
        g = df[f"gen_{feat}"].values
        re_ = df.get(f"real_sem_{feat}", pd.Series(np.zeros(len(df)))).values
        ge_ = df.get(f"gen_sem_{feat}", pd.Series(np.zeros(len(df)))).values
        ok = np.isfinite(r) & np.isfinite(g)
        lo = float(np.nanmin(np.concatenate([r[ok], g[ok]]))) if ok.any() else 0.0
        hi = float(np.nanmax(np.concatenate([r[ok], g[ok]]))) if ok.any() else 1.0
        pad = 0.08 * (hi - lo or 1.0)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1, zorder=1)
        for regime, mark in (("flashing", "o"), ("non-flashing", "s")):
            m = ok & (df.regime == regime).values
            if not m.any():
                continue
            ax.errorbar(r[m], g[m], xerr=2 * re_[m], yerr=2 * ge_[m], fmt=mark,
                        ms=5, lw=0, elinewidth=0.8, capsize=0, alpha=0.85,
                        color=REAL_COLOR if regime == "flashing" else GEN_COLOR,
                        label=regime, zorder=3)
        if ok.sum() > 2 and np.ptp(r[ok]) > 0:
            sl, ic = np.polyfit(r[ok], g[ok], 1)
            xs = np.array([lo - pad, hi + pad])
            ax.plot(xs, sl * xs + ic, "-", color="0.35", lw=1.2, zorder=2)
            ss_tot = float(((r[ok] - r[ok].mean()) ** 2).sum())
            r2 = 1 - float(((g[ok] - r[ok]) ** 2).sum()) / ss_tot if ss_tot > 0 else np.nan
            ax.annotate(f"$R^2_{{1:1}}$ = {r2:.2f}\nslope = {sl:.2f}",
                        xy=(0.04, 0.96), xycoords="axes fraction", va="top",
                        fontsize="small",
                        bbox=dict(boxstyle="round,pad=0.25", fc="w", ec="0.75", alpha=0.9))
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        # parity panels are square: equal limits AND equal aspect, so the 1:1
        # line runs corner to corner and deviations read the same both ways
        ax.set_aspect("equal", adjustable="box")
        # no figure title: short axis labels, and the quantity sits beside the
        # panel letter, matching the paper caption's (a)-(c). (Long labels like
        # "experiment: half-angle [deg]" overflow a square panel at paper font size.)
        title, unit = pretty_feature(feat, stations)
        quantity = title.replace("near-field ", "")
        if "[deg]" in unit:
            quantity += " [deg]"
        ax.set_xlabel("experiment")
        ax.set_ylabel("model")
        ax.text(0.0, 1.03, f"({chr(97 + i)}) {quantity}", transform=ax.transAxes,
                ha="left", va="bottom")
    axes[0][0].legend(loc="lower right")  # legend.fontsize from set_style
    fig.suptitle("Average spray per condition: model vs experiment  "
                 f"[{run_label}]\ndashed = 1:1, grey = fit, bars = $\\pm2$ SE of each mean",
                 fontsize=10)
    fig.tight_layout()
    from plot_style import save_figure
    save_figure(fig, out_path)
    plt.close(fig)
    print(f"wrote {os.path.basename(out_path)}")


# Feature names are column-safe, not slide-safe. One place to make them read
# like physics, used by the density panels' titles and axis labels.
PRETTY = {
    "spread_exponent": ("spreading exponent", "$a$ in $W \\propto z^{a}$ [-]"),
    "cone_half_angle_deg": ("near-field cone half-angle", "half-angle [deg]"),
    "mean_intensity": ("mean brightness", "mean pixel value [-]"),
}


def stations_in(names):
    """The axial stations (mm) behind the w_over_d_z*mm columns, in order."""
    return tuple(float(n[len("w_over_d_z"):-2]) for n in names
                 if n.startswith("w_over_d_z") and n.endswith("mm"))


def pretty_feature(feat, stations=()):
    """(title, x-axis label) for a feature name.

    shape_ratio is W at the LAST station over W at the FIRST one
    (shape_features() in sprayvae/distribution.py), so its label is built from
    the stations actually in use rather than written out -- change
    DEFAULT_STATIONS_MM and the axis follows instead of quietly lying.
    """
    if feat == "shape_ratio":
        if len(stations) >= 2:
            return ("profile shape ratio",
                    f"$W$({stations[-1]:g} mm) / $W$({stations[0]:g} mm) [-]")
        return ("profile shape ratio", "far station / near station [-]")
    if feat in PRETTY:
        return PRETTY[feat]
    if feat.startswith("w_over_d_z"):
        z = feat[len("w_over_d_z"):].replace("mm", "")
        return (f"$W/d$ at $z$ = {z} mm", "$W/d$ [-]")
    return (feat.replace("_", " "), feat.replace("_", " "))


def _regime_marker(regime):
    return "s" if regime == "non-flashing" else "o"


def plot_population_pca(df, names, run_label, out_path, use_tsne=False):
    """The 56 real mean sprays against the 56 generated ones, in one embedding.

    This is the step-25 figure done at the level the model is claimed at: each
    dot is one condition's AVERAGE spray, not one frame. Overlap here means the
    model reproduces the range of average sprays the experiments span. Because
    the points are paired, this is a weaker statement than the parity plots --
    two clouds can overlap while every individual pair is wrong -- so read it as
    context for the parity figure, not as a substitute.

    Colour is the source (experiment/model) and MARKER is the regime, so the
    detached cluster at low PC1 can be read for what it is rather than guessed
    at: in this dataset every non-flashing condition is a 0.4 mm nozzle, and
    the two regimes are fully separated along PC1 (no overlap). The dashed box
    and its caption are drawn from the data, not hard-coded, so they stay
    honest if the regime labels or the experiment set change.

    Split out of the old combined `plot_population` figure (PCA + densities in
    one row) so the embedding and the marginals can go on a slide separately.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch
    from sklearn.decomposition import PCA

    R = df[[f"real_{f}" for f in names]].values
    G = df[[f"gen_{f}" for f in names]].values
    ok = np.isfinite(R).all(1) & np.isfinite(G).all(1)
    R, G = R[ok], G[ok]
    regime = df.regime.values[ok] if "regime" in df.columns else np.array([""] * len(R))
    d_mm = df.d_mm.values[ok] if "d_mm" in df.columns else np.full(len(R), np.nan)

    Rs, Gs, _ = standardise(R, G)
    P = np.vstack([Rs, Gs])
    if len(P) <= 2 or not np.isfinite(P).all():
        print("skipping population PCA: not enough finite conditions")
        return
    n = len(Rs)
    ncol = 2 if use_tsne else 1
    # Sized for a slide: every font is set explicitly here rather than left to
    # the rcParams, because this figure is shown large and the defaults read as
    # small at that size.
    fig, axes = plt.subplots(1, ncol, figsize=(8.4 if ncol == 1 else 12.0, 4.4),
                             squeeze=False)
    pca = PCA(n_components=2, random_state=0)
    emb = pca.fit_transform(P)
    ev = pca.explained_variance_ratio_

    def scatter_pairs(ax, e):
        for i in range(n):        # join each pair: the pairing is the point
            ax.plot([e[i, 0], e[n + i, 0]], [e[i, 1], e[n + i, 1]],
                    "-", color="0.72", lw=0.5, zorder=0)
        for reg in sorted(set(regime)):
            m = regime == reg
            mk = _regime_marker(reg)
            ax.scatter(e[n:][m, 0], e[n:][m, 1], s=34, alpha=0.8, c=GEN_COLOR,
                       marker=mk, edgecolors="none", zorder=3)
            ax.scatter(e[:n][m, 0], e[:n][m, 1], s=34, alpha=0.8, c=REAL_COLOR,
                       marker=mk, edgecolors="none", zorder=3)

    ax = axes[0][0]
    scatter_pairs(ax, emb)

    nf = regime == "non-flashing"
    if nf.any() and not nf.all():
        pts = np.vstack([emb[:n][nf], emb[n:][nf]])
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        px, py = 0.05 * np.ptp(emb[:, 0]), 0.06 * np.ptp(emb[:, 1])
        ax.add_patch(FancyBboxPatch(
            (x0 - px, y0 - py), (x1 - x0) + 2 * px, (y1 - y0) + 2 * py,
            boxstyle="round,pad=0.02,rounding_size=0.25",
            fc="none", ec="0.45", ls=(0, (4, 2)), lw=0.9, zorder=1))
        ds = sorted({float(v) for v in d_mm[nf] if np.isfinite(v)})
        dtxt = (f" (all $d$ = {ds[0]:g} mm)" if len(ds) == 1 else
                f" ($d$ = {', '.join(f'{v:g}' for v in ds)} mm)" if ds else "")
        ax.text((x0 + x1) / 2, y1 + 1.6 * py, f"non-flashing{dtxt}",
                ha="center", va="bottom", fontsize=11.5, color="0.25")
    ax.set_aspect("equal", adjustable="datalim")
    # $\\%$, not a bare %: under text.usetex=True a bare percent starts a LaTeX
    # COMMENT and silently eats the rest of the label ("PC1 (86"). Math-mode
    # \\% renders correctly under both usetex and the mathtext fallback.
    ax.set_xlabel(f"PC1 ({100 * ev[0]:.0f}$\\%$ of variance)", fontsize=12)
    ax.set_ylabel(f"PC2 ({100 * ev[1]:.0f}$\\%$)", fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])
    if use_tsne:       # only worth a panel title when there are two panels
        ax.set_title("PCA of condition means", fontsize=12.5)

    if use_tsne:
        from sklearn.manifold import TSNE
        ax = axes[0][1]
        if len(P) > 10:
            perp = max(5.0, min(30.0, (len(P) - 1) / 3.0))
            scatter_pairs(ax, TSNE(n_components=2, random_state=0, perplexity=perp,
                                   init="pca").fit_transform(P))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("t-SNE of condition means (weakest panel, see docstring)",
                     fontsize=12.5)

    handles = [Line2D([], [], ls="", marker="o", ms=6, color=REAL_COLOR,
                      label="experiment"),
               Line2D([], [], ls="", marker="o", ms=6, color=GEN_COLOR, label="model"),
               Line2D([], [], ls="", marker="o", ms=6, color="0.45", label="flashing"),
               Line2D([], [], ls="", marker="s", ms=6, color="0.45",
                      label="non-flashing"),
               Line2D([], [], color="0.72", lw=0.8, label="same condition")]
    fig.legend(handles=handles, fontsize=11, loc="lower center", ncol=5,
               frameon=False, handlelength=1.3, columnspacing=1.8,
               markerscale=1.2, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Population of AVERAGE sprays: model vs experiment  "
                 f"[{run_label}]\ncolour = source, marker = regime, "
                 "grey line joins each pair", fontsize=12.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    from plot_style import save_figure
    save_figure(fig, out_path)
    plt.close(fig)
    print(f"wrote {os.path.basename(out_path)}")


def plot_population_density(df, names, run_label, out_path, which=KEY_FEATURES):
    """Kernel-density overlays of the per-condition marginals, real vs generated.

    Companion to plot_population_pca (they were one figure until the two halves
    were needed on separate slides). Each curve is a KDE over the ~56 condition
    MEANS, so a match means the model spans the same range of average sprays --
    it says nothing about frame-to-frame spread, which is step 25's job.
    """
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde

    feats = [f for f in which if f in names]
    if not feats:
        print("skipping population densities: no key features present")
        return
    fig, axes = plt.subplots(1, len(feats), figsize=(3.6 * len(feats), 3.7),
                             squeeze=False)
    for ax, feat in zip(axes[0], feats):
        for vals, color, label in ((df[f"real_{feat}"].values, REAL_COLOR, "experiment"),
                                   (df[f"gen_{feat}"].values, GEN_COLOR, "model")):
            v = vals[np.isfinite(vals)]
            if v.size < 5 or np.ptp(v) <= 0:
                continue
            xs = np.linspace(v.min(), v.max(), 200)
            try:
                ys = gaussian_kde(v)(xs)
            except np.linalg.LinAlgError:
                continue
            ax.plot(xs, ys, color=color, lw=1.4, label=label)
            ax.fill_between(xs, ys, color=color, alpha=0.28)
        title, xlab = pretty_feature(feat, stations_in(names))
        ax.set_title(title, fontsize=12.5)
        ax.set_xlabel(xlab, fontsize=11.5)
        ax.set_yticks([])
        ax.tick_params(labelsize=11)
    axes[0][0].set_ylabel("density of conditions [a.u.]", fontsize=11.5)
    axes[0][0].legend(fontsize=11)
    fig.suptitle("Across all conditions: the population of AVERAGE sprays  "
                 f"[{run_label}]", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    from plot_style import save_figure
    save_figure(fig, out_path)
    plt.close(fig)
    print(f"wrote {os.path.basename(out_path)}")


def plot_mean_images(images, run_label, out_path):
    """Average real frame, average generated frame, and their difference.

    The most direct form of the question -- the two average pictures side by
    side -- with a signed difference map so a disagreement can be located rather
    than only scored. The difference is on a symmetric scale about zero so blue
    and red mean too-dim and too-bright rather than just "different".
    """
    import matplotlib.pyplot as plt

    n = len(images)
    fig, axes = plt.subplots(3, n, figsize=(2.3 * n, 7.0), squeeze=False)
    for j, item in enumerate(images):
        vmax = float(np.abs(item["diff"]).max()) or 1.0
        for i, (key, cmap, kw) in enumerate((
                ("real", "gray", dict(vmin=0, vmax=1)),
                ("gen", "gray", dict(vmin=0, vmax=1)),
                ("diff", "coolwarm", dict(vmin=-vmax, vmax=vmax)))):
            ax = axes[i][j]
            im = ax.imshow(item[key], cmap=cmap, **kw)
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel({"real": "experiment (mean)",
                               "gen": "model (mean)",
                               "diff": "model $-$ experiment"}[key], fontsize=8)
            if i == 0:
                ax.set_title(f"{item['label']}\nd={item['d_mm']} mm, "
                             f"SSIM={item['ssim']:.3f}", fontsize=8)
            if i == 2:
                fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"Average real frame vs average generated frame  [{run_label}]",
                 fontsize=10)
    fig.tight_layout()
    from plot_style import save_figure
    save_figure(fig, out_path)
    plt.close(fig)
    print(f"wrote {os.path.basename(out_path)}")


# ---------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="cvae_final3_prod")
    ap.add_argument("--k", type=int, default=64,
                    help="generated samples per condition. Fewer are needed than in step 25 "
                         "because only their MEAN is used, and its standard error falls as "
                         "1/sqrt(k)")
    ap.add_argument("--max_real", type=int, default=0,
                    help="real frames per experiment; 0 uses all of them, which is what a "
                         "mean wants")
    ap.add_argument("--held_out_only", action="store_true",
                    help="restrict to the checkpoint's own held-out experiments -- the only "
                         "honest choice for a fold checkpoint")
    ap.add_argument("--n_images", type=int, default=6,
                    help="conditions shown in the mean-image figure")
    ap.add_argument("--tsne", action="store_true",
                    help="add a t-SNE panel (weakest evidence here; see the docstring)")
    ap.add_argument("--include_intensity", action="store_true")
    ap.add_argument("--refresh_cache", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    stations = DEFAULT_STATIONS_MM
    names = list(feature_names(stations, args.include_intensity))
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
                f"(mode {ck.meta.mode!r}). Use a fold checkpoint, or drop the flag and "
                f"read the result as in-sample.")
        keys = [tuple(map(int, k)) for k in ck.val_exps]
    else:
        keys = [tuple(map(int, k)) for k in ck.train_exps] or \
               sorted({(int(b), int(e)) for b, e in zip(nd_flat.batch, nd_flat.exp)})
    keys = [k for k in keys
            if os.path.exists(os.path.join(FRAMES_DIR, f"b{k[0]}_n{k[1]}.npy"))]
    if not keys:
        raise SystemExit(f"no frame files found under {FRAMES_DIR}")
    print(f"comparing average sprays at {len(keys)} conditions")

    regime_of = {}
    stats_csv = os.path.join(OUT_DIR, "step01_width_stats_z15mm.csv")
    if os.path.exists(stats_csv):
        s = pd.read_csv(stats_csv)
        if "regime" in s.columns:
            regime_of = {(int(b), int(e)): r for b, e, r in zip(s.batch, s.exp, s.regime)}

    real_feats = load_real_features(
        keys, {k: float(nd.loc[k].d_mm) for k in keys}, stations_mm=stations,
        max_frames=args.max_real, include_intensity=args.include_intensity,
        refresh=args.refresh_cache)

    rows, images = [], []
    for (b, e) in keys:
        r = nd.loc[(b, e)]
        d_mm = float(r.d_mm)
        # 0.35 midpoint: d_mm from a CSV can be 0.30000000000000004, and an
        # exact <= 0.3 silently reclassifies every 0.3 mm nozzle.
        regime = regime_of.get((b, e), "flashing" if d_mm < 0.35 else "non-flashing")
        cond_raw = np.array([r[c] for c in COND_COLS], dtype=np.float64)

        R = real_feats[(b, e)]
        gen_imgs = generate(model, cond_raw, ck.cond_mean, ck.cond_std, args.k,
                            device, args.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN rows expected
            G = frame_features(gen_imgs, d_mm, stations_mm=stations,
                               include_intensity=args.include_intensity)
            rm, rsem, rn = condition_mean(R)
            gm, gsem, gn = condition_mean(G)
            real_img, r_fit_mean = fit_of_mean(
                load_real_frames(b, e, args.max_real), d_mm, stations,
                args.include_intensity)
            gen_img, g_fit_mean = fit_of_mean(gen_imgs, d_mm, stations,
                                              args.include_intensity)

        ssim = ssim_scalar(real_img, gen_img)
        row = dict(batch=b, exp=e, d_mm=d_mm, regime=regime,
                   Ja_PZ=float(r.Ja_PZ), Oh=float(r.Oh),
                   n_real_frames=len(R), n_gen_frames=len(G),
                   ssim_mean_images=ssim,
                   mse_mean_images=float(np.mean((gen_img - real_img) ** 2)))
        for j, nm in enumerate(names):
            row[f"real_{nm}"] = rm[j]
            row[f"gen_{nm}"] = gm[j]
            row[f"real_sem_{nm}"] = rsem[j]
            row[f"gen_sem_{nm}"] = gsem[j]
            row[f"real_n_{nm}"] = int(rn[j])
            row[f"realfit_of_mean_{nm}"] = r_fit_mean[j]
            row[f"genfit_of_mean_{nm}"] = g_fit_mean[j]
        rows.append(row)
        images.append(dict(label=f"b{b} n{e}", d_mm=d_mm, ssim=ssim,
                           real=real_img, gen=gen_img, diff=gen_img - real_img))
        print(f"  b{b} n{e} d={d_mm} {regime:<13} SSIM(mean images)={ssim:.3f}  "
              f"W/d@5mm exp {rm[1]:.2f} vs model {gm[1]:.2f}")

    df = pd.DataFrame(rows)
    df["run_name"] = args.run_name
    means_csv = os.path.join(OUT_DIR, f"step27_condition_means_{args.run_name}.csv")
    df.to_csv(means_csv, index=False)

    R = df[[f"real_{n}" for n in names]].values
    G = df[[f"gen_{n}" for n in names]].values
    Rse = df[[f"real_sem_{n}" for n in names]].values
    Gse = df[[f"gen_sem_{n}" for n in names]].values
    agree, _ = paired_comparison(R, G, Rse, Gse, names=names)
    agree_df = pd.DataFrame(agree)
    agree_df["run_name"] = args.run_name
    agree_csv = os.path.join(OUT_DIR, f"step27_feature_agreement_{args.run_name}.csv")
    agree_df.to_csv(agree_csv, index=False)

    print("\nPer-feature agreement of the AVERAGE spray, across "
          f"{len(df)} conditions:\n")
    show = agree_df[["feature", "r2", "slope", "rel_bias", "mae",
                     "pearson", "frac_within_2se"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
    print("\n  r2      against the 1:1 line, not a fitted line: 1.0 = the model lands on")
    print("          the measured average everywhere; 0 = no better than predicting one")
    print("          value for every condition; negative = worse than that.")
    print("  slope   below 1 is range compression -- wide sprays generated too narrow")
    print("          and narrow ones too wide (the scaling-law comparison saw this for width alone).")
    print("  pearson the ordering only. High pearson with low r2 means the model ranks")
    print("          the conditions correctly but mis-scales them -- fixable by a")
    print("          recalibration, unlike a low pearson.")
    print("  frac_within_2se  how often the disagreement is within the combined")
    print("          standard error of the two means. A demanding test with hundreds of")
    print("          frames per condition; read it as 'explainable by sampling noise",
          "alone',\n          not as a pass mark.")

    # The two averaging routes, compared. Reported rather than chosen between:
    # a later disagreement with step 04 should have a number attached already.
    gaps = []
    for nm in names:
        for side in ("real", "gen"):
            a = df[f"{side}_{nm}"].values
            bb = df[f"{'realfit' if side == 'real' else 'genfit'}_of_mean_{nm}"].values
            m = np.isfinite(a) & np.isfinite(bb) & (np.abs(a) > 0)
            if m.sum() > 2:
                gaps.append(dict(feature=nm, side=side,
                                 median_rel_gap=float(np.median((bb[m] - a[m]) / np.abs(a[m])))))
    if gaps:
        gdf = pd.DataFrame(gaps).pivot(index="feature", columns="side",
                                       values="median_rel_gap")
        print("\nfit-of-mean minus mean-of-fits, median relative gap:")
        print(gdf.to_string(float_format=lambda v: f"{v:+7.3f}"))
        print("  Non-zero means averaging the images and averaging the fits are not the")
        print("  same measurement. Large values on the real side are a property of the")
        print("  data, not of the model.")

    print(f"\nSSIM(mean real image, mean generated image): "
          f"median {df.ssim_mean_images.median():.3f}, "
          f"range {df.ssim_mean_images.min():.3f}-{df.ssim_mean_images.max():.3f}")
    by = df.groupby("regime").ssim_mean_images.agg(["median", "count"])
    print(by.to_string())

    try:
        _figures(df, agree_df, names, images, args)
    except Exception as exc:  # noqa: BLE001
        print(f"(figures skipped: {type(exc).__name__}: {exc})")

    print(f"\nwrote {os.path.basename(means_csv)} and {os.path.basename(agree_csv)}")


def _figures(df, agree_df, names, images, args):
    import matplotlib
    matplotlib.use("Agg")

    sys.path.insert(0, os.path.dirname(CVAE_DIR))
    try:
        from plot_style import set_style, tex_safe
        # Fig. 3 spans the text width in the paper (~0.5x), so text is set
        # large here to land at ~8-9 pt in print.
        set_style(scale=1.5)
        label = tex_safe(args.run_name)
    except ImportError:
        label = args.run_name

    plot_parity(df, names, label,
                os.path.join(OUT_DIR, f"step27_parity_{args.run_name}.pdf"))
    plot_population_pca(df, names, label,
                        os.path.join(OUT_DIR, f"step27_population_pca_{args.run_name}.pdf"),
                        use_tsne=args.tsne)
    plot_population_density(df, names, label,
                            os.path.join(OUT_DIR,
                                         f"step27_population_density_{args.run_name}.pdf"))
    if images:
        pick = images[:max(1, args.n_images)]
        plot_mean_images(pick, label,
                         os.path.join(OUT_DIR, f"step27_mean_images_{args.run_name}.pdf"))


if __name__ == "__main__":
    main()
