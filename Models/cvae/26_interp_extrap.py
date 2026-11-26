"""cvae step 26: interpolation vs extrapolation -- how error grows with
distance from the measured conditions.

The training-domain analysis ends by naming this analysis and not doing it: the gap
ratio it introduced "is not a calibrated error bar: turning gap_ratio into an
expected width error needs a leave-one-experiment-out sweep of error against
distance-to-nearest-remaining-condition -- the natural next analysis, and the
honest way to publish a usable operating envelope." This script is that sweep.

It is also the closest this dataset admits to the interpolation/extrapolation
figure in J. Appl. Phys. 136, 064902 (2024), Fig. 6, where a cVAE's MSE and
SSIM are plotted against the conditioning variable with the interpolation band
marked. THE DIFFERENCE MATTERS AND IS NOT COSMETIC. That paper's conditions are
rotations and translations of synthetic cards, so ground truth exists at every
condition, measured or not: you can rotate a card by 47 degrees and compare. Here
the condition is a physical injection state, and outside the 56 measured
experiments there IS NO ground-truth spray image -- not withheld, not expensive,
simply nonexistent. An MSE-against-truth surface over unmeasured (Ja, Oh, d) is
therefore not something this dataset can produce, and drawing one would mean
inventing the reference.

So the script reports two things instead of one, and keeps them separate:

PART A -- GROUND-TRUTHED, and the result to quote.
  The 5-fold cross-validation already holds every experiment out exactly once,
  so each experiment has an honest width MAE (and SSIM) from a model that never
  saw it. What was never computed is how far each held-out condition sat from
  the conditions its own fold DID train on. Pair the two and the gap ratio
  becomes an error axis: error against distance-to-data, entirely within
  measured ground truth, no generation required -- it reads the existing
  step04_/step06_ CSVs.

  Two distances are reported, because they answer different questions:
    gap_ratio_fold   distance to that fold's own ~45 training conditions.
                     What the model actually had. 5-fold removes ~11
                     experiments at once, so the model stood further from the
                     data than a production model trained on all 56 does.
    gap_ratio_loeo   distance to all 55 other conditions -- the true
                     leave-one-experiment-out distance section 16 asks for, and
                     what a deployed model's envelope should be read against.
  Quote the LOEO column for the envelope and the fold column for the error,
  and say which is which. Both are measured in ONE fixed metric so that five
  folds can share an axis -- see gap_ratios(), which explains why letting each
  fold set its own axis scaling silently ruins the comparison.

PART B -- NOT GROUND-TRUTHED, and labelled as such on the figure.
  A sweep of the production model across and beyond the measured range. Since
  no reference image exists off the measured set, the surface is NOT an error.
  What is plotted is (i) the gap ratio, which is exact and needs no reference,
  (ii) SSIM between the generated mean and the nearest MEASURED experiment's
  real mean frame -- a drift measure, not an accuracy, and (iii) the fraction
  of generated frames that admit a width fit at all, which is how the known
  failure mode announces itself (section 16's d = 1.5 mm case produced two
  vertical stripes and a width fit reporting 20-30 mm on a 15 mm crop).
  Part A is what calibrates Part B: the error-vs-gap_ratio curve says what a
  given gap ratio costs, and Part B says which gap ratio a requested condition
  has.

Analysis only. Part A needs no checkpoint and no GPU; Part B needs the
production checkpoint.

Usage:
  python 26_interp_extrap.py --folds cvae_final2_f0 cvae_final2_f1 cvae_final2_f2 cvae_final2_f3 cvae_final2_f4
  python 26_interp_extrap.py --skip_sweep                  # Part A only, seconds
  python 26_interp_extrap.py --run_name cvae_final3_prod --axes Ja d --grid 13

Outputs (all in output/):
  step26_error_vs_distance.csv          per experiment: MAE, SSIM, both gap ratios
  step26_error_vs_distance.pdf          Part A -- the calibration curve
  step26_sweep_{run}.csv                grid point: gap ratio and the surrogates
  step26_sweep_1d_{run}.pdf             Part B -- JAP Fig 6(a) analogue
  step26_sweep_2d_{run}.pdf             Part B -- JAP Fig 6(b,c) analogue
"""
import argparse
import glob
import os
import re

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sprayvae.data import condition_points, load_nondim  # noqa: E402
from sprayvae.domain import axis_scale, nearest, training_gaps  # noqa: E402
from sprayvae.paths import CVAE_DIR, FRAMES_DIR, OUT_DIR, checkpoint_file  # noqa: E402
from sprayvae.width import fit_image_profile, normalize_cond  # noqa: E402

AXIS_OF = {"Ja": 0, "Oh": 1, "d": 2}
AXIS_LABEL = {"Ja": "$Ja_{PZ}$", "Oh": "$Oh$", "d": "$d$ [mm]"}
REAL_COLOR = "#D55E00"
GEN_COLOR = "#0072B2"


# ------------------------------------------------------------------- part A


def fold_assignment(n_folds=5, seed=0):
    """The cached, deterministic k-fold partition every fold's training run used.

    Read rather than recomputed: data.make_or_load_kfold_assignment writes it
    once precisely so the partition cannot drift between runs, and recomputing
    it here would reintroduce exactly the drift that file exists to prevent.
    """
    path = os.path.join(OUT_DIR, f"kfold_assignment_k{n_folds}_seed{seed}.csv")
    if not os.path.exists(path):
        raise SystemExit(
            f"no k-fold assignment at {path}. It is written by the first "
            f"k-fold training run; without it, which experiments a fold trained "
            f"on can only be guessed, and a guessed partition would silently "
            f"mis-assign the distances this whole analysis is about.")
    df = pd.read_csv(path)
    return {(int(r.batch), int(r.exp)): int(r.fold) for r in df.itertuples()}


def read_fold_metrics(runs):
    """Pool the per-fold step04 width MAE and step06 SSIM CSVs.

    These are the honest held-out numbers already on disk -- nothing is
    regenerated, so Part A cannot disagree with what section 11's table reports.
    """
    rows = []
    for run in runs:
        p4 = os.path.join(OUT_DIR, f"step04_gaussian_validation_{run}.csv")
        if not os.path.exists(p4):
            print(f"  (skipping {run}: no {os.path.basename(p4)})")
            continue
        d = pd.read_csv(p4)[["batch", "exp", "d_mm", "regime", "mae_mm"]].copy()
        p6 = os.path.join(OUT_DIR, f"step06_ssim_{run}.csv")
        if os.path.exists(p6):
            s = pd.read_csv(p6)[["batch", "exp", "ssim_mean"]]
            d = d.merge(s, on=["batch", "exp"], how="left")
        else:
            d["ssim_mean"] = np.nan
        d["fold_run"] = run
        d["campaign"] = campaign_of(run)
        rows.append(d)
    if not rows:
        raise SystemExit(
            "found no step04_gaussian_validation_*.csv for the requested folds. "
            "Run 04_validate_gaussian.py for each fold checkpoint first, or pass "
            "--folds with the run names that do exist (see output/).")
    return pd.concat(rows, ignore_index=True)


def campaign_of(run):
    """The training campaign a fold run belongs to: its name minus the _f<n>.

    `cvae_final2_f3` -> `cvae_final2`. This matters because output/ holds several
    INDEPENDENT k-fold campaigns -- cvae_final2 (the section 11 winning config),
    cvae_batch3 (pre-sweep defaults), cvae_kfold (older still), plus one-fold
    ablations like cvae_ssim0.1_f0 and cvae_ww0_f0. Each scores the same 56
    experiments with a different model, so pooling them puts four MAE values on
    one experiment and makes the spread across rows reflect WHICH CONFIG the row
    came from rather than anything about the condition. That is the pooling
    confound from the interpretability analysis in a new place, and it silently destroys the correlation this
    script exists to measure.
    """
    return re.sub(r"_f\d+$", "", run)


def campaign_table(runs, assign):
    """One row per campaign: how many folds it has and what it covers.

    Printed before any correlation, so a campaign that is not a complete
    partition of the experiments (an ablation run on fold 0 only, say) is visible
    as such rather than being averaged in as if it were one.
    """
    rows = []
    for camp in sorted({campaign_of(r) for r in runs}):
        members = sorted(r for r in runs if campaign_of(r) == camp)
        scored = set()
        for r in members:
            p4 = os.path.join(OUT_DIR, f"step04_gaussian_validation_{r}.csv")
            if os.path.exists(p4):
                df = pd.read_csv(p4)
                scored |= {(int(b), int(e)) for b, e in zip(df.batch, df.exp)}
        covered = scored & set(assign)
        rows.append(dict(campaign=camp, n_folds=len(members),
                         n_experiments=len(covered),
                         complete=len(covered) == len(assign),
                         runs=" ".join(members)))
    return pd.DataFrame(rows).sort_values(
        ["complete", "n_experiments"], ascending=[False, False]).reset_index(drop=True)


def gap_ratios(query_key, train_keys, nd, scale):
    """gap_ratio of one condition against a given training set, in a FIXED metric.

    `scale` is passed in rather than derived from `train_keys`, and that is the
    whole point. sprayvae.domain standardises each ln axis by the spread of the
    points it is handed, which is correct for a single deployed checkpoint but
    wrong here: this analysis pools five folds, and letting each fold set its own
    axis scaling would put five different metrics on one x-axis. Two experiments
    with identical distances would then plot at different places purely because
    their folds happened to remove differently-spread experiments. So every
    distance in Part A is measured with the scaling of the FULL condition set.

    With one metric fixed, distance_fold >= distance_loeo holds by construction
    (a fold's training set is a subset of "all other experiments", so its nearest
    neighbour cannot be closer). The RATIOS need not be ordered that way: the
    denominator is each set's own widest leave-one-out gap -- deliberately, per
    section 16, where the yardstick is the widest hole that set was asked to
    interpolate -- and removing a fold widens that hole too. Both are reported;
    neither is a rescaled copy of the other.
    """
    pts = condition_points(train_keys, nd)
    q = condition_points([query_key], nd)[0]
    dist, idx = nearest(q, pts, scale)
    gaps = training_gaps(pts, scale)
    widest = float(gaps.max()) if len(gaps) else 0.0
    return dict(distance=dist,
                gap_ratio=(dist / widest) if widest > 0 else np.nan,
                widest_gap=widest if widest > 0 else np.nan,
                median_gap=float(np.median(gaps)) if len(gaps) else np.nan,
                nearest_exp=f"b{train_keys[idx][0]} n{train_keys[idx][1]}")


def part_a(runs, n_folds, seed):
    nd = load_nondim()
    assign = fold_assignment(n_folds, seed)
    met = read_fold_metrics(runs)

    # Only experiments that are BOTH in the partition and have a scored MAE.
    # n68/n69 (and Batch-3's exclusions) have no Gaussian-fit ground truth, so
    # they have no error to place on the axis -- section 2.
    known = set(assign)
    # One metric for every distance in Part A -- see gap_ratios(). Derived from
    # all conditions in the partition, so it does not change fold to fold.
    all_scale = axis_scale(condition_points(sorted(known), nd))

    rows = []
    for r in met.itertuples():
        key = (int(r.batch), int(r.exp))
        if key not in known or not np.isfinite(r.mae_mm):
            continue
        f = assign[key]
        train = sorted(k for k, ff in assign.items() if ff != f)
        others = sorted(k for k in assign if k != key)
        gf = gap_ratios(key, train, nd, all_scale)
        gl = gap_ratios(key, others, nd, all_scale)
        rows.append(dict(batch=key[0], exp=key[1], d_mm=r.d_mm, regime=r.regime,
                         fold=f, fold_run=r.fold_run, campaign=r.campaign,
                         mae_mm=r.mae_mm,
                         ssim_mean=getattr(r, "ssim_mean", np.nan),
                         gap_ratio_fold=gf["gap_ratio"], distance_fold=gf["distance"],
                         nearest_in_fold=gf["nearest_exp"],
                         gap_ratio_loeo=gl["gap_ratio"], distance_loeo=gl["distance"],
                         nearest_overall=gl["nearest_exp"]))
    if not rows:
        raise SystemExit("no experiment had both a fold assignment and a finite width MAE")

    df = pd.DataFrame(rows).sort_values("gap_ratio_fold").reset_index(drop=True)
    # With a single fixed metric this inequality is guaranteed. If it ever
    # fails, the distances are not comparable and nothing downstream of them
    # means what it says -- so check rather than assume.
    slack = df.distance_fold - df.distance_loeo
    if (slack < -1e-9).any():
        bad = df[slack < -1e-9][["batch", "exp", "distance_fold", "distance_loeo"]]
        raise SystemExit(
            "distance to a fold's training set came out SMALLER than the distance to "
            "all other experiments, which is impossible for a subset under one metric "
            "-- the fold assignment and the scored experiments disagree:\n"
            + bad.to_string(index=False))
    # One experiment held out in more than one fold run would be double counted
    # and would also mean the folds are not a partition -- say so rather than
    # averaging it away.
    # Within ONE campaign the folds must be a partition: an experiment held out
    # twice means the fold assignment and the checkpoints disagree, and the
    # section 11 class of silent mislabelling is exactly how that happens.
    for camp, g in df.groupby("campaign"):
        dup = g.duplicated(subset=["batch", "exp"], keep=False)
        if dup.any():
            raise SystemExit(
                f"campaign {camp!r} holds out these experiments more than once, so its "
                f"folds are not a partition -- the k-fold assignment and the checkpoints "
                f"that produced these CSVs disagree about which fold an experiment is "
                f"in:\n"
                + g[dup][["batch", "exp", "fold_run"]].to_string(index=False))
    return df


def correlate(df, xcol, ycol):
    """Spearman and Pearson of error against distance, plus a log-linear slope.

    Spearman leads because the question is monotone ("does error grow with
    distance"), not linear, and with ~56 points one outlier moves Pearson a long
    way -- section 5's n138 is exactly such a point.
    """
    from scipy.stats import pearsonr, spearmanr

    d = df[[xcol, ycol]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 4:
        return dict(n=len(d), spearman=np.nan, pearson=np.nan, slope=np.nan, p_spearman=np.nan)
    x, y = d[xcol].values, d[ycol].values
    sp = spearmanr(x, y)
    pe = pearsonr(x, y)
    ok = x > 0
    slope = float(np.polyfit(np.log(x[ok]), y[ok], 1)[0]) if ok.sum() > 3 else np.nan
    return dict(n=len(d), spearman=float(sp.statistic), p_spearman=float(sp.pvalue),
                pearson=float(pe.statistic), slope=slope)


# ------------------------------------------------------------------- part B


def real_mean_frame(b, e):
    arr = np.load(os.path.join(FRAMES_DIR, f"b{b}_n{e}.npy"))
    return arr.astype(np.float64).mean(axis=0) / 255.0


def ssim_scalar(a, b):
    import torch

    from sprayvae.losses import ssim_map
    x = torch.from_numpy(np.asarray(a, dtype=np.float32))[None, None]
    y = torch.from_numpy(np.asarray(b, dtype=np.float32))[None, None]
    with torch.no_grad():
        return float(ssim_map(x, y).mean())


def sweep_point(model, ln_query, cond_mean, cond_std, k, device, seed,
                train_pts, train_keys, scale, widest, real_cache):
    """Everything measurable at one requested condition without a reference.

    Returns the gap ratio (exact), the drift in SSIM from the nearest MEASURED
    experiment (a reference that exists, though it is not this condition's
    truth), the fraction of generated frames that admit a width fit, and the
    peak generated width -- the last because section 16's failure case announced
    itself as a width fit reporting 20-30 mm inside a 15 mm crop, so a width far
    outside the crop is a positive detection of that failure, not a missing
    number.
    """
    import torch

    dist, idx = nearest(ln_query, train_pts, scale)
    nb, ne = train_keys[idx]
    if (nb, ne) not in real_cache:
        real_cache[(nb, ne)] = real_mean_frame(nb, ne)

    cn = normalize_cond(np.asarray(ln_query, dtype=np.float64), cond_mean, cond_std)
    cond = torch.from_numpy(cn.astype(np.float32))[None].repeat(k, 1).to(device)
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(k, model.latent_dim, generator=g).to(device)
    with torch.no_grad():
        imgs = model.decode(z, cond).cpu().numpy()[:, 0].astype(np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        prof = np.stack([fit_image_profile(im)[1] for im in imgs])
        w_mean = np.nanmean(prof, axis=0)
    fit_frac = float(np.isfinite(prof).mean())
    w_max = float(np.nanmax(w_mean)) if np.isfinite(w_mean).any() else np.nan

    gen_mean = imgs.mean(axis=0)
    return dict(distance=dist,
                gap_ratio=(dist / widest) if widest > 0 else np.nan,
                nearest_exp=f"b{nb} n{ne}",
                ssim_to_nearest=ssim_scalar(real_cache[(nb, ne)], gen_mean),
                mse_to_nearest=float(np.mean((real_cache[(nb, ne)] - gen_mean) ** 2)),
                fit_frac=fit_frac, w_max_mm=w_max,
                w_exceeds_crop=bool(np.isfinite(w_max) and w_max > 15.0))


def axis_grid(train_pts, axis, n, margin):
    """Grid over one ln axis, spanning the measured range plus a margin.

    The margin is expressed in multiples of the measured span so the
    extrapolation region is comparable across axes whose spans differ by 5x
    (ln Ja spans ~1.5, ln d ~0.69 -- section 16).
    """
    lo, hi = train_pts[:, axis].min(), train_pts[:, axis].max()
    pad = margin * (hi - lo)
    return np.linspace(lo - pad, hi + pad, n), (lo, hi)


def part_b(args):
    import torch

    from sprayvae import load_checkpoint

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = load_checkpoint(checkpoint_file(args.run_name), device=device)
    if ck.cond_points is None:
        raise SystemExit(
            f"{args.run_name}'s checkpoint has no cond_points, so the distance to "
            f"the training data cannot be measured and only the (insufficient) "
            f"bounding box is available -- section 16. Migrate it with "
            f"24_migrate_checkpoints.py, which backfills cond_points from train_exps.")
    model = ck.build_model(device)
    model.eval()
    train_pts = np.asarray(ck.cond_points, dtype=np.float64)
    train_keys = [tuple(map(int, k)) for k in ck.train_exps]
    scale = axis_scale(train_pts)
    gaps = training_gaps(train_pts, scale)
    widest = float(gaps.max()) if len(gaps) else 0.0
    print(f"{args.run_name}: {len(train_pts)} training conditions, "
          f"median gap {np.median(gaps):.3f}, widest {widest:.3f}, device={device}")

    centre = np.median(train_pts, axis=0)
    real_cache = {}
    common = dict(cond_mean=ck.cond_mean, cond_std=ck.cond_std, k=args.k,
                  device=device, seed=args.seed, train_pts=train_pts,
                  train_keys=train_keys, scale=scale, widest=widest,
                  real_cache=real_cache)

    # --- 1-D sweep along each requested axis, others held at the median
    rows_1d = []
    for name in args.axes:
        ax = AXIS_OF[name]
        vals, (lo, hi) = axis_grid(train_pts, ax, args.grid_1d, args.margin)
        for v in vals:
            q = centre.copy()
            q[ax] = v
            r = sweep_point(model, q, **common)
            rows_1d.append(dict(axis=name, ln_value=float(v),
                                value=float(np.exp(v)),
                                inside=bool(lo <= v <= hi),
                                lo=float(np.exp(lo)), hi=float(np.exp(hi)), **r))
        print(f"  1-D sweep over {name}: {args.grid_1d} points, "
              f"measured range {np.exp(lo):.4g}..{np.exp(hi):.4g}")
    df1 = pd.DataFrame(rows_1d)

    # --- 2-D sweep over the requested pair
    rows_2d = []
    if len(args.axes) >= 2:
        a1, a2 = AXIS_OF[args.axes[0]], AXIS_OF[args.axes[1]]
        v1, r1 = axis_grid(train_pts, a1, args.grid, args.margin)
        v2, r2 = axis_grid(train_pts, a2, args.grid, args.margin)
        for x in v1:
            for y in v2:
                q = centre.copy()
                q[a1], q[a2] = x, y
                r = sweep_point(model, q, **common)
                rows_2d.append(dict(ln_x=float(x), ln_y=float(y),
                                    x=float(np.exp(x)), y=float(np.exp(y)),
                                    inside=bool(r1[0] <= x <= r1[1] and r2[0] <= y <= r2[1]),
                                    **r))
        print(f"  2-D sweep over {args.axes[0]} x {args.axes[1]}: "
              f"{args.grid}x{args.grid} = {args.grid ** 2} points")
    df2 = pd.DataFrame(rows_2d)
    return df1, df2, train_pts, dict(x_range=r1 if len(args.axes) >= 2 else None,
                                     y_range=r2 if len(args.axes) >= 2 else None)


# ------------------------------------------------------------------- figures


def plot_part_a(df, stats, out_path, run_label):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    for ax, xcol, title in (
            (axes[0], "gap_ratio_fold",
             "width MAE vs distance to the fold's own training set"),
            (axes[1], "gap_ratio_loeo",
             "width MAE vs leave-one-experiment-out distance")):
        for regime, g in df.groupby("regime"):
            ax.scatter(g[xcol], g.mae_mm, s=44, alpha=0.85,
                       c=REAL_COLOR if regime == "flashing" else GEN_COLOR,
                       label=regime)
        d = df[[xcol, "mae_mm"]].dropna()
        if len(d) > 5:
            # binned medians: with 56 points a trend line invites more
            # confidence than the data supports, whereas bin medians show the
            # scatter inside each bin honestly
            q = np.nanquantile(d[xcol], np.linspace(0, 1, 6))
            q = np.unique(q)
            if len(q) > 2:
                cut = pd.cut(d[xcol], q, include_lowest=True)
                m = d.groupby(cut, observed=True).agg(
                    x=(xcol, "median"), y=("mae_mm", "median"))
                ax.plot(m.x, m.y, "k-", lw=1.6, marker="s", ms=5,
                        label="bin median", zorder=5)
        ax.axvline(1.0, color="0.4", ls="--", lw=1.2)
        ax.text(1.02, ax.get_ylim()[1] * 0.96, "gap ratio 1 =\nwidest gap the model\nhas interpolated",
                fontsize=7, va="top", color="0.3")
        ax.set_xlabel("gap ratio")
        ax.set_ylabel("held-out width MAE [mm]")
        ax.set_title(title, fontsize=9)
        s = stats["fold" if "fold" in xcol else "loeo"]
        ax.annotate(f"Spearman {s['spearman']:+.2f} (p={s['p_spearman']:.3f}), n={s['n']}",
                    xy=(0.97, 0.04), xycoords="axes fraction", fontsize=8,
                    ha="right", bbox=dict(boxstyle="round,pad=0.25", fc="w",
                                          ec="0.7", alpha=0.9))
    axes[0].legend(fontsize=8)

    ax = axes[2]
    d = df.dropna(subset=["ssim_mean"])
    if len(d):
        for regime, g in d.groupby("regime"):
            ax.scatter(g.gap_ratio_loeo, g.ssim_mean, s=44, alpha=0.85,
                       c=REAL_COLOR if regime == "flashing" else GEN_COLOR, label=regime)
        ax.set_ylabel("SSIM(real mean, generated mean)")
        ax.set_title("image agreement vs LOEO distance", fontsize=9)
    else:
        ax.text(0.5, 0.5, "no step06_ssim_*.csv\nfor these folds\n(run 06_uncertainty_residual.py)",
                ha="center", va="center", transform=ax.transAxes, fontsize=9)
        ax.set_yticks([])
    ax.set_xlabel("gap ratio (LOEO)")

    fig.suptitle("Part A -- GROUND-TRUTHED: held-out error against distance to the measured "
                 f"conditions  [{run_label}]", fontsize=10)
    fig.tight_layout()
    from plot_style import save_figure
    save_figure(fig, out_path)
    plt.close(fig)
    print(f"wrote {os.path.basename(out_path)}")


def plot_sweep_1d(df, out_path, run_label):
    """JAP Fig. 6(a) analogue: two quantities against one conditioning variable
    with the measured (interpolation) band marked. Unlike that figure, the
    ordinate is NOT error against ground truth -- there is none off the measured
    set -- so it is labelled for what it is."""
    import matplotlib.pyplot as plt

    axes_names = list(dict.fromkeys(df.axis))
    fig, axs = plt.subplots(1, len(axes_names), figsize=(5.2 * len(axes_names), 4.3),
                            squeeze=False)
    for j, name in enumerate(axes_names):
        g = df[df.axis == name].sort_values("value")
        ax = axs[0][j]
        ax.plot(g.value, g.gap_ratio, color=REAL_COLOR, lw=1.8, label="gap ratio")
        ax.axhline(1.0, color=REAL_COLOR, ls=":", lw=1.0)
        ax.set_xlabel(AXIS_LABEL[name])
        ax.set_ylabel("gap ratio", color=REAL_COLOR)
        ax.tick_params(axis="y", labelcolor=REAL_COLOR)
        lo, hi = g.lo.iloc[0], g.hi.iloc[0]
        ax.axvspan(lo, hi, color="0.85", alpha=0.6, zorder=0)
        # x in data coords (the band's centre), y in axes coords so the label
        # does not land on the right-hand axis's fit-fraction line when that
        # sits at 1.0.
        ax.text((lo + hi) / 2, 0.93, "measured\n(interpolation)", ha="center",
                va="top", fontsize=8, color="0.25",
                transform=ax.get_xaxis_transform())
        # Axes-fraction x so the two extrapolation labels sit inside the frame
        # instead of on the spines, and a lower y so neither collides with the
        # two-line "measured" label when the band is narrow.
        for xf, ha in ((0.02, "left"), (0.98, "right")):
            ax.text(xf, 0.80, "extrapolation", transform=ax.transAxes, ha=ha,
                    va="top", fontsize=8, color="0.25")

        ax2 = ax.twinx()
        ax2.plot(g.value, g.ssim_to_nearest, color=GEN_COLOR, lw=1.8,
                 label="SSIM to nearest measured")
        ax2.plot(g.value, g.fit_frac, color="0.35", lw=1.4, ls="--",
                 label="fraction of rows fitted")
        ax2.set_ylabel("SSIM to nearest measured / fit fraction", color=GEN_COLOR)
        ax2.tick_params(axis="y", labelcolor=GEN_COLOR)
        ax2.set_ylim(0, 1.05)
        ax2.spines["right"].set_visible(True)
        if j == 0:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="lower center")
        ax.set_title(f"sweep over {name}, other conditions at the training median",
                     fontsize=9)
    fig.suptitle("Part B -- NOT ground truth: no measured spray exists off the measured set.\n"
                 "SSIM is drift from the NEAREST MEASURED experiment, not accuracy at this "
                 f"condition.  [{run_label}]", fontsize=9)
    fig.tight_layout()
    from plot_style import save_figure
    save_figure(fig, out_path)
    plt.close(fig)
    print(f"wrote {os.path.basename(out_path)}")


def plot_sweep_2d(df, train_pts, ranges, axes_names, out_path, run_label, margin):
    """JAP Fig. 6(b,c) analogue: surfaces over two conditioning variables with
    the measured box outlined and the training conditions themselves overlaid --
    the box alone is the summary section 16 shows to be insufficient, so the
    points are drawn on top of it."""
    import matplotlib.pyplot as plt

    xs = np.sort(df.x.unique())
    ys = np.sort(df.y.unique())
    a1, a2 = AXIS_OF[axes_names[0]], AXIS_OF[axes_names[1]]

    def grid(col):
        p = df.pivot_table(index="y", columns="x", values=col)
        return p.reindex(index=ys, columns=xs).values

    panels = [("gap_ratio", "gap ratio (exact, needs no reference)", "magma", None),
              ("ssim_to_nearest", "SSIM to nearest measured experiment", "viridis", (0, 1)),
              ("fit_frac", "fraction of generated rows that fit", "cividis", (0, 1))]
    fig, axs = plt.subplots(1, len(panels), figsize=(5.0 * len(panels), 4.4))
    X, Y = np.meshgrid(xs, ys)
    for ax, (col, title, cmap, lim) in zip(axs, panels):
        Z = grid(col)
        kw = dict(cmap=cmap, shading="auto")
        if lim:
            kw.update(vmin=lim[0], vmax=lim[1])
        pc = ax.pcolormesh(X, Y, Z, **kw)
        fig.colorbar(pc, ax=ax, fraction=0.046)
        lox, hix = np.exp(ranges["x_range"])
        loy, hiy = np.exp(ranges["y_range"])
        ax.plot([lox, hix, hix, lox, lox], [loy, loy, hiy, hiy, loy],
                "w--", lw=1.4)
        # The gap_ratio = 1 contour is the only threshold in this figure that is
        # measured rather than chosen: it is where a request sits as far from the
        # data as the loneliest training point sits from its own neighbour
        # (section 16). Drawn on every panel so the SSIM and fit-fraction
        # surfaces can be read against it.
        G = grid("gap_ratio")
        if np.nanmin(G) < 1.0 < np.nanmax(G):
            cs = ax.contour(X, Y, G, levels=[1.0], colors="w", linewidths=1.1,
                            linestyles="solid")
            ax.clabel(cs, fmt={1.0: "gap 1"}, fontsize=7, colors="w")
        ax.scatter(np.exp(train_pts[:, a1]), np.exp(train_pts[:, a2]), s=14,
                   c="w", edgecolors="k", linewidths=0.5, label="training conditions")
        ax.set_xlabel(AXIS_LABEL[axes_names[0]])
        ax.set_ylabel(AXIS_LABEL[axes_names[1]])
        ax.set_title(title, fontsize=9)
        # Labels anchored to the measured box itself, not to the axes: the
        # interpolation region IS the box, and a label pinned to the top of the
        # frame would sit in the extrapolation region calling it interpolation.
        ax.text(np.sqrt(lox * hix), np.sqrt(loy * hiy), "INTERPOLATION",
                ha="center", va="center", color="w", fontsize=7.5)
        if margin > 0:
            ax.text(0.02, 0.98, "EXTRAPOLATION", transform=ax.transAxes,
                    ha="left", va="top", color="w", fontsize=7.5)
    axs[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Part B -- the dashed box is the per-axis measured range, which section 16 "
                 "shows admits\ncombinations that were never run and some no ammonia state "
                 f"can produce; the points are what was.  [{run_label}]", fontsize=9)
    fig.tight_layout()
    from plot_style import save_figure
    save_figure(fig, out_path)
    plt.close(fig)
    print(f"wrote {os.path.basename(out_path)}")


# ---------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", default=None,
                    help="fold run names for Part A; default: every "
                         "step04_gaussian_validation_*_f*.csv found in output/")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--kfold_seed", type=int, default=0)
    ap.add_argument("--run_name", default="cvae_final3_prod",
                    help="production checkpoint for Part B")
    ap.add_argument("--axes", nargs="+", default=["Ja", "d"], choices=list(AXIS_OF),
                    help="conditioning axes to sweep; the first two make the 2-D surface")
    ap.add_argument("--grid", type=int, default=11, help="points per axis, 2-D sweep")
    ap.add_argument("--grid_1d", type=int, default=25, help="points, 1-D sweep")
    ap.add_argument("--margin", type=float, default=0.6,
                    help="extrapolation margin as a fraction of each axis's measured span")
    ap.add_argument("--k", type=int, default=12, help="generated samples per grid point")
    ap.add_argument("--pool_campaigns", action="store_true",
                    help="allow --folds to span several independent training campaigns; "
                         "the pooled Spearman is then close to meaningless, so read the "
                         "per-campaign rows")
    ap.add_argument("--skip_sweep", action="store_true", help="Part A only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    assign = fold_assignment(args.n_folds, args.kfold_seed)
    runs = args.folds
    if not runs:
        pat = os.path.join(OUT_DIR, "step04_gaussian_validation_*.csv")
        found = sorted({os.path.basename(p)[len("step04_gaussian_validation_"):-4]
                        for p in glob.glob(pat)
                        if re.search(r"_f\d+$", os.path.basename(p)[:-4])
                        and "sweep" not in os.path.basename(p)})
        if not found:
            raise SystemExit(
                "could not find any per-fold step04_gaussian_validation_*_f*.csv in "
                f"{OUT_DIR}. Pass --folds explicitly.")
        table = campaign_table(found, assign)
        print("Part A: k-fold campaigns found in output/\n")
        print(table[["campaign", "n_folds", "n_experiments", "complete"]].to_string(index=False))
        complete = table[table.complete]
        if len(complete) != 1:
            # Refuse rather than pick. Each campaign scores the SAME experiments
            # with a different model, so pooling them puts several MAE values on
            # one condition and the spread across rows then reflects which config
            # produced the row, not the condition -- which is precisely the
            # correlation this script measures, destroyed. Guessing a campaign
            # would be worse: the answer would depend on a glob.
            raise SystemExit(
                f"\n{len(complete)} campaigns cover every experiment, so there is no single "
                f"obvious one to use.\nPick one explicitly -- pooling independent campaigns "
                f"would mix several models' errors on the same\nconditions and measure the "
                f"configuration rather than the distance. For example:\n\n"
                + "\n".join(f"  python 26_interp_extrap.py --folds {r.runs}"
                            for r in table.itertuples() if r.complete or r.n_folds > 1)
                + "\n\nAdd --pool_campaigns only if you specifically want the pooled view, "
                  "and read the\nper-campaign rows rather than the pooled Spearman.")
        runs = complete.iloc[0].runs.split()
        print(f"\n  using the only complete campaign: {complete.iloc[0].campaign}")

    print("\n=== Part A: held-out error vs distance to the measured conditions ===")
    df = part_a(runs, args.n_folds, args.kfold_seed)
    campaigns = sorted(df.campaign.unique())
    if len(campaigns) > 1 and not args.pool_campaigns:
        raise SystemExit(
            f"--folds spans {len(campaigns)} independent campaigns ({', '.join(campaigns)}), "
            f"which puts more than one\nmodel's error on the same condition. Pass one "
            f"campaign's folds, or add --pool_campaigns\nand read the per-campaign rows.")

    stats = {"fold": correlate(df, "gap_ratio_fold", "mae_mm"),
             "loeo": correlate(df, "gap_ratio_loeo", "mae_mm"),
             "ssim": correlate(df, "gap_ratio_loeo", "ssim_mean")}
    out_a = os.path.join(OUT_DIR, "step26_error_vs_distance.csv")
    df.to_csv(out_a, index=False)

    show = ["batch", "exp", "d_mm", "regime", "mae_mm", "gap_ratio_fold",
            "gap_ratio_loeo", "nearest_overall"]
    print(df[show].to_string(index=False))
    print(f"\n  {len(df)} rows from {len(campaigns)} campaign(s), "
          f"{df.groupby(['batch', 'exp']).ngroups} distinct experiments.")
    print(f"  LOEO gap ratio: median {df.gap_ratio_loeo.median():.3f}, "
          f"max {df.gap_ratio_loeo.max():.3f}")
    print(f"  fold gap ratio: median {df.gap_ratio_fold.median():.3f}, "
          f"max {df.gap_ratio_fold.max():.3f}")
    n_exp = df.groupby(["batch", "exp"]).ngroups
    print(f"  fold DISTANCE exceeds LOEO distance by a median of "
          f"{(df.distance_fold - df.distance_loeo).median():.3f} -- a fold removes "
          f"~{n_exp // args.n_folds} conditions at once, so the model genuinely stood "
          f"further from the data\n  than a production model trained on all of them "
          f"would. The RATIOS are not ordered the same way; their denominators differ "
          f"by design (see gap_ratios()).")
    for k, label in (("fold", "MAE vs fold distance"), ("loeo", "MAE vs LOEO distance"),
                     ("ssim", "SSIM vs LOEO distance")):
        s = stats[k]
        print(f"  {label:<26} Spearman {s['spearman']:+.3f} (p={s['p_spearman']:.4f}), "
              f"n={s['n']}")

    # Per campaign, always -- and stratified by regime, because the two regimes
    # sit in two clusters far apart (section 16's 28x gap spread) while being
    # internally dense. Pooled, the regime contrast can manufacture or mask a
    # trend that has nothing to do with distance within either group.
    print("\n  per campaign, and within regime (the two regimes are two clusters):")
    for camp, g in df.groupby("campaign"):
        for scope, sub in [("all", g)] + [(rg, gg) for rg, gg in g.groupby("regime")]:
            s = correlate(sub, "gap_ratio_loeo", "mae_mm")
            ss = correlate(sub, "gap_ratio_loeo", "ssim_mean")
            print(f"    {camp:<16} {scope:<13} MAE rho {s['spearman']:+.3f} "
                  f"(p={s['p_spearman']:.3f}, n={s['n']:>3})   "
                  f"SSIM rho {ss['spearman']:+.3f} (n={ss['n']:>3})")

    print("\n  READING: a positive Spearman means error grows with distance from the data,")
    print("  which is what licenses a gap-ratio operating envelope. A near-zero or")
    print("  negative one means the gap ratio does NOT predict error on this dataset, and")
    print("  section 16's threshold stays a geometric statement rather than an error bar.")
    print("  Either outcome is publishable; only the first one justifies the envelope.")
    print(f"\nwrote {os.path.basename(out_a)}")

    df1 = df2 = None
    train_pts = ranges = None
    if not args.skip_sweep:
        print(f"\n=== Part B: sweep of {args.run_name} across and beyond the measured range ===")
        print("    (no ground truth exists off the measured set -- see the docstring)")
        df1, df2, train_pts, ranges = part_b(args)
        df1["run_name"] = args.run_name
        p1 = os.path.join(OUT_DIR, f"step26_sweep_{args.run_name}.csv")
        df1.to_csv(p1, index=False)
        if not df2.empty:
            df2["run_name"] = args.run_name
            df2.to_csv(os.path.join(OUT_DIR, f"step26_sweep2d_{args.run_name}.csv"),
                       index=False)
        bad = df1[df1.w_exceeds_crop]
        print(f"\n  {len(bad)}/{len(df1)} 1-D grid points generated a mean width exceeding "
              f"the 15 mm crop")
        if len(bad):
            print("  (the section 16 failure signature -- a width fit reporting more than the "
                  "crop is\n   a positive detection of breakdown, not a missing value)")
            print(bad[["axis", "value", "gap_ratio", "w_max_mm", "fit_frac"]].to_string(index=False))
        print(f"\nwrote {os.path.basename(p1)}")

    try:
        _figures(df, stats, df1, df2, train_pts, ranges, args)
    except Exception as exc:  # noqa: BLE001
        print(f"(figures skipped: {type(exc).__name__}: {exc})")


def _figures(df, stats, df1, df2, train_pts, ranges, args):
    import matplotlib
    matplotlib.use("Agg")

    sys.path.insert(0, os.path.dirname(CVAE_DIR))
    try:
        from plot_style import set_style, tex_safe
        set_style()
        label = tex_safe(args.run_name)
    except ImportError:
        label = args.run_name

    plot_part_a(df, stats, os.path.join(OUT_DIR, "step26_error_vs_distance.pdf"),
                "5-fold CV")
    if df1 is not None and not df1.empty:
        plot_sweep_1d(df1, os.path.join(OUT_DIR, f"step26_sweep_1d_{args.run_name}.pdf"),
                      label)
    if df2 is not None and not df2.empty:
        plot_sweep_2d(df2, train_pts, ranges, args.axes,
                      os.path.join(OUT_DIR, f"step26_sweep_2d_{args.run_name}.pdf"),
                      label, args.margin)


if __name__ == "__main__":
    main()
