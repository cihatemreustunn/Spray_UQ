"""Cross-checks between the physics estimator and the validated pipeline.

The residual head's target is `frame_width - experiment_mean_width`, both
measured with physics.row_widths. That estimator has to be measuring the same
physical quantity as the Gaussian fits in step01_width_stats_z15mm.csv, which
are the gold standard behind every reported MAE. If it is not, the physics
terms optimise something the paper does not report, and no downstream number
means what it claims.

WHAT "AGREEMENT" MEANS HERE
--------------------------
Not equality. The two cannot be equal: the gold standard fits at native camera
resolution with an R^2 >= 0.80 gate that drops poorly-fitting rows, while
row_widths integrates every row of a 128x128 resample, weighted by row mass.

What is required is that the disagreement be a CONSISTENT SCALE FACTOR. The
residual target is a difference between two widths measured the same way, so a
constant factor k cancels: (k*W_frame) - (k*W_mean) = k*(W_frame - W_mean),
which only rescales the head's output. A factor that VARIES by experiment does
not cancel, and would teach the head a spurious per-experiment offset.

So the verdict is driven by ratio_cv (the spread of the per-experiment ratio),
not by how far ratio_mean sits from 1.0.
"""
import numpy as np
import pandas as pd

# A ratio spread beyond this means the disagreement is experiment-dependent
# rather than a constant factor, so it will not cancel in the residual.
MAX_RATIO_CV = 0.10
# Below this the two estimators are not even ranking experiments the same way.
MIN_PEARSON_R = 0.95
# Per-experiment ratio this many robust sigmas from the median gets named.
OUTLIER_SIGMA = 3.0


def width_estimator_agreement(stats, gold_df, z_min_mm=0.5,
                               max_ratio_cv=MAX_RATIO_CV,
                               min_pearson_r=MIN_PEARSON_R,
                               outlier_sigma=OUTLIER_SIGMA):
    """Compare per-experiment mean width from both estimators.

    stats : {(batch, exp): (mean_width_mm, std_width_mm)} from
        data.compute_physics_stats -- the differentiable estimator.
    gold_df : long-format frame with batch, exp, z_mm, W_mean -- as written by
        01_width_stats_z15mm.py.
    z_min_mm : near-nozzle cut, matched to the correlation fits (which start at
        0.5 mm) so both sides average over the same window.

    Returns (per_exp, summary).
    """
    gold = gold_df[gold_df.z_mm >= z_min_mm]
    gold_mean = (gold.groupby(["batch", "exp"]).W_mean.mean()
                  .rename("gold_mm").reset_index())
    gold_keys = {(int(r.batch), int(r.exp)) for r in gold_mean.itertuples()}

    missing = sorted(k for k in stats if k not in gold_keys)

    rows = []
    for (b, e), (soft_mm, soft_std) in sorted(stats.items()):
        if (b, e) not in gold_keys:
            continue
        g = float(gold_mean[(gold_mean.batch == b) & (gold_mean.exp == e)].gold_mm.iloc[0])
        rows.append(dict(batch=b, exp=e, soft_mm=float(soft_mm), soft_std_mm=float(soft_std),
                          gold_mm=g, ratio=float(soft_mm) / g if g > 0 else np.nan))
    per_exp = pd.DataFrame(rows)

    if len(per_exp) < 2:
        summary = dict(n=len(per_exp), pearson_r=np.nan, ratio_mean=np.nan,
                        ratio_cv=np.nan, outliers=[], missing_from_gold=missing,
                        passed=False,
                        thresholds=dict(max_ratio_cv=max_ratio_cv,
                                        min_pearson_r=min_pearson_r,
                                        outlier_sigma=outlier_sigma))
        if len(per_exp):
            per_exp["is_outlier"] = False
        return per_exp, summary

    ratio = per_exp.ratio.values
    # Median and MAD, not mean and std: a single badly-wrong experiment should
    # be detected, not absorbed into the statistic used to detect it.
    med = float(np.median(ratio))
    mad = float(np.median(np.abs(ratio - med))) * 1.4826
    scale = mad if mad > 1e-12 else float(np.std(ratio))
    z = np.abs(ratio - med) / scale if scale > 1e-12 else np.zeros_like(ratio)
    per_exp["is_outlier"] = z > outlier_sigma

    outliers = [(int(r.batch), int(r.exp)) for r in
                per_exp[per_exp.is_outlier].itertuples()]

    clean = per_exp[~per_exp.is_outlier]
    ratio_mean = float(clean.ratio.mean())
    ratio_cv = float(clean.ratio.std(ddof=0) / ratio_mean) if ratio_mean else np.nan
    r = (float(np.corrcoef(per_exp.soft_mm, per_exp.gold_mm)[0, 1])
         if per_exp.soft_mm.std() > 0 and per_exp.gold_mm.std() > 0 else np.nan)

    summary = dict(
        n=int(len(per_exp)),
        pearson_r=r,
        ratio_mean=ratio_mean,
        ratio_cv=ratio_cv,
        outliers=outliers,
        missing_from_gold=missing,
        passed=bool(np.isfinite(ratio_cv) and ratio_cv <= max_ratio_cv
                    and np.isfinite(r) and r >= min_pearson_r
                    and not outliers),
        thresholds=dict(max_ratio_cv=max_ratio_cv, min_pearson_r=min_pearson_r,
                         outlier_sigma=outlier_sigma),
    )
    return per_exp, summary


def format_agreement_report(per_exp, summary):
    """Human-readable verdict, for the CLI and for pasting into a log."""
    lines = []
    lines.append(f"experiments compared      : {summary['n']}")
    lines.append(f"Pearson r (soft vs gold)  : {summary['pearson_r']:.4f}"
                 f"   (need >= {summary['thresholds']['min_pearson_r']})")
    lines.append(f"mean ratio soft/gold      : {summary['ratio_mean']:.4f}"
                 f"   (a constant factor is FINE -- it cancels in the residual)")
    lines.append(f"ratio spread (CV)         : {summary['ratio_cv']:.4f}"
                 f"   (need <= {summary['thresholds']['max_ratio_cv']}; this is the"
                 f" number that matters)")
    if summary["missing_from_gold"]:
        lines.append("no gold-standard fit      : "
                     + ", ".join(f"b{b}_n{e}" for b, e in summary["missing_from_gold"])
                     + "  (expected for n68/n69, see the data-quality analysis)")
    if summary["outliers"]:
        lines.append("OUTLIERS (ratio far from the median):")
        for b, e in summary["outliers"]:
            row = per_exp[(per_exp.batch == b) & (per_exp.exp == e)].iloc[0]
            lines.append(f"    b{b}_n{e}: soft {row.soft_mm:.3f} mm vs gold "
                         f"{row.gold_mm:.3f} mm  (ratio {row.ratio:.3f})")
    lines.append("")
    lines.append("VERDICT: " + ("PASS -- the estimators agree up to a constant factor, "
                                 "so the residual target is sound"
                                 if summary["passed"] else
                                 "FAIL -- the disagreement varies by experiment and will "
                                 "NOT cancel in the residual target"))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# latent-space attribution
# ---------------------------------------------------------------------------

# Below this fraction of the mean per-dimension std, a latent dimension carries
# no usable signal and scoring it is meaningless.
COLLAPSE_REL_STD = 0.05


def _r2(y, X):
    """R^2 of an ordinary least-squares fit of y on X (intercept included)."""
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    keep = X.std(axis=0) > 1e-12          # drop constant predictors
    X = X[:, keep]
    ss_tot = float(((y - y.mean()) ** 2).sum())
    if X.shape[1] == 0 or ss_tot <= 1e-24:
        return 0.0
    A = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    return float(max(0.0, 1.0 - (resid ** 2).sum() / ss_tot))


def _center_within(a, groups):
    """Subtract each group's mean -- leaves only within-group variation."""
    a = np.asarray(a, dtype=np.float64)
    out = np.array(a, dtype=np.float64, copy=True)
    for g in np.unique(groups):
        m = groups == g
        out[m] = a[m] - a[m].mean(axis=0)
    return out


def latent_attribution(z, factors, collapse_rel_std=COLLAPSE_REL_STD, groups=None):
    """How much of each latent dimension's variance each factor explains.

    z : (n_samples, latent_dim) -- posterior means, one row per frame or per
        experiment.
    factors : {name: (n_samples,) array} -- the physical or nuisance quantities
        to attribute against. Typical set: ln_Ja / ln_Oh / ln_d (which the
        condition embedding already handles, so the latent should NOT need
        them), frame brightness (a camera artifact), and the gold per-frame
        width residual (the physics the latent ought to carry).

    groups : optional (n_samples,) experiment label per row. When given, both z
        and every factor are centred within each experiment first, so the result
        measures only FRAME-TO-FRAME variation.

        This matters more than it looks. ln_Ja, ln_Oh, ln_d, brightness and
        per-experiment mean width are all CONSTANT within an experiment, so an
        ungrouped fit largely measures "which experiment did this frame come
        from" -- with 56 experiments and five such factors, that is close to
        free. The grouped fit is the one that answers whether the latent
        encodes real frame-to-frame spray variation.

    Returns a DataFrame indexed by latent dimension, with one univariate R^2
    column per factor, `all_factors` (multivariate R^2), `unexplained`
    (1 - all_factors), `latent_std`, and `is_collapsed`.

    Reads as an accounting rather than a correlation: a dimension explained by
    brightness is encoding an exposure artifact, one explained by the width
    residual is encoding spray physics, and one explained by the conditions is
    duplicating the condition embedding. The latent-space diagnostics make that claim
    from a single PCA component and two correlations; this states it per
    dimension, for every factor at once.
    """
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError(f"z must be (n_samples, latent_dim), got {z.shape}")
    names = list(factors)
    F = {k: np.asarray(v, dtype=np.float64).ravel() for k, v in factors.items()}
    for k, v in F.items():
        if len(v) != len(z):
            raise ValueError(f"factor {k!r} has {len(v)} rows, z has {len(z)}")

    if groups is not None:
        groups = np.asarray(groups).ravel()
        if len(groups) != len(z):
            raise ValueError(f"groups has {len(groups)} rows, z has {len(z)}")
        z = _center_within(z, groups)
        F = {k: _center_within(v, groups) for k, v in F.items()}

    stds = z.std(axis=0)
    ref = float(np.mean(stds)) if len(stds) else 0.0
    rows = []
    for i in range(z.shape[1]):
        zi = z[:, i]
        collapsed = bool(ref > 0 and stds[i] < collapse_rel_std * ref) or stds[i] <= 1e-12
        row = {k: (0.0 if collapsed else _r2(zi, F[k])) for k in names}
        row["all_factors"] = (0.0 if collapsed
                               else _r2(zi, np.column_stack([F[k] for k in names])))
        row["unexplained"] = 1.0 - row["all_factors"]
        row["latent_std"] = float(stds[i])
        row["is_collapsed"] = collapsed
        rows.append(row)

    return pd.DataFrame(rows, index=pd.RangeIndex(z.shape[1], name="latent_dim"))


def format_attribution_report(df, artifact_factors=("brightness",),
                               physics_factors=("width_resid",)):
    """One-line-per-dimension verdict, and the headline the paper needs."""
    lines = []
    for i, r in df.iterrows():
        if r.is_collapsed:
            lines.append(f"  dim {i}: COLLAPSED (std {r.latent_std:.4f}) -- carries nothing")
            continue
        best = max((c for c in df.columns
                    if c not in ("all_factors", "unexplained", "latent_std", "is_collapsed")),
                   key=lambda c: r[c])
        lines.append(f"  dim {i}: std {r.latent_std:5.3f}  best factor {best} "
                     f"(R2 {r[best]:.3f})  all factors {r.all_factors:.3f}  "
                     f"unexplained {r.unexplained:.3f}")
    live = df[~df.is_collapsed]
    if len(live):
        art = sum(live[c].max() for c in artifact_factors if c in live) / max(len(artifact_factors), 1)
        phy = sum(live[c].max() for c in physics_factors if c in live) / max(len(physics_factors), 1)
        lines.append("")
        lines.append(f"  active dimensions       : {len(live)} of {len(df)}")
        lines.append(f"  best artifact R2        : {art:.3f}   (camera/exposure -- want LOW)")
        lines.append(f"  best physics R2         : {phy:.3f}   (spray variation -- want HIGH)")
        lines.append("")
        lines.append("  READING: " + (
            "the latent is dominated by an imaging artifact, not spray physics"
            if art > phy + 0.1 else
            "the latent carries more spray physics than imaging artifact"
            if phy > art + 0.1 else
            "artifact and physics explain the latent about equally"))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# power-law scaling and latent coupling
# ---------------------------------------------------------------------------

# Exponents are called equal when they sit within this many combined standard
# errors of each other. 2 is the usual "not significantly different".
AGREE_SIGMA = 2.0

# Two independent guards on identifiability, because a 3-experiment demo run
# produced Ja^-53 Oh^+34 with no warning at all and neither guard alone catches
# every case:
#   MAX_COND_NUMBER -- ln Ja and ln Oh nearly collinear ACROSS the design, so
#       the exponents trade off freely however many experiments there are.
#   MIN_CONDITIONS  -- too few DISTINCT (Ja, Oh, d) combinations. Rows within
#       one experiment differ only in z, so they constrain the z/d exponent and
#       nothing else; with 3 experiments the Ja and Oh exponents are fitted from
#       3 points and the condition number can still look benign.
MAX_COND_NUMBER = 100.0
MIN_CONDITIONS = 10


def fit_width_power_law(z_mm, w_mm, d_mm, ja, oh, groups=None):
    """Fit  W/d = C (z/d)^a Ja^b Oh^c  by OLS in log space.

    The exact functional form of the established correlation, so the same
    routine can be applied to the gold-standard widths (reproducing the
    correlation) and to VAE-generated widths (asking whether the network
    recovered the same scaling without ever being shown it).

    groups : optional per-row experiment label. WITHOUT it the standard errors
        are plain OLS, which treats every (z, experiment) row as an independent
        observation -- and 64 z-values off one spray are not 64 independent
        observations, they are one experiment measured 64 times. On the real
        data that understated the standard errors by 4.6x to 17.3x and turned
        exponents agreeing to within 7% into "DIFFER" at z = -10. Pass groups
        and the errors become cluster-robust (CR1), which is the honest
        interval for this design.

    Returns C, a, b, c, their standard errors, r2, n, rank_deficient, and
    whether the errors are clustered.
    """
    z_mm, w_mm, d_mm = map(lambda v: np.asarray(v, float), (z_mm, w_mm, d_mm))
    ja, oh = np.asarray(ja, float), np.asarray(oh, float)
    ok = (np.isfinite(z_mm) & np.isfinite(w_mm) & np.isfinite(d_mm)
          & np.isfinite(ja) & np.isfinite(oh) & (w_mm > 0) & (z_mm > 0)
          & (d_mm > 0) & (ja > 0) & (oh > 0))
    g = np.asarray(groups)[ok] if groups is not None else None
    z_mm, w_mm, d_mm, ja, oh = (v[ok] for v in (z_mm, w_mm, d_mm, ja, oh))

    nan = float("nan")
    out = dict(C=nan, a=nan, b=nan, c=nan, C_se=nan, a_se=nan, b_se=nan, c_se=nan,
                r2=nan, n=int(ok.sum()), rank_deficient=True,
                cond_number=nan, n_conditions=0, ill_conditioned=True,
                clustered=groups is not None, n_groups=0)
    if out["n"] < 8:
        return out

    X = np.column_stack([np.ones(len(z_mm)), np.log(z_mm / d_mm), np.log(ja), np.log(oh)])
    y = np.log(w_mm / d_mm)
    # A constant Ja or Oh (a single experiment) leaves the exponents
    # unidentifiable; report that rather than an arbitrary least-norm solution.
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return out

    # Conditioning on the standardised predictors: with few experiments, ln Ja
    # and ln Oh are nearly collinear across the design and the exponents trade
    # off against each other freely.
    Xs = X[:, 1:] - X[:, 1:].mean(axis=0)
    scale = Xs.std(axis=0)
    scale[scale < 1e-12] = 1.0
    cond_number = float(np.linalg.cond(Xs / scale))
    n_conditions = int(len(np.unique(np.column_stack([ja, oh, d_mm]), axis=0)))

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    ss_tot = float(((y - y.mean()) ** 2).sum())
    sigma2 = float((resid ** 2).sum()) / dof if dof > 0 else nan
    XtX_inv = np.linalg.inv(X.T @ X)
    n_groups = 0
    if g is None:
        se = np.sqrt(np.diag(sigma2 * XtX_inv))
    else:
        # CR1 cluster-robust sandwich, clustering on experiment
        uniq = np.unique(g)
        n_groups = len(uniq)
        meat = np.zeros((X.shape[1], X.shape[1]))
        for gg in uniq:
            m = g == gg
            u = (X[m] * resid[m].reshape(-1, 1)).sum(axis=0)
            meat += np.outer(u, u)
        adj = (n_groups / max(n_groups - 1, 1)) * ((len(y) - 1) / dof) if dof > 0 else 1.0
        se = np.sqrt(np.diag(XtX_inv @ (meat * adj) @ XtX_inv))

    out.update(C=float(np.exp(beta[0])), a=float(beta[1]), b=float(beta[2]), c=float(beta[3]),
                C_se=float(np.exp(beta[0]) * se[0]),  # delta method on exp()
                a_se=float(se[1]), b_se=float(se[2]), c_se=float(se[3]),
                r2=float(1 - (resid ** 2).sum() / ss_tot) if ss_tot > 0 else nan,
                rank_deficient=False, cond_number=cond_number,
                n_conditions=n_conditions,
                ill_conditioned=bool(cond_number > MAX_COND_NUMBER
                                     or n_conditions < MIN_CONDITIONS),
                clustered=g is not None, n_groups=int(n_groups))
    return out


def compare_power_laws(ref, test, agree_sigma=AGREE_SIGMA):
    """Exponent-by-exponent comparison of two fits.

    `agrees` is a two-sided test on the difference using the combined standard
    errors -- not a threshold on the raw gap, because an exponent fitted from
    46 experiments and one fitted from a generated sweep do not carry the same
    precision.
    """
    out = {}
    for k in ("a", "b", "c"):
        r, t = ref[k], test[k]
        se = float(np.hypot(ref.get(f"{k}_se", np.nan), test.get(f"{k}_se", np.nan)))
        diff = t - r
        z = diff / se if se > 0 and np.isfinite(se) else np.nan
        out[k] = dict(ref=r, test=t, diff=diff, se=se, z_score=z,
                       agrees=bool(np.isfinite(z) and abs(z) <= agree_sigma))
    return out


def coupling_summary(x, y, ref_r=None, min_n=5):
    """Correlation between two generated quantities, against a measured reference.

    Used to ask whether traversing a latent dimension reproduces the
    brightness-width coupling seen in the real frames (r ~ +0.64 within
    experiments, flashing). Direction is checked separately from magnitude: a
    dimension that makes frames brighter but NARROWER has not learned the
    physical coupling however strong its correlation.
    """
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    nan = float("nan")
    if len(x) < min_n or x.std() < 1e-12 or y.std() < 1e-12:
        return dict(r=nan, n=int(len(x)), ref_r=ref_r, diff=nan,
                     direction_matches=False, enough_data=len(x) >= min_n)
    r = float(np.corrcoef(x, y)[0, 1])
    matches = bool(np.sign(r) == np.sign(ref_r)) if ref_r is not None else bool(r > 0)
    return dict(r=r, n=int(len(x)), ref_r=ref_r,
                 diff=(r - ref_r) if ref_r is not None else nan,
                 direction_matches=matches, enough_data=True)


# Below this the traversal has not meaningfully changed the image, whatever its
# correlation. Four dimensions on the real run correlated at r = +0.93 while
# moving the width by 0.03 mm.
MIN_WIDTH_SWING_MM = 0.10


def traversal_coupling(points, ref_r=0.64, min_width_swing_mm=MIN_WIDTH_SWING_MM,
                        min_positive_frac=0.6):
    """Per-dimension brightness-width coupling, measured WITHIN each condition.

    points : long frame with dim, batch, exp, t, brightness, width_mm.

    Pooling conditions is the trap. Each condition sits at its own brightness
    and its own width, so pooling measures "wider sprays are brighter across
    experiments" -- true, already known, and nothing to do with the traversal.
    On the real run the between-condition width spread was 1.135 mm against a
    within-traversal spread of 0.017 mm, a factor of 67, and four inert
    dimensions came out at r = +0.93.

    So the correlation is computed separately within each condition, and the
    verdict additionally requires a real width swing -- a dimension that
    correlates perfectly while moving nothing is a rendering knob, not a
    physical dial.
    """
    rows = []
    for dim, gd in points.groupby("dim"):
        rs, swings, br_swings = [], [], []
        for _key, s in gd.groupby(["batch", "exp"]):
            s = s.sort_values("t").dropna(subset=["width_mm", "brightness"])
            if len(s) < 5 or s.brightness.std() < 1e-12 or s.width_mm.std() < 1e-12:
                continue
            rs.append(float(np.corrcoef(s.brightness, s.width_mm)[0, 1]))
            swings.append(float(s.width_mm.max() - s.width_mm.min()))
            br_swings.append(float(s.brightness.max() - s.brightness.min()))
        rs = np.asarray(rs)
        pooled = gd.dropna(subset=["width_mm", "brightness"])
        pooled_r = (float(np.corrcoef(pooled.brightness, pooled.width_mm)[0, 1])
                    if len(pooled) > 2 else np.nan)
        n_pos = int((rs > 0).sum())
        w_med = float(np.median(swings)) if len(swings) else np.nan
        r_med = float(np.median(rs)) if len(rs) else np.nan
        sign_ok = len(rs) > 0 and (n_pos / len(rs)) >= min_positive_frac
        if not np.isfinite(w_med) or w_med < min_width_swing_mm:
            verdict = "inactive"
        elif sign_ok and np.sign(r_med) == np.sign(ref_r):
            verdict = "COUPLED"
        elif np.isfinite(r_med) and np.sign(r_med) != np.sign(ref_r):
            verdict = "wrong sign"
        else:
            verdict = "inconsistent"
        rows.append(dict(dim=int(dim), n_conditions=len(rs), pooled_r=pooled_r,
                          within_r_median=r_med, n_positive=n_pos,
                          n_negative=int((rs < 0).sum()),
                          width_swing_median=w_med,
                          brightness_swing_median=float(np.median(br_swings))
                          if br_swings else np.nan,
                          ref_r=ref_r, verdict=verdict))
    return pd.DataFrame(rows)
