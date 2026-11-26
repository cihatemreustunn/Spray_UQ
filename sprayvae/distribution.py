"""Distribution-level agreement between real and generated frames.

Everything here is pure numpy/scipy -- do NOT add a torch import (same rule as
calibration.py and width.py; see sprayvae/__init__.py's lazy-exports note).

WHY THIS MODULE EXISTS
----------------------
Validation so far scores the conditional MEAN: 04_validate_gaussian.py averages
K generated samples and compares one width curve per experiment against the
gold standard. That is the right primary metric and the calibration analysis is
explicit that the stochastic component is the weak part -- but a mean-vs-mean
MAE cannot see whether the *spread* of generated frames matches the spread of
real frames. The calibration ratio (section 7) sees one moment of it, per pixel.
Neither compares distributions.

This module supplies the two pieces that were missing: a per-frame geometric
feature vector, and distribution distances between the real and generated
clouds of those vectors.

WHY GEOMETRY AND NOT INTENSITY
------------------------------
The interpretability analysis established that frame brightness is physics here, not a
camera artifact -- brighter frames are wider frames at median r = +0.64. That
makes brightness legitimate, but it does not make it interesting: the paper's
claim is about generating spray *shape* from nondimensional injection
conditions, and the correlation W/d = C (z/d)^a Ja^b Oh^c is a statement about
geometry. So the default feature vector is geometric and dimensionless
throughout -- widths normalised by nozzle diameter, a local spreading exponent,
a near-field cone angle, a scale-free profile shape ratio. Intensity is
available behind `include_intensity=True` for a cross-check, off by default,
because a distribution match driven by brightness would be reporting section
12.2 rather than testing anything new.

MEASURE BOTH SIDES WITH THE SAME OPERATOR
-----------------------------------------
These features must be extracted from real and generated frames with the SAME
width fit. The gold-standard widths in ../widthcorrelation/output/widths/*.npz
are fitted at native resolution (0.056 mm/px); generated frames can only be
fitted on the 128x128 crop (15/128 = 0.117 mm/px). Those two operators disagree
by a resolution-dependent bias -- 04_validate_gaussian.py's docstring already
warns about it for the mean. For a distribution comparison the bias is worse
than a caveat: it would appear as a location shift between the two clouds and
be read as model error. So callers must fit real frames through
width.fit_image_profile on the same 128x128 crop the model generates, which is
what 25_distribution_comparison.py does.

THE EXPERIMENT-IDENTITY TRAP
----------------------------
The interpretability analysis's warning applies with full force. Pooled across
experiments, every feature here varies mostly BETWEEN experiments, because that
is what the conditioning variables do. A pooled real-vs-generated MMD would
therefore be dominated by how well the model reproduces the experiment-to-
experiment spread, which the condition embedding handles and which the width
MAE already measures. The question this module is for -- does the model produce
the right *frame-to-frame* variability at a fixed condition -- is only answered
within one experiment. Compute these metrics per condition and pool the results
afterwards; do not pool the frames.
"""
import numpy as np

#: Axial stations (mm) at which W/d is sampled. Inside the 15 mm crop with a
#: margin at both ends: the first row at the nozzle is often unfittable and the
#: last row is the crop edge, so 2-14 mm rather than 0-15 mm.
DEFAULT_STATIONS_MM = (2.0, 5.0, 8.0, 11.0, 14.0)

#: Rows below this z are excluded from every fitted slope. Same cut as
#: 08_compare_to_correlation.py and 23_effective_exponents.py, for the same
#: reason: the correlation is not validated in the first half-millimetre and
#: the near-nozzle rows are where the Gaussian fit is least reliable.
Z_MIN_FIT_MM = 0.5

#: Upper bound of the "near field" used for the cone angle. The spray is still
#: opening approximately linearly here; beyond it the profile bends over and a
#: straight-line slope stops meaning a cone angle.
NEAR_FIELD_MM = 5.0

#: A feature axis whose real-side spread is below this is treated as carrying no
#: information and dropped from the metrics rather than divided by ~0.
FLAT_FEATURE_TOL = 1e-12

#: Minimum finite rows required before a slope is fitted at all.
MIN_ROWS_FOR_SLOPE = 6


def feature_names(stations_mm=DEFAULT_STATIONS_MM, include_intensity=False):
    """Column names of the vector shape_features() returns, in order."""
    names = [f"w_over_d_z{s:g}mm" for s in stations_mm]
    names += ["spread_exponent", "cone_half_angle_deg", "shape_ratio"]
    if include_intensity:
        names += ["mean_intensity"]
    return tuple(names)


def _ascending_finite(z_mm, w_mm):
    """Sort by z and keep only rows with a finite width.

    fit_image_profile returns z descending (row 0 is the far field, row 127 is
    at the nozzle) and NaN wherever a row could not be fitted, so both steps are
    required before anything is interpolated or regressed.
    """
    z = np.asarray(z_mm, dtype=np.float64)
    w = np.asarray(w_mm, dtype=np.float64)
    keep = np.isfinite(z) & np.isfinite(w) & (w > 0)
    z, w = z[keep], w[keep]
    order = np.argsort(z)
    return z[order], w[order]


def _interp_at(z, w, target):
    """W at one axial station, or NaN if the station is outside the fitted rows.

    np.interp would silently clamp to the end values; extrapolating a width
    beyond where the fit succeeded is exactly the kind of fabricated number that
    a distribution comparison would then report as agreement.
    """
    if z.size < 2 or target < z[0] or target > z[-1]:
        return np.nan
    return float(np.interp(target, z, w))


def _slope(x, y):
    """OLS slope of y on x, or NaN if there is too little to fit."""
    if x.size < MIN_ROWS_FOR_SLOPE or np.ptp(x) <= 0:
        return np.nan
    return float(np.polyfit(x, y, 1)[0])


def shape_features(z_mm, w_mm, d_mm, stations_mm=DEFAULT_STATIONS_MM,
                   image=None, include_intensity=False):
    """One frame's fitted width profile -> a fixed-length geometry vector.

    Parameters
    ----------
    z_mm, w_mm : arrays as returned by width.fit_image_profile (z descending,
        w_mm NaN on unfittable rows).
    d_mm : nozzle diameter of that frame's experiment, in mm.
    image : the frame itself, only needed when include_intensity is True.

    Returns a (n_features,) float array, NaN in any entry that could not be
    measured. Callers drop non-finite rows and report how many -- a silently
    imputed feature would move the distribution it is supposed to describe.
    """
    z, w = _ascending_finite(z_mm, w_mm)
    d = float(d_mm)
    if not d > 0:
        raise ValueError(f"d_mm must be positive, got {d_mm!r}")

    vals = [_interp_at(z, w, s) / d for s in stations_mm]

    # Local spreading exponent: the correlation's own `a`, fitted per frame
    # rather than per dataset. Section 12.4 fits this once across all
    # experiments; per frame it becomes a distribution, which is what makes it
    # usable as a density-comparison variable with a physical reading.
    far = z >= Z_MIN_FIT_MM
    if far.sum() >= MIN_ROWS_FOR_SLOPE:
        vals.append(_slope(np.log(z[far] / d), np.log(w[far] / d)))
    else:
        vals.append(np.nan)

    # Near-field cone half-angle. w is the FULL width (FWHM), so the half-width
    # is w/2 and the half-angle is atan(d(w/2)/dz).
    near = far & (z <= NEAR_FIELD_MM)
    dwdz = _slope(z[near], w[near]) if near.sum() >= MIN_ROWS_FOR_SLOPE else np.nan
    vals.append(np.degrees(np.arctan(0.5 * dwdz)) if np.isfinite(dwdz) else np.nan)

    # Scale-free profile shape: how much wider the far station is than the near
    # one. Independent of overall magnitude, so it separates "right size, wrong
    # shape" from "right shape, wrong size".
    w_near = _interp_at(z, w, stations_mm[0])
    w_far = _interp_at(z, w, stations_mm[-1])
    vals.append(w_far / w_near if np.isfinite(w_near) and w_near > 0 else np.nan)

    if include_intensity:
        if image is None:
            raise ValueError("include_intensity=True requires the frame itself via image=")
        vals.append(float(np.mean(np.asarray(image, dtype=np.float64))))

    return np.asarray(vals, dtype=np.float64)


def standardise(reference, *others):
    """Scale every array by the REFERENCE sample's own mean and std.

    The reference is the real data. Standardising by the pooled real+generated
    statistics instead would make the transform -- and therefore every distance
    computed in it -- depend on the model being tested, so two models would be
    scored in two different coordinate systems.

    Returns (scaled_reference, *scaled_others, kept_mask). Columns whose
    reference spread is below FLAT_FEATURE_TOL are dropped: the real data says
    nothing about that axis, so there is nothing there to match.
    """
    ref = np.atleast_2d(np.asarray(reference, dtype=np.float64))
    mu, sd = ref.mean(axis=0), ref.std(axis=0)
    kept = sd > FLAT_FEATURE_TOL
    out = [(ref[:, kept] - mu[kept]) / sd[kept]]
    for o in others:
        a = np.atleast_2d(np.asarray(o, dtype=np.float64))
        if a.shape[1] != ref.shape[1]:
            raise ValueError(
                f"feature count mismatch: reference has {ref.shape[1]} columns, "
                f"another sample has {a.shape[1]}")
        out.append((a[:, kept] - mu[kept]) / sd[kept])
    return (*out, kept)


def median_bandwidth(X, Y):
    """Gaussian-kernel sigma from the median heuristic on the pooled sample.

    sigma^2 = median(squared pairwise distance) / 2, so the kernel evaluates to
    exp(-1) at the median separation -- neither saturated at 1 (which makes MMD
    blind) nor collapsed to 0 (which makes it pure noise). Fixing sigma to a
    constant instead would mean the same nominal bandwidth covers a 5-dimensional
    and a 9-dimensional feature space, which it does not.
    """
    P = np.vstack([np.atleast_2d(X), np.atleast_2d(Y)])
    if len(P) < 2:
        return np.nan
    sq = _sqdist(P, P)
    iu = np.triu_indices(len(P), k=1)
    med = float(np.median(sq[iu]))
    if not med > 0:
        return np.nan
    return float(np.sqrt(med / 2.0))


def _sqdist(A, B):
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    return np.maximum(d2, 0.0)


def _rbf(A, B, sigma):
    return np.exp(-_sqdist(A, B) / (2.0 * sigma * sigma))


def mmd2_unbiased(X, Y, sigma=None):
    """Unbiased squared MMD with a Gaussian kernel.

    PIGPVAE's Eq. 13 writes the cross term as 2/m^2 with m = n; the standard
    unbiased estimator uses 2/(mn), which is the same when the samples are equal
    sized and correct when they are not. Here they are deliberately not: there
    are a few hundred real frames per experiment and however many samples were
    generated, so the 2/(mn) form is used.

    Returns {'mmd2', 'mmd', 'sigma', 'n_x', 'n_y'}. mmd2 can be slightly
    negative -- that is the price of unbiasedness, not a bug -- so 'mmd' is
    sqrt(max(mmd2, 0)) and the raw mmd2 is reported alongside it rather than
    being quietly clipped.
    """
    A, B = np.atleast_2d(X), np.atleast_2d(Y)
    m, n = len(A), len(B)
    if m < 2 or n < 2:
        return dict(mmd2=np.nan, mmd=np.nan, sigma=np.nan, n_x=m, n_y=n)
    s = median_bandwidth(A, B) if sigma is None else float(sigma)
    if not np.isfinite(s) or s <= 0:
        return dict(mmd2=np.nan, mmd=np.nan, sigma=s, n_x=m, n_y=n)

    Kxx, Kyy, Kxy = _rbf(A, A, s), _rbf(B, B, s), _rbf(A, B, s)
    xx = (Kxx.sum() - np.trace(Kxx)) / (m * (m - 1))
    yy = (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1))
    xy = Kxy.mean()
    mmd2 = float(xx + yy - 2.0 * xy)
    return dict(mmd2=mmd2, mmd=float(np.sqrt(max(mmd2, 0.0))), sigma=s, n_x=m, n_y=n)


def correlation_difference(X, Y):
    """How differently the features co-vary in the two samples.

    PIGPVAE's Eq. 14 sums |rho_ij - rho_hat_ij| over all i, j -- which counts
    every pair twice and the zero diagonal once. Summing the upper triangle
    instead gives the same information without the factor of two, and 'cd_mean'
    (per pair) is reported too so the number can be compared across feature sets
    of different size -- an absolute sum cannot.

    A model can match every marginal perfectly and still fail here, by breaking
    the coupling between them: generating frames that are sometimes wide and
    sometimes steep, rather than wide *because* steep.
    """
    A, B = np.atleast_2d(X), np.atleast_2d(Y)
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"feature count mismatch: {A.shape[1]} vs {B.shape[1]}")
    k = A.shape[1]
    if k < 2 or len(A) < 3 or len(B) < 3:
        return dict(cd_sum=np.nan, cd_mean=np.nan, n_pairs=0)
    # A constant column divides by a zero std inside corrcoef. The resulting NaN
    # is expected and dropped below; silence the warning rather than let every
    # caller's log fill with it.
    with np.errstate(invalid="ignore", divide="ignore"):
        Ra, Rb = np.corrcoef(A, rowvar=False), np.corrcoef(B, rowvar=False)
    iu = np.triu_indices(k, k=1)
    diff = np.abs(Ra[iu] - Rb[iu])
    # A constant column makes its correlations NaN. Skip those pairs and say how
    # many survived, rather than returning NaN for the whole statistic.
    ok = np.isfinite(diff)
    if not ok.any():
        return dict(cd_sum=np.nan, cd_mean=np.nan, n_pairs=0)
    return dict(cd_sum=float(diff[ok].sum()), cd_mean=float(diff[ok].mean()),
                n_pairs=int(ok.sum()))


def marginal_distribution_difference(X, Y, bins=20):
    """Mean per-feature total-variation distance between the two marginals.

    PIGPVAE's MDD differences raw histogram bin heights, which scales with
    sample size. Here the two samples are deliberately different sizes, so each
    histogram is normalised to a probability vector first and the per-feature
    statistic is 0.5 * sum|p - q| -- total variation distance, bounded in [0, 1],
    0 when the binned marginals coincide and 1 when they do not overlap at all.
    Bin edges are shared between the two samples (computed on the pooled range),
    or the comparison would be between two different binnings.

    Returns {'mdd', 'per_feature': array}.
    """
    A, B = np.atleast_2d(X), np.atleast_2d(Y)
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"feature count mismatch: {A.shape[1]} vs {B.shape[1]}")
    per = np.full(A.shape[1], np.nan)
    for j in range(A.shape[1]):
        a, b = A[:, j], B[:, j]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if a.size < 2 or b.size < 2:
            continue
        edges = np.histogram_bin_edges(np.concatenate([a, b]), bins=bins)
        if edges[-1] <= edges[0]:
            per[j] = 0.0
            continue
        pa = np.histogram(a, bins=edges)[0] / a.size
        pb = np.histogram(b, bins=edges)[0] / b.size
        per[j] = 0.5 * float(np.abs(pa - pb).sum())
    return dict(mdd=float(np.nanmean(per)) if np.isfinite(per).any() else np.nan,
                per_feature=per)


def per_feature_distances(X, Y):
    """KS statistic and 1-D Wasserstein distance for each feature.

    Complements MMD, which answers "do these clouds differ" with one number but
    cannot say which coordinate is responsible. These two do, and both are
    standard enough not to need defending in review.
    """
    from scipy.stats import ks_2samp, wasserstein_distance

    A, B = np.atleast_2d(X), np.atleast_2d(Y)
    ks = np.full(A.shape[1], np.nan)
    w1 = np.full(A.shape[1], np.nan)
    for j in range(A.shape[1]):
        a, b = A[:, j], B[:, j]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if a.size < 2 or b.size < 2:
            continue
        ks[j] = float(ks_2samp(a, b).statistic)
        w1[j] = float(wasserstein_distance(a, b))
    return dict(ks=ks, wasserstein=w1)


def permutation_pvalue(X, Y, statistic, n_perm=200, seed=0):
    """Two-sample permutation p-value for any statistic(X, Y) -> float.

    Under the null that both samples come from one distribution, relabelling is
    exchangeable, so the observed statistic should sit unremarkably among
    statistics computed on relabelled splits. Reported as
    (1 + #{perm >= observed}) / (1 + n_perm), the add-one form, which cannot
    return an impossible p = 0 from a finite number of permutations.

    Note what a large p-value does and does not mean here: with a few hundred
    frames it is weak evidence of a match, not proof of one. It is reported
    because PIGPVAE's tables report one, and read as a floor on detectability.
    """
    A, B = np.atleast_2d(X), np.atleast_2d(Y)
    m = len(A)
    obs = float(statistic(A, B))
    if not np.isfinite(obs):
        return dict(observed=obs, pvalue=np.nan, n_perm=0)
    pooled = np.vstack([A, B])
    rng = np.random.RandomState(seed)
    count = 0
    done = 0
    for _ in range(n_perm):
        idx = rng.permutation(len(pooled))
        s = float(statistic(pooled[idx[:m]], pooled[idx[m:]]))
        if not np.isfinite(s):
            continue
        done += 1
        count += int(s >= obs)
    if done == 0:
        return dict(observed=obs, pvalue=np.nan, n_perm=0)
    return dict(observed=obs, pvalue=(1.0 + count) / (1.0 + done), n_perm=done)


def distribution_metrics(real, generated, names=None, bins=20, n_perm=0, seed=0):
    """Every distance in this module, for one real/generated pair.

    `real` and `generated` are (n_frames, n_features) arrays of raw features.
    Non-finite rows are dropped here (a frame whose width fit failed has no
    geometry to compare) and the counts are reported, because a model whose
    frames mostly fail to fit is not matching the distribution no matter what
    the survivors score.

    Standardisation uses the real sample -- see standardise().
    """
    R = np.atleast_2d(np.asarray(real, dtype=np.float64))
    G = np.atleast_2d(np.asarray(generated, dtype=np.float64))
    n_real_in, n_gen_in = len(R), len(G)
    if names is not None and len(names) != R.shape[1]:
        raise ValueError(
            f"got {len(names)} names for {R.shape[1]} features")

    # Drop whole COLUMNS that are unmeasurable before dropping rows. A thin
    # non-flashing jet can fade before the last axial station, making that one
    # feature NaN on every frame -- and then a row-wise "all finite" filter
    # discards every frame and the condition reports NaN for everything, as if
    # nothing had been measured, when seven of the eight features were fine.
    # Dropping the column loses one feature; dropping the rows loses the
    # experiment.
    usable_col = (np.isfinite(R).any(axis=0) & np.isfinite(G).any(axis=0)
                  if len(R) and len(G) else np.ones(R.shape[1], bool))
    unusable = [n for n, k in zip(names or [], usable_col) if not k]
    R, G = R[:, usable_col], G[:, usable_col]

    R = R[np.isfinite(R).all(axis=1)]
    G = G[np.isfinite(G).all(axis=1)]

    out = dict(n_real=len(R), n_gen=len(G),
               n_features=int(usable_col.sum()),
               real_usable_frac=len(R) / n_real_in if n_real_in else np.nan,
               gen_usable_frac=len(G) / n_gen_in if n_gen_in else np.nan)
    if unusable:
        out["unmeasurable_features"] = unusable
    if names is not None:
        names = [n for n, k in zip(names, usable_col) if k]
    if len(R) < 3 or len(G) < 3:
        out.update(mmd=np.nan, mmd2=np.nan, sigma=np.nan, cd_sum=np.nan,
                   cd_mean=np.nan, mdd=np.nan, pvalue=np.nan)
        return out

    Rs, Gs, kept = standardise(R, G)
    kept_names = None
    if names is not None:
        if len(names) != len(kept):
            raise ValueError(f"got {len(names)} names for {len(kept)} features")
        kept_names = [n for n, k in zip(names, kept) if k]
        out["dropped_features"] = [n for n, k in zip(names, kept) if not k]

    out.update({k: v for k, v in mmd2_unbiased(Rs, Gs).items()
                if k in ("mmd", "mmd2", "sigma")})
    out.update(correlation_difference(Rs, Gs))
    md = marginal_distribution_difference(Rs, Gs, bins=bins)
    out["mdd"] = md["mdd"]
    pf = per_feature_distances(Rs, Gs)
    for j, nm in enumerate(kept_names or [f"f{j}" for j in range(Rs.shape[1])]):
        out[f"mdd_{nm}"] = md["per_feature"][j]
        out[f"ks_{nm}"] = pf["ks"][j]
        out[f"w1_{nm}"] = pf["wasserstein"][j]

    if n_perm > 0:
        out["pvalue"] = permutation_pvalue(
            Rs, Gs, lambda a, b: mmd2_unbiased(a, b, sigma=out["sigma"])["mmd2"],
            n_perm=n_perm, seed=seed)["pvalue"]
    else:
        out["pvalue"] = np.nan
    return out


# =====================================================================
# Comparing MEAN sprays
# =====================================================================
#
# Everything above compares CLOUDS of frames: does the model reproduce the
# frame-to-frame variability at one condition. That is the question the
# generative-model literature asks, and on this dataset the answer is no.
#
# It is not, however, the question this model is being published to answer.
# The calibration analysis already fixes the claim: "present this model as a
# validated conditional mean / regime-transition predictor ... present the
# stochastic/generative component as exploratory and currently uncalibrated."
# Under that claim the object of interest is the AVERAGE spray at a condition,
# and frame-to-frame flicker is nuisance variation the average is supposed to
# remove.
#
# So the functions below work one level up. Each condition contributes a single
# mean feature vector rather than a cloud, the 56 conditions become the sample,
# and the question becomes: across the measured range, does the model place the
# average spray where the experiment puts it?
#
# WHY THIS NEEDS ITS OWN STATISTICS. A mean is not a draw -- it comes with a
# standard error that shrinks as 1/sqrt(n_frames), so "do these two averages
# agree" is answerable, whereas "do these two clouds agree" was only ever
# answerable as a distance. And because the 56 pairs are PAIRED (same
# condition, two methods), the informative statistics are the paired ones:
# how much of the across-condition variation the model reproduces (R^2), how
# much it compresses that variation toward the middle (slope), and whether each
# individual disagreement is larger than the measurement uncertainty (z).


def condition_mean(features, ddof=1):
    """Mean feature vector of one condition's frames, with its standard error.

    Returns (mean, sem, n_used) with one entry per feature. NaNs are skipped
    per FEATURE rather than per frame: a frame whose fit failed at the last
    axial station still carries usable information at the first four, and
    discarding it entirely would shrink the sample for no reason. n_used
    therefore differs between features, which is why it is returned.

    sem is std/sqrt(n), the uncertainty of the MEAN -- not the spread of the
    frames. That distinction is the whole point here: the spread is large and
    the model does not reproduce it, but the mean can still be pinned down
    tightly, and it is the mean being claimed.
    """
    import warnings

    F = np.atleast_2d(np.asarray(features, dtype=np.float64))
    n = np.isfinite(F).sum(axis=0)
    # A column with no finite entries, or too few for the ddof correction, is
    # expected here (an axial station the plume never reached) -- numpy warns
    # about both rather than returning quietly, so suppress and return NaN,
    # which is what the caller has to handle anyway.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.where(n > 0, np.nanmean(F, axis=0), np.nan)
        sd = np.where(n > ddof, np.nanstd(F, axis=0, ddof=ddof), np.nan)
    sem = np.where(n > ddof, sd / np.sqrt(np.maximum(n, 1)), np.nan)
    return mean, sem, n


def paired_comparison(real_means, gen_means, real_sem=None, gen_sem=None,
                      names=None):
    """Per-feature agreement between paired real and generated condition means.

    real_means/gen_means: (n_conditions, n_features), row i the same condition.

    Per feature:
      r2         fraction of the ACROSS-CONDITION variance in the real means
                 that the generated means reproduce, 1 - SS_res/SS_tot with
                 SS_res measured against the 1:1 line, not against a fitted
                 line. This is the number a conditional-mean claim rests on: it
                 asks whether the model lands on the right value, not whether
                 it correlates with it. It can go negative, which means the
                 model does worse than predicting the same value everywhere --
                 worth knowing, and a fitted-line r2 would hide it.
      slope      OLS slope of generated on real. Below 1 is range compression:
                 predictions pulled toward the middle, wide sprays too narrow
                 and narrow ones too wide. The scaling-law comparison saw exactly
                 this in the width parity plot and attributed it to VAE
                 smoothing toward the conditional mean; this measures it for
                 every geometric feature rather than width alone.
      bias       mean signed error, in the feature's own units.
      rel_bias   median of (gen - real)/|real|. Median, not mean: the
                 non-flashing spreading exponent sits near zero, and a mean
                 ratio is dominated by whichever condition happens to have the
                 smallest denominator.
      mae        mean absolute error, same units as the feature.
      pearson    correlation of generated with real across conditions -- the
                 ordering, ignoring any offset or compression. A high pearson
                 with a low r2 is the signature of a model that ranks
                 conditions correctly but mis-scales them.
      frac_within_2se
                 fraction of conditions whose disagreement is smaller than
                 twice the combined standard error of the two means. This is
                 the per-condition verdict: 1.0 means every generated average
                 is statistically indistinguishable from the measured one.
                 Requires both sem arrays; None otherwise.

    With a few hundred frames per condition the standard errors are small, so
    frac_within_2se is a demanding test and will usually be well below 1 even
    when the parity plot looks convincing. Report it as what it is -- can the
    disagreement be explained by sampling noise alone -- and not as a pass mark.
    """
    R = np.atleast_2d(np.asarray(real_means, dtype=np.float64))
    G = np.atleast_2d(np.asarray(gen_means, dtype=np.float64))
    if R.shape != G.shape:
        raise ValueError(f"real {R.shape} and generated {G.shape} must match")
    k = R.shape[1]
    if names is not None and len(names) != k:
        raise ValueError(f"got {len(names)} names for {k} features")
    names = list(names) if names is not None else [f"f{j}" for j in range(k)]

    Z = None
    if real_sem is not None and gen_sem is not None:
        se = np.sqrt(np.asarray(real_sem, dtype=np.float64) ** 2
                     + np.asarray(gen_sem, dtype=np.float64) ** 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            Z = np.where(se > 0, (G - R) / se, np.nan)

    rows = []
    for j, nm in enumerate(names):
        r, g = R[:, j], G[:, j]
        ok = np.isfinite(r) & np.isfinite(g)
        n = int(ok.sum())
        row = dict(feature=nm, n_conditions=n)
        if n < 3:
            rows.append({**row, **dict.fromkeys(
                ("r2", "slope", "bias", "rel_bias", "mae", "pearson",
                 "frac_within_2se"), np.nan)})
            continue
        r, g = r[ok], g[ok]
        ss_tot = float(((r - r.mean()) ** 2).sum())
        ss_res = float(((g - r) ** 2).sum())
        row["r2"] = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        row["slope"] = float(np.polyfit(r, g, 1)[0]) if np.ptp(r) > 0 else np.nan
        row["bias"] = float((g - r).mean())
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(np.abs(r) > 0, (g - r) / np.abs(r), np.nan)
        row["rel_bias"] = float(np.nanmedian(rel)) if np.isfinite(rel).any() else np.nan
        row["mae"] = float(np.abs(g - r).mean())
        row["pearson"] = (float(np.corrcoef(r, g)[0, 1])
                          if np.ptp(r) > 0 and np.ptp(g) > 0 else np.nan)
        if Z is not None:
            z = Z[ok, j]
            row["frac_within_2se"] = (float(np.mean(np.abs(z[np.isfinite(z)]) < 2.0))
                                      if np.isfinite(z).any() else np.nan)
        else:
            row["frac_within_2se"] = np.nan
        rows.append(row)
    return rows, Z


# =====================================================================
# Reading frames into features, with a cache
# =====================================================================
#
# Shared by 25_distribution_comparison.py and 27_mean_spray_comparison.py.
# Fitting a Gaussian profile to every row of every real frame is the expensive
# step in both -- 128 fits per frame, thousands of frames -- and the result does
# not depend on the model, so it is computed once and cached.


def frame_features(frames, d_mm, stations_mm=DEFAULT_STATIONS_MM,
                   include_intensity=False):
    """(n_frames, n_features) from a stack of 128x128 frames in [0, 1].

    NaN wherever a frame's width fit failed, which callers must handle rather
    than impute -- see shape_features().
    """
    from .width import fit_image_profile

    rows = []
    for im in frames:
        x = np.asarray(im, dtype=np.float64)
        z_mm, w_mm, _ = fit_image_profile(x)
        rows.append(shape_features(z_mm, w_mm, d_mm, stations_mm=stations_mm,
                                   image=x, include_intensity=include_intensity))
    if not rows:
        return np.empty((0, len(feature_names(stations_mm, include_intensity))))
    return np.asarray(rows)


def load_real_frames(batch, exp, max_frames=0, frames_dir=None):
    """Up to max_frames frames of one experiment, scaled to [0, 1] like training.

    Subsampled with a fixed stride rather than a random draw: reproducible, and
    spread across the acquisition instead of clumped at the start. Frames early
    in a capture are not exchangeable with later ones if the spray is still
    establishing, so taking the first N would bias every statistic computed from
    them. max_frames=0 uses all of them.
    """
    import os

    from .paths import FRAMES_DIR

    root = frames_dir or FRAMES_DIR
    arr = np.load(os.path.join(root, f"b{batch}_n{exp}.npy"))
    if max_frames and len(arr) > max_frames:
        idx = np.linspace(0, len(arr) - 1, max_frames).round().astype(int)
        arr = arr[idx]
    return arr.astype(np.float64) / 255.0


def real_feature_cache_path(stations_mm, max_frames, include_intensity,
                            out_dir=None):
    """Where the cached real-side features live.

    The name carries everything that changes the numbers -- station set, frame
    budget, whether intensity is included -- so a cache built with different
    settings is never silently reused under different settings.
    """
    import os

    from .paths import OUT_DIR

    sig = "-".join(f"{s:g}" for s in stations_mm)
    return os.path.join(out_dir or OUT_DIR,
                        f"step25_real_features_z{sig}_n{max_frames}"
                        f"{'_int' if include_intensity else ''}.csv")


def load_real_features(keys, d_of, stations_mm=DEFAULT_STATIONS_MM,
                       max_frames=0, include_intensity=False, refresh=False,
                       frames_dir=None, out_dir=None, verbose=True):
    """{(batch, exp): (n_frames, n_features)} for each requested experiment.

    d_of: {(batch, exp): d_mm}. Passed in rather than read from the
    nondimensional table here, so this stays free of pandas-shaped assumptions
    about how the caller holds its conditions.

    Experiments already in the cache are reused; the rest are fitted and the
    cache is rewritten with both. Returns features in the SAME column order as
    feature_names(stations_mm, include_intensity).
    """
    import os

    import pandas as pd

    names = list(feature_names(stations_mm, include_intensity))
    path = real_feature_cache_path(stations_mm, max_frames, include_intensity, out_dir)

    cached = {}
    if os.path.exists(path) and not refresh:
        df = pd.read_csv(path)
        if all(c in df.columns for c in names):
            for (b, e), g in df.groupby(["batch", "exp"]):
                cached[(int(b), int(e))] = g[names].values
            if verbose:
                print(f"real-feature cache: {os.path.basename(path)} "
                      f"({len(cached)} experiments)")

    out, fitted = {}, []
    for key in keys:
        k = (int(key[0]), int(key[1]))
        if k in cached:
            out[k] = cached[k]
            continue
        d_mm = float(d_of[k])
        if verbose:
            print(f"  fitting real frames b{k[0]} n{k[1]} (d={d_mm} mm) ...", flush=True)
        out[k] = frame_features(load_real_frames(k[0], k[1], max_frames, frames_dir),
                                d_mm, stations_mm, include_intensity)
        fitted.append(k)

    if fitted:
        rows = [dict(batch=b, exp=e, frame=i, **dict(zip(names, r)))
                for (b, e), F in {**cached, **{k: out[k] for k in fitted}}.items()
                for i, r in enumerate(F)]
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        pd.DataFrame(rows).to_csv(path, index=False)
        if verbose:
            print(f"wrote real-feature cache {os.path.basename(path)} "
                  f"({len(rows)} frames, {len(fitted)} newly fitted)")
    return out
