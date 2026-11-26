"""Tests for sprayvae.distribution -- the geometry features and the
real-vs-generated distribution distances used by 25_distribution_comparison.py.

Pure numpy/scipy, no checkpoints, no frames, no torch (the module must stay
import-clean of torch; test_no_torch_import guards that).
"""
import numpy as np
import pytest

from sprayvae.distribution import (
    DEFAULT_STATIONS_MM,
    condition_mean,
    frame_features,
    paired_comparison,
    correlation_difference,
    distribution_metrics,
    feature_names,
    marginal_distribution_difference,
    median_bandwidth,
    mmd2_unbiased,
    per_feature_distances,
    permutation_pvalue,
    shape_features,
    standardise,
)

# ---------------------------------------------------------------- fixtures


def synthetic_profile(d_mm=0.3, w0=0.5, exponent=0.6, n=128, crop_mm=15.0,
                      noise=0.0, seed=0, nan_rows=0):
    """A width profile obeying W/d = (w0/d) (z/d)^exponent exactly.

    Returned in fit_image_profile's own orientation -- z DESCENDING, NaN for
    unfittable rows -- so the feature extractor is exercised on the layout it
    actually receives rather than a tidied version of it.
    """
    z = crop_mm * (n - 0.5 - np.arange(n)) / n          # descending
    with np.errstate(divide="ignore", invalid="ignore"):
        w = w0 * (z / d_mm) ** exponent
    w[z <= 0] = np.nan
    if noise:
        w = w * (1.0 + noise * np.random.RandomState(seed).randn(n))
    if nan_rows:
        w[:nan_rows] = np.nan                            # far-field rows fail
    return z, w


def feature_cloud(n_frames, d_mm=0.3, w0=0.5, exponent=0.6, noise=0.03, seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    for i in range(n_frames):
        z, w = synthetic_profile(d_mm=d_mm, w0=w0 * (1 + 0.05 * rng.randn()),
                                 exponent=exponent + 0.02 * rng.randn(),
                                 noise=noise, seed=int(rng.randint(1 << 30)))
        rows.append(shape_features(z, w, d_mm))
    return np.asarray(rows)


# ---------------------------------------------------------------- features


def test_feature_names_match_vector_length():
    z, w = synthetic_profile()
    v = shape_features(z, w, 0.3)
    assert len(v) == len(feature_names())
    v2 = shape_features(z, w, 0.3, image=np.zeros((4, 4)), include_intensity=True)
    assert len(v2) == len(feature_names(include_intensity=True))


def test_spread_exponent_recovers_the_power_law():
    """The per-frame exponent is the correlation's `a`. On a profile that is
    exactly a power law it must come back as the exponent that built it --
    otherwise section 12.4's dataset-level result and this frame-level feature
    would be measuring two different things."""
    for a in (0.35, 0.573, 0.9):
        z, w = synthetic_profile(exponent=a)
        v = shape_features(z, w, 0.3)
        idx = feature_names().index("spread_exponent")
        assert v[idx] == pytest.approx(a, abs=2e-3)


def test_w_over_d_is_dimensionless_and_matches_the_profile():
    d = 0.25
    z, w = synthetic_profile(d_mm=d, w0=0.4, exponent=0.5)
    v = shape_features(z, w, d)
    zs, ws = z[::-1], w[::-1]
    for i, s in enumerate(DEFAULT_STATIONS_MM):
        assert v[i] == pytest.approx(np.interp(s, zs, ws) / d, rel=1e-6)


def test_diameter_normalisation_enters_w_over_d_correctly():
    """Two sprays obeying the SAME law W/d = c (z/d)^a at different diameters.
    Because the stations are fixed in mm, the same law evaluated at one z gives
    W/d in the ratio (d_2/d_1)^a -- so this pins down that d enters both the
    normalisation and the z/d argument, not just one of them. The exponent, being
    a property of the law rather than of where it is sampled, must be identical."""
    a, c = 0.6, 0.05
    v1 = shape_features(*synthetic_profile(d_mm=0.2, w0=c * 0.2, exponent=a), 0.2)
    v2 = shape_features(*synthetic_profile(d_mm=0.4, w0=c * 0.4, exponent=a), 0.4)
    i = feature_names().index("spread_exponent")
    assert v1[i] == pytest.approx(v2[i], abs=2e-3)
    assert v1[0] / v2[0] == pytest.approx((0.4 / 0.2) ** a, rel=1e-4)


def test_shape_ratio_is_scale_free():
    i = feature_names().index("shape_ratio")
    base = shape_features(*synthetic_profile(w0=0.5), 0.3)[i]
    scaled = shape_features(*synthetic_profile(w0=5.0), 0.3)[i]
    assert base == pytest.approx(scaled, rel=1e-6)


def test_cone_angle_positive_and_grows_with_spreading():
    i = feature_names().index("cone_half_angle_deg")
    narrow = shape_features(*synthetic_profile(w0=0.2, exponent=0.4), 0.3)[i]
    wide = shape_features(*synthetic_profile(w0=0.8, exponent=0.9), 0.3)[i]
    assert 0 < narrow < wide < 90


def test_stations_outside_the_fitted_rows_are_nan_not_clamped():
    """np.interp clamps; extrapolating a width past where the fit succeeded
    would fabricate the very numbers the comparison then calls agreement."""
    z, w = synthetic_profile()
    w[z > 6.0] = np.nan                      # nothing fitted beyond 6 mm
    v = shape_features(z, w, 0.3)
    names = feature_names()
    assert np.isfinite(v[names.index("w_over_d_z5mm")])
    assert np.isnan(v[names.index("w_over_d_z8mm")])
    assert np.isnan(v[names.index("w_over_d_z14mm")])


def test_all_nan_profile_gives_all_nan_features():
    z, _ = synthetic_profile()
    v = shape_features(z, np.full_like(z, np.nan), 0.3)
    assert np.isnan(v).all()


def test_non_positive_diameter_is_rejected():
    z, w = synthetic_profile()
    with pytest.raises(ValueError, match="d_mm"):
        shape_features(z, w, 0.0)


def test_include_intensity_requires_the_image():
    z, w = synthetic_profile()
    with pytest.raises(ValueError, match="image"):
        shape_features(z, w, 0.3, include_intensity=True)


# ------------------------------------------------------------ standardise


def test_standardise_uses_the_reference_only():
    """Scaling by pooled real+generated statistics would score two different
    models in two different coordinate systems."""
    R = np.array([[0.0, 10.0], [2.0, 14.0], [4.0, 18.0]])
    G = np.array([[100.0, 0.0], [200.0, 1.0]])
    Rs, Gs, kept = standardise(R, G)
    assert kept.all()
    assert Rs.mean(axis=0) == pytest.approx([0.0, 0.0])
    assert Rs.std(axis=0) == pytest.approx([1.0, 1.0])
    # G is mapped through R's transform, so it is NOT re-centred on itself
    assert abs(Gs.mean()) > 1.0


def test_standardise_drops_a_flat_reference_axis():
    R = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    G = np.array([[1.0, 9.0], [2.0, 9.0]])
    Rs, Gs, kept = standardise(R, G)
    assert kept.tolist() == [True, False]
    assert Rs.shape[1] == Gs.shape[1] == 1


def test_standardise_rejects_mismatched_feature_counts():
    with pytest.raises(ValueError, match="feature count"):
        standardise(np.zeros((3, 2)), np.zeros((3, 5)))


# -------------------------------------------------------------------- MMD


def test_mmd_is_near_zero_for_two_draws_from_one_distribution():
    rng = np.random.RandomState(0)
    X, Y = rng.randn(200, 4), rng.randn(200, 4)
    r = mmd2_unbiased(X, Y)
    assert abs(r["mmd2"]) < 0.02
    assert r["mmd"] >= 0.0


def test_mmd_grows_with_separation():
    rng = np.random.RandomState(1)
    X = rng.randn(200, 3)
    prev = -np.inf
    for shift in (0.0, 0.5, 1.0, 2.0):
        m = mmd2_unbiased(X, rng.randn(200, 3) + shift, sigma=1.0)["mmd2"]
        assert m > prev
        prev = m


def test_mmd_detects_a_variance_only_difference():
    """A model matching the mean but not the spread is exactly the failure mode
    The calibration analysis documents, so the metric has to see it."""
    rng = np.random.RandomState(2)
    X = rng.randn(300, 2)
    narrow = 0.25 * rng.randn(300, 2)
    assert mmd2_unbiased(X, narrow, sigma=1.0)["mmd2"] > 0.05


def test_mmd_unbiased_estimator_may_be_slightly_negative():
    """Reported rather than clipped: a small negative mmd2 is the estimator
    working, and silently flooring it at 0 hides how noisy the number is."""
    rng = np.random.RandomState(3)
    vals = [mmd2_unbiased(rng.randn(40, 2), rng.randn(40, 2), sigma=1.0)["mmd2"]
            for _ in range(40)]
    assert min(vals) < 0.0
    assert all(mmd2_unbiased(rng.randn(40, 2), rng.randn(40, 2))["mmd"] >= 0.0
               for _ in range(5))


def test_mmd_is_symmetric():
    rng = np.random.RandomState(4)
    X, Y = rng.randn(80, 3), rng.randn(60, 3) + 0.4
    assert (mmd2_unbiased(X, Y, sigma=1.0)["mmd2"]
            == pytest.approx(mmd2_unbiased(Y, X, sigma=1.0)["mmd2"], rel=1e-9))


def test_mmd_handles_unequal_sample_sizes():
    """A few hundred real frames against however many were generated -- the
    2/(mn) cross term, not PIGPVAE's equal-size 2/m^2."""
    rng = np.random.RandomState(5)
    r = mmd2_unbiased(rng.randn(73, 3), rng.randn(400, 3), sigma=1.0)
    assert r["n_x"] == 73 and r["n_y"] == 400
    assert abs(r["mmd2"]) < 0.05


def test_mmd_nan_on_degenerate_input():
    assert np.isnan(mmd2_unbiased(np.zeros((1, 2)), np.zeros((5, 2)))["mmd2"])
    assert np.isnan(mmd2_unbiased(np.zeros((5, 2)), np.zeros((5, 2)))["mmd2"])


def test_median_bandwidth_scales_with_the_data():
    rng = np.random.RandomState(6)
    X = rng.randn(100, 2)
    s1 = median_bandwidth(X, X)
    s2 = median_bandwidth(10 * X, 10 * X)
    assert s2 == pytest.approx(10 * s1, rel=1e-6)


# --------------------------------------------------- correlation difference


def test_cd_zero_when_the_coupling_matches():
    rng = np.random.RandomState(7)
    a = rng.randn(400)
    X = np.column_stack([a, a + 0.1 * rng.randn(400)])
    b = rng.randn(400)
    Y = np.column_stack([b, b + 0.1 * rng.randn(400)])
    assert correlation_difference(X, Y)["cd_mean"] < 0.05


def test_cd_catches_broken_coupling_with_matching_marginals():
    """Same marginals, opposite correlation: every per-feature density overlays
    perfectly and only CD can tell the two apart."""
    rng = np.random.RandomState(8)
    a, n = rng.randn(500), 0.05 * rng.randn(500)
    X = np.column_stack([a, a + n])
    Y = np.column_stack([a, -a + n])
    assert marginal_distribution_difference(X, Y)["mdd"] < 0.25
    assert correlation_difference(X, Y)["cd_mean"] > 1.5


def test_cd_mean_is_comparable_across_feature_counts():
    rng = np.random.RandomState(9)
    small = correlation_difference(rng.randn(300, 3), rng.randn(300, 3))
    large = correlation_difference(rng.randn(300, 8), rng.randn(300, 8))
    assert large["cd_sum"] > small["cd_sum"]           # more pairs, bigger sum
    assert large["cd_mean"] == pytest.approx(small["cd_mean"], abs=0.1)


def test_cd_skips_pairs_made_nan_by_a_constant_column():
    rng = np.random.RandomState(10)
    X = np.column_stack([rng.randn(100), np.ones(100), rng.randn(100)])
    Y = np.column_stack([rng.randn(100), np.ones(100), rng.randn(100)])
    r = correlation_difference(X, Y)
    assert r["n_pairs"] == 1 and np.isfinite(r["cd_mean"])


def test_cd_rejects_mismatched_feature_counts():
    with pytest.raises(ValueError, match="feature count"):
        correlation_difference(np.zeros((5, 2)), np.zeros((5, 3)))


# ---------------------------------------------------------------- MDD


def test_mdd_is_zero_for_identical_samples_and_bounded_above_by_one():
    rng = np.random.RandomState(11)
    X = rng.randn(200, 3)
    assert marginal_distribution_difference(X, X)["mdd"] == pytest.approx(0.0)
    far = np.column_stack([rng.randn(200) + 50 for _ in range(3)])
    m = marginal_distribution_difference(X, far)["mdd"]
    assert 0.9 < m <= 1.0


def test_mdd_is_insensitive_to_sample_size():
    """The reason for normalising to probabilities: 80 real frames against 500
    generated must not score worse merely for being outnumbered."""
    rng = np.random.RandomState(12)
    X = rng.randn(80, 2)
    a = marginal_distribution_difference(X, rng.randn(80, 2))["mdd"]
    b = marginal_distribution_difference(X, rng.randn(2000, 2))["mdd"]
    assert abs(a - b) < 0.2


def test_mdd_per_feature_localises_the_disagreement():
    rng = np.random.RandomState(13)
    X = rng.randn(400, 3)
    Y = X.copy()
    Y[:, 1] += 4.0
    per = marginal_distribution_difference(X, Y)["per_feature"]
    assert per[1] > 0.8
    assert per[0] < 0.05 and per[2] < 0.05


# ------------------------------------------------------- per-feature distances


def test_ks_and_wasserstein_flag_the_shifted_feature():
    rng = np.random.RandomState(14)
    X = rng.randn(300, 2)
    Y = X + np.array([0.0, 3.0])
    r = per_feature_distances(X, Y)
    assert r["ks"][1] > r["ks"][0]
    assert r["wasserstein"][1] == pytest.approx(3.0, abs=0.2)


# ---------------------------------------------------------- permutation test


def test_permutation_pvalue_large_when_samples_agree():
    rng = np.random.RandomState(15)
    p = permutation_pvalue(rng.randn(60, 2), rng.randn(60, 2),
                           lambda a, b: mmd2_unbiased(a, b, sigma=1.0)["mmd2"],
                           n_perm=150)
    assert p["pvalue"] > 0.1


def test_permutation_pvalue_small_when_samples_differ():
    rng = np.random.RandomState(16)
    p = permutation_pvalue(rng.randn(60, 2), rng.randn(60, 2) + 2.0,
                           lambda a, b: mmd2_unbiased(a, b, sigma=1.0)["mmd2"],
                           n_perm=150)
    assert p["pvalue"] < 0.02


def test_permutation_pvalue_never_returns_zero():
    """The add-one form: a finite permutation count cannot license p = 0."""
    rng = np.random.RandomState(17)
    p = permutation_pvalue(rng.randn(40, 2), rng.randn(40, 2) + 20.0,
                           lambda a, b: mmd2_unbiased(a, b, sigma=1.0)["mmd2"],
                           n_perm=30)
    assert p["pvalue"] > 0.0


# ------------------------------------------------------- distribution_metrics


def test_distribution_metrics_on_matching_clouds():
    R = feature_cloud(120, seed=0)
    G = feature_cloud(200, seed=999)
    m = distribution_metrics(R, G, names=feature_names(), n_perm=60)
    assert m["n_real"] > 100 and m["n_gen"] > 150
    assert m["mmd"] < 0.35
    assert m["mdd"] < 0.35
    assert m["pvalue"] > 0.02


def test_distribution_metrics_sees_an_underdispersed_generator():
    """The documented failure mode: generated frames too similar to each other.
    A conditional-mean MAE cannot see this; MMD must."""
    R = feature_cloud(150, noise=0.05, seed=1)
    G = feature_cloud(150, noise=0.002, seed=2)
    wide = distribution_metrics(R, feature_cloud(150, noise=0.05, seed=3))
    tight = distribution_metrics(R, G)
    assert tight["mmd"] > wide["mmd"]


def test_distribution_metrics_sees_a_biased_generator():
    R = feature_cloud(150, exponent=0.60, seed=4)
    G = feature_cloud(150, exponent=0.40, seed=5)
    assert distribution_metrics(R, G)["mmd"] > 0.5


def test_distribution_metrics_reports_unusable_frames():
    R = feature_cloud(50, seed=6)
    G = feature_cloud(50, seed=7)
    G[:20, 0] = np.nan                        # 20 generated frames failed to fit
    m = distribution_metrics(R, G)
    assert m["n_gen"] == 30
    assert m["gen_usable_frac"] == pytest.approx(0.6)
    assert m["real_usable_frac"] == pytest.approx(1.0)


def test_distribution_metrics_degrades_gracefully_on_tiny_samples():
    R = feature_cloud(2, seed=8)
    m = distribution_metrics(R, feature_cloud(2, seed=9))
    assert np.isnan(m["mmd"]) and np.isnan(m["mdd"])
    assert m["n_real"] == 2


def test_distribution_metrics_names_must_match_feature_count():
    R = feature_cloud(20, seed=10)
    with pytest.raises(ValueError, match="names"):
        distribution_metrics(R, R, names=("a", "b"))


def test_distribution_metrics_emits_per_feature_columns():
    R = feature_cloud(60, seed=11)
    m = distribution_metrics(R, feature_cloud(60, seed=12), names=feature_names())
    for nm in ("spread_exponent", "cone_half_angle_deg", "shape_ratio"):
        assert f"mdd_{nm}" in m and f"ks_{nm}" in m and f"w1_{nm}" in m


def test_no_torch_import():
    """calibration.py and width.py must stay torch-free and so must this module
    -- on Windows a second OpenMP runtime in the process can abort the
    interpreter mid-BLAS (see sprayvae/__init__.py). Importing the submodule
    directly must not drag torch in."""
    import subprocess
    import sys
    code = ("import sprayvae.distribution, sys; "
            "sys.exit(1 if 'torch' in sys.modules else 0)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


# ================================================================
# Comparing MEAN sprays (27_mean_spray_comparison.py)
# ================================================================


def test_condition_mean_basic():
    F = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    m, sem, n = condition_mean(F)
    assert m == pytest.approx([2.0, 20.0])
    assert n.tolist() == [3, 3]
    assert sem[0] == pytest.approx(np.std([1, 2, 3], ddof=1) / np.sqrt(3))


def test_condition_mean_skips_nan_per_feature_not_per_frame():
    """A frame whose fit failed at the LAST axial station still carries usable
    information at the first four. Dropping the whole frame would shrink the
    sample for no reason, so n differs between features and is returned."""
    F = np.array([[1.0, 10.0], [2.0, np.nan], [3.0, 30.0]])
    m, sem, n = condition_mean(F)
    assert n.tolist() == [3, 2]
    assert m == pytest.approx([2.0, 20.0])


def test_condition_mean_sem_shrinks_with_sample_size():
    """sem is the uncertainty of the MEAN, not the spread of the frames -- the
    distinction this whole script rests on, since the spread is large and
    unmatched while the mean can still be pinned down."""
    rng = np.random.RandomState(0)
    wide = rng.randn(2000, 1) * 5.0
    _, sem_big, _ = condition_mean(wide)
    _, sem_small, _ = condition_mean(wide[:50])
    assert sem_big[0] < sem_small[0]
    assert sem_big[0] == pytest.approx(5.0 / np.sqrt(2000), rel=0.15)


def test_condition_mean_single_frame_has_no_standard_error():
    m, sem, n = condition_mean(np.array([[4.0, 5.0]]))
    assert m == pytest.approx([4.0, 5.0])
    assert np.isnan(sem).all()
    assert n.tolist() == [1, 1]


def test_paired_comparison_perfect_agreement():
    r = np.linspace(1, 10, 25)[:, None]
    rows, _ = paired_comparison(r, r.copy(), names=["x"])
    row = rows[0]
    assert row["r2"] == pytest.approx(1.0)
    assert row["slope"] == pytest.approx(1.0)
    assert row["bias"] == pytest.approx(0.0)
    assert row["mae"] == pytest.approx(0.0)
    assert row["pearson"] == pytest.approx(1.0)


def test_paired_comparison_detects_range_compression():
    """The scaling-law comparison signature: generated widths sit above 1:1 at the narrow
    end and below at the wide end. Perfect ordering, degraded accuracy, slope
    below 1 -- and only the 1:1 r2 sees it, which is why the r2 here is not
    computed against a fitted line."""
    r = np.linspace(1, 10, 25)[:, None]
    g = 0.6 * r + 0.4 * r.mean()             # pulled toward the middle
    rows, _ = paired_comparison(r, g, names=["x"])
    row = rows[0]
    assert row["pearson"] == pytest.approx(1.0)
    assert row["slope"] == pytest.approx(0.6, abs=1e-6)
    assert 0.0 < row["r2"] < 1.0


def test_paired_comparison_separates_offset_from_compression():
    """A pure offset leaves the slope at 1 and moves the bias; compression moves
    the slope. Reporting both is what tells a recalibration from a redesign."""
    r = np.linspace(1, 10, 25)[:, None]
    rows, _ = paired_comparison(r, r + 2.0, names=["x"])
    assert rows[0]["slope"] == pytest.approx(1.0)
    assert rows[0]["bias"] == pytest.approx(2.0)
    assert rows[0]["pearson"] == pytest.approx(1.0)
    assert rows[0]["r2"] < 1.0


def test_paired_comparison_r2_goes_negative_when_worse_than_a_constant():
    """A model doing worse than predicting one value everywhere must be able to
    say so; a fitted-line r2 would report a cheerful positive number here."""
    r = np.linspace(1, 10, 25)[:, None]
    g = -r + 11.0                            # perfectly anti-correlated
    rows, _ = paired_comparison(r, g, names=["x"])
    assert rows[0]["r2"] < 0.0
    assert rows[0]["pearson"] == pytest.approx(-1.0)


def test_paired_comparison_frac_within_2se():
    r = np.zeros((100, 1))
    g = np.concatenate([np.full((60, 1), 0.1), np.full((40, 1), 10.0)])
    sem = np.full((100, 1), 0.1)
    rows, Z = paired_comparison(r, g, sem, sem, names=["x"])
    assert rows[0]["frac_within_2se"] == pytest.approx(0.6)
    assert Z.shape == (100, 1)
    assert abs(Z[0, 0]) < 2 and abs(Z[-1, 0]) > 2


def test_paired_comparison_without_sem_reports_nan_not_a_pass():
    r = np.linspace(1, 5, 10)[:, None]
    rows, Z = paired_comparison(r, r.copy(), names=["x"])
    assert Z is None
    assert np.isnan(rows[0]["frac_within_2se"])


def test_paired_comparison_relative_bias_uses_the_median():
    """The non-flashing spreading exponent sits near zero, so one tiny
    denominator would dominate a mean ratio."""
    r = np.array([[1.0], [1.0], [1e-6]])
    g = np.array([[1.1], [1.1], [1e-6 + 1.0]])
    rows, _ = paired_comparison(r, g, names=["x"])
    assert rows[0]["rel_bias"] == pytest.approx(0.1, rel=1e-6)


def test_paired_comparison_ignores_conditions_missing_on_either_side():
    r = np.array([[1.0], [2.0], [np.nan], [4.0]])
    g = np.array([[1.0], [2.0], [3.0], [np.nan]])
    rows, _ = paired_comparison(r, g, names=["x"])
    assert rows[0]["n_conditions"] == 2


def test_paired_comparison_rejects_mismatched_shapes_and_names():
    with pytest.raises(ValueError, match="must match"):
        paired_comparison(np.zeros((5, 2)), np.zeros((5, 3)))
    with pytest.raises(ValueError, match="names"):
        paired_comparison(np.zeros((5, 2)), np.zeros((5, 2)), names=["only_one"])


def test_frame_features_shape_and_empty():
    frames = np.stack([
        _profile_image(w0=0.18, expo=0.6, seed=s) for s in range(4)])
    F = frame_features(frames, 0.3)
    assert F.shape == (4, len(feature_names()))
    assert np.isfinite(F).any()
    assert frame_features([], 0.3).shape == (0, len(feature_names()))


def _profile_image(w0, expo, seed, n=128, crop_mm=15.0, d_mm=0.3):
    """A synthetic plume whose FWHM follows w0 (z/d)^expo -- the same generator
    tests/smoke_fixture_2526.py uses, so frame_features is exercised on rendered
    pixels through the real Gaussian fit rather than on hand-made profiles."""
    rng = np.random.RandomState(seed)
    z = crop_mm * (n - 0.5 - np.arange(n)) / n
    x = np.arange(n) - (n - 1) / 2.0
    w_mm = w0 * (1 + 0.05 * rng.randn()) * np.maximum(z / d_mm, 1e-6) ** expo
    sigma_px = np.clip(w_mm / 2.3548 / (crop_mm / n), 1.2, 40.0)
    img = 0.8 * np.exp(-(x[None, :] ** 2) / (2.0 * sigma_px[:, None] ** 2))
    return np.clip(img + 0.02 * rng.rand(n, n), 0, 1)


def test_frame_features_recovers_the_exponent_from_rendered_pixels():
    """End to end: render plumes with a known spreading exponent, fit them the
    way the pipeline does, and the feature must come back as that exponent."""
    frames = np.stack([_profile_image(w0=0.18, expo=0.62, seed=s) for s in range(6)])
    F = frame_features(frames, 0.3)
    col = F[:, list(feature_names()).index("spread_exponent")]
    assert np.nanmean(col) == pytest.approx(0.62, abs=0.05)
