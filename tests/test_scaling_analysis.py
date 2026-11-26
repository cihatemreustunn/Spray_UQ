"""Power-law fitting and latent-coupling checks.

Written BEFORE the implementation.

Two analyses, both on the trained model, neither requiring retraining:

  fit_width_power_law  fits  W/d = C (z/d)^a Ja^b Oh^c  -- the exact form of the
      established correlation. Fit it to the GOLD widths and it reproduces the
      correlation; fit it to VAE-GENERATED widths and you can ask whether the
      network recovered the same scaling without being told it. Standard errors
      matter here: "the exponents match" is only meaningful with an interval.

  coupling_summary  measures whether frame-to-frame brightness and width move
      together. In the real data that correlation is r ~ +0.64 (flashing); the
      question is whether traversing a latent dimension reproduces it.
"""
import numpy as np
import pandas as pd
import pytest


def _synthetic(C=5.5, a=0.58, b=0.94, c=1.90, n_exp=20, n_z=30, noise=0.0, seed=0):
    rng = np.random.RandomState(seed)
    Ja = rng.uniform(40, 80, n_exp)
    Oh = rng.uniform(0.002, 0.005, n_exp)
    d = rng.choice([0.2, 0.3], n_exp)
    z = np.linspace(0.5, 15.0, n_z)
    ZZ, JJ, OO, DD = [], [], [], []
    for i in range(n_exp):
        ZZ.append(z); JJ.append(np.full(n_z, Ja[i]))
        OO.append(np.full(n_z, Oh[i])); DD.append(np.full(n_z, d[i]))
    z_mm = np.concatenate(ZZ); Ja_ = np.concatenate(JJ)
    Oh_ = np.concatenate(OO); d_mm = np.concatenate(DD)
    ln_wd = np.log(C) + a * np.log(z_mm / d_mm) + b * np.log(Ja_) + c * np.log(Oh_)
    if noise:
        ln_wd = ln_wd + rng.randn(len(ln_wd)) * noise
    return z_mm, np.exp(ln_wd) * d_mm, d_mm, Ja_, Oh_


def test_recovers_known_exponents_exactly_without_noise():
    from sprayvae.diagnostics import fit_width_power_law
    z, w, d, Ja, Oh = _synthetic()
    f = fit_width_power_law(z, w, d, Ja, Oh)
    assert f["a"] == pytest.approx(0.58, abs=1e-6)
    assert f["b"] == pytest.approx(0.94, abs=1e-6)
    assert f["c"] == pytest.approx(1.90, abs=1e-6)
    assert f["C"] == pytest.approx(5.5, rel=1e-6)
    assert f["r2"] == pytest.approx(1.0, abs=1e-9)


def test_recovers_exponents_under_noise_and_reports_uncertainty():
    from sprayvae.diagnostics import fit_width_power_law
    z, w, d, Ja, Oh = _synthetic(noise=0.05, seed=1)
    f = fit_width_power_law(z, w, d, Ja, Oh)
    for k, true in (("a", 0.58), ("b", 0.94), ("c", 1.90)):
        assert abs(f[k] - true) < 4 * f[f"{k}_se"], f"{k} outside 4 standard errors"
        assert f[f"{k}_se"] > 0
    assert 0.9 < f["r2"] <= 1.0


def test_nan_rows_are_dropped_not_propagated():
    """Generated frames often yield no usable fit at some z; those rows must be
    dropped, not turned into a NaN fit."""
    from sprayvae.diagnostics import fit_width_power_law
    z, w, d, Ja, Oh = _synthetic()
    w = w.copy(); w[::7] = np.nan
    f = fit_width_power_law(z, w, d, Ja, Oh)
    assert np.isfinite(f["a"]) and f["n"] == int(np.isfinite(w).sum())


def test_refuses_to_fit_a_rank_deficient_design():
    """One experiment means Ja and Oh are constants; the exponents are then
    unidentifiable and must not be reported as if they were fitted."""
    from sprayvae.diagnostics import fit_width_power_law
    z, w, d, Ja, Oh = _synthetic(n_exp=1)
    f = fit_width_power_law(z, w, d, Ja, Oh)
    assert f["rank_deficient"] and not np.isfinite(f["b"])


def test_exponent_comparison_flags_agreement_and_disagreement():
    from sprayvae.diagnostics import compare_power_laws, fit_width_power_law
    z, w, d, Ja, Oh = _synthetic(noise=0.03, seed=2)
    ref = fit_width_power_law(z, w, d, Ja, Oh)

    same = compare_power_laws(ref, ref)
    assert all(v["agrees"] for v in same.values())

    z2, w2, d2, Ja2, Oh2 = _synthetic(a=0.58, b=0.10, c=1.90, noise=0.03, seed=3)
    other = fit_width_power_law(z2, w2, d2, Ja2, Oh2)
    cmp = compare_power_laws(ref, other)
    assert cmp["a"]["agrees"], "the z/d exponent is unchanged and should agree"
    assert not cmp["b"]["agrees"], "the Ja exponent differs 0.94 vs 0.10 and must not agree"


def test_comparison_reports_the_z_score_not_just_a_verdict():
    from sprayvae.diagnostics import compare_power_laws, fit_width_power_law
    z, w, d, Ja, Oh = _synthetic(noise=0.03, seed=4)
    f = fit_width_power_law(z, w, d, Ja, Oh)
    cmp = compare_power_laws(f, f)
    for k in ("a", "b", "c"):
        assert set(cmp[k]) >= {"ref", "test", "diff", "z_score", "agrees"}


# ------------------------------------------------------------ coupling

def test_coupling_is_one_for_perfectly_coupled_signals():
    from sprayvae.diagnostics import coupling_summary
    x = np.linspace(0, 1, 50)
    s = coupling_summary(x, 2 * x + 1)
    assert s["r"] == pytest.approx(1.0, abs=1e-9) and s["n"] == 50


def test_coupling_detects_the_wrong_sign():
    """A latent dial that makes frames brighter but NARROWER has not learned the
    physical coupling, whatever its correlation magnitude."""
    from sprayvae.diagnostics import coupling_summary
    x = np.linspace(0, 1, 40)
    s = coupling_summary(x, -x, ref_r=0.64)
    assert s["r"] < 0 and not s["direction_matches"]


def test_coupling_compares_against_the_measured_reference():
    from sprayvae.diagnostics import coupling_summary
    rng = np.random.RandomState(0)
    x = rng.randn(200)
    y = 0.64 * x + np.sqrt(1 - 0.64 ** 2) * rng.randn(200)
    s = coupling_summary(x, y, ref_r=0.64)
    assert s["direction_matches"] and abs(s["r"] - 0.64) < 0.15
    assert s["ref_r"] == 0.64


def test_coupling_handles_a_constant_input():
    from sprayvae.diagnostics import coupling_summary
    s = coupling_summary(np.ones(20), np.arange(20.0))
    assert not np.isfinite(s["r"]) and not s["direction_matches"]


def test_ill_conditioned_design_is_flagged_even_when_full_rank():
    """Three experiments give a technically full-rank design whose Ja and Oh
    exponents are still meaningless -- a demo run produced -53 and +34 with no
    warning. Rank alone does not catch that; conditioning does."""
    from sprayvae.diagnostics import fit_width_power_law
    z, w, d, Ja, Oh = _synthetic(n_exp=3, n_z=40, noise=0.02, seed=9)
    f = fit_width_power_law(z, w, d, Ja, Oh)
    assert f["ill_conditioned"], "3 experiments must be flagged as ill-conditioned"
    assert f["n_conditions"] == 3, "distinct conditions, not rows, is what constrains them"
    assert np.isfinite(f["cond_number"])


def test_a_well_populated_design_is_not_flagged():
    from sprayvae.diagnostics import fit_width_power_law
    z, w, d, Ja, Oh = _synthetic(n_exp=40, noise=0.02, seed=10)
    f = fit_width_power_law(z, w, d, Ja, Oh)
    assert not f["ill_conditioned"] and not f["rank_deficient"]
    assert f["n_conditions"] >= 10


# ------------------------------------------- clustered standard errors

def _clustered(n_exp=40, n_z=60, exp_sigma=0.25, row_sigma=0.02, seed=0):
    """Rows within an experiment share a common offset -- exactly what 64
    z-values off the same spray look like."""
    rng = np.random.RandomState(seed)
    z, w, d, Ja, Oh = _synthetic(n_exp=n_exp, n_z=n_z, seed=seed)
    groups = np.repeat(np.arange(n_exp), n_z)
    shock = rng.randn(n_exp)[groups] * exp_sigma + rng.randn(len(w)) * row_sigma
    return z, w * np.exp(shock), d, Ja, Oh, groups


def test_clustered_standard_errors_are_larger_than_ols():
    """OLS treats every (z, experiment) row as an independent observation. They
    are not: 64 z-values off one spray carry one experiment's worth of
    information. On the real run this understated the standard errors by 4.6x
    to 17.3x and turned agreeing exponents into 'DIFFER'."""
    from sprayvae.diagnostics import fit_width_power_law
    z, w, d, Ja, Oh, g = _clustered()
    ols = fit_width_power_law(z, w, d, Ja, Oh)
    cl = fit_width_power_law(z, w, d, Ja, Oh, groups=g)
    assert cl["b_se"] > 3 * ols["b_se"], "clustering must widen the Ja interval substantially"
    assert cl["clustered"] and not ols["clustered"]
    assert cl["n_groups"] == 40


def test_point_estimates_are_unchanged_by_clustering():
    """Clustering changes the uncertainty, never the fit."""
    from sprayvae.diagnostics import fit_width_power_law
    z, w, d, Ja, Oh, g = _clustered()
    ols = fit_width_power_law(z, w, d, Ja, Oh)
    cl = fit_width_power_law(z, w, d, Ja, Oh, groups=g)
    for k in ("a", "b", "c", "r2"):
        assert cl[k] == pytest.approx(ols[k], rel=1e-12)


def test_clustering_can_flip_a_spurious_disagreement_to_agreement():
    from sprayvae.diagnostics import compare_power_laws, fit_width_power_law
    z, w, d, Ja, Oh, g = _clustered(seed=1)
    z2, w2, d2, Ja2, Oh2, g2 = _clustered(seed=2)
    naive = compare_power_laws(fit_width_power_law(z, w, d, Ja, Oh),
                                fit_width_power_law(z2, w2, d2, Ja2, Oh2))
    honest = compare_power_laws(fit_width_power_law(z, w, d, Ja, Oh, groups=g),
                                 fit_width_power_law(z2, w2, d2, Ja2, Oh2, groups=g2))
    assert any(abs(honest[k]["z_score"]) < abs(naive[k]["z_score"]) for k in "abc")


# ------------------------------------------------- traversal coupling

def _traversal(n_dim=2, n_cond=6, n_step=13, real_dim=0, seed=0):
    """One dimension genuinely moves brightness and width together; the others
    barely move the image, but every condition sits at a different brightness
    and width -- the between-condition spread that inflates a pooled r."""
    rng = np.random.RandomState(seed)
    rows = []
    for dim in range(n_dim):
        for c in range(n_cond):
            b0, w0 = 0.10 + 0.04 * c, 2.5 + 0.7 * c        # per-condition offsets
            for t in np.linspace(-2.5, 2.5, n_step):
                if dim == real_dim:
                    br, wd = b0 + 0.02 * t, w0 + 0.12 * t   # coupled, real swing
                else:
                    br, wd = b0 + 0.0002 * t, w0 + 0.001 * t * rng.choice([-1, 1])
                rows.append(dict(dim=dim, batch=1, exp=c, t=t, brightness=br, width_mm=wd))
    return pd.DataFrame(rows)


def test_pooled_correlation_is_inflated_by_between_condition_spread():
    """Documents the trap: every dimension looks strongly coupled when the
    conditions are pooled, because conditions differ in both brightness and
    width. On the real run this reported r = +0.93 for four dimensions whose
    traversals moved the width by 0.03 mm."""
    from sprayvae.diagnostics import traversal_coupling
    df = _traversal()
    res = traversal_coupling(df)
    assert res.loc[res.dim == 1, "pooled_r"].iloc[0] > 0.9
    assert res.loc[res.dim == 1, "within_r_median"].abs().iloc[0] < 0.9


def test_within_condition_coupling_identifies_the_real_dimension():
    from sprayvae.diagnostics import traversal_coupling
    res = traversal_coupling(_traversal())
    real = res[res.dim == 0].iloc[0]
    assert real.within_r_median > 0.9 and real.n_positive == 6
    assert real.width_swing_median > 0.5


def test_effect_size_separates_correlation_from_consequence():
    """A dimension can correlate perfectly and still do nothing. Verdict must
    require a real width swing, not just a high correlation."""
    from sprayvae.diagnostics import traversal_coupling
    res = traversal_coupling(_traversal(), min_width_swing_mm=0.10)
    assert res.loc[res.dim == 0, "verdict"].iloc[0] == "COUPLED"
    assert res.loc[res.dim == 1, "verdict"].iloc[0] == "inactive"


def test_wrong_sign_is_not_reported_as_coupled():
    from sprayvae.diagnostics import traversal_coupling
    df = _traversal()
    df.loc[df.dim == 0, "width_mm"] = (df.loc[df.dim == 0, "width_mm"]
                                        - 0.24 * df.loc[df.dim == 0, "t"])
    res = traversal_coupling(df, min_width_swing_mm=0.10)
    assert res.loc[res.dim == 0, "verdict"].iloc[0] == "wrong sign"
