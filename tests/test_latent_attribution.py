"""Per-dimension accounting of what the latent space encodes.

Written BEFORE the implementation.

The latent-space diagnostics say the dominant latent component correlates ~0.47 with
mean image brightness and ~0.03 with Ja -- an honest but qualitative claim,
resting on one PCA component and two correlations. This turns it into a full
accounting: for every latent dimension, how much of its variance each physical
factor explains, and how much is left over.

The distinction that matters for the paper: a dimension explained by BRIGHTNESS
is encoding a camera artifact, a dimension explained by WIDTH RESIDUAL is
encoding spray physics, and a dimension explained by the CONDITIONS is
duplicating work the condition embedding already does.
"""
import numpy as np
import pytest


def test_a_dimension_that_is_a_factor_is_fully_explained():
    from sprayvae.diagnostics import latent_attribution
    rng = np.random.RandomState(0)
    n = 400
    brightness = rng.randn(n)
    z = np.column_stack([brightness, rng.randn(n)])
    df = latent_attribution(z, {"brightness": brightness})
    assert df.loc[0, "brightness"] == pytest.approx(1.0, abs=1e-6)
    assert df.loc[1, "brightness"] < 0.05


def test_noise_dimension_explains_nothing():
    from sprayvae.diagnostics import latent_attribution
    rng = np.random.RandomState(1)
    n = 500
    z = rng.randn(n, 3)
    factors = {"ja": rng.randn(n), "oh": rng.randn(n)}
    df = latent_attribution(z, factors)
    assert (df[["ja", "oh"]].values < 0.05).all()
    assert (df["all_factors"] < 0.10).all()


def test_multivariate_r2_is_at_least_the_best_univariate():
    """Sanity on the arithmetic: adding predictors cannot explain less."""
    from sprayvae.diagnostics import latent_attribution
    rng = np.random.RandomState(2)
    n = 600
    a, b = rng.randn(n), rng.randn(n)
    z = np.column_stack([0.7 * a + 0.5 * b, a - 0.2 * b, rng.randn(n)])
    df = latent_attribution(z, {"a": a, "b": b})
    for i in df.index:
        assert df.loc[i, "all_factors"] >= max(df.loc[i, "a"], df.loc[i, "b"]) - 1e-9


def test_unexplained_complements_the_multivariate_fit():
    from sprayvae.diagnostics import latent_attribution
    rng = np.random.RandomState(3)
    n = 400
    a = rng.randn(n)
    z = np.column_stack([a + 0.3 * rng.randn(n)])
    df = latent_attribution(z, {"a": a})
    assert df.loc[0, "unexplained"] == pytest.approx(1.0 - df.loc[0, "all_factors"], abs=1e-9)


def test_separates_a_physics_dimension_from_an_artifact_dimension():
    """The result the paper needs: two dimensions, one carrying spray physics
    and one carrying a camera artifact, must be told apart."""
    from sprayvae.diagnostics import latent_attribution
    rng = np.random.RandomState(4)
    n = 500
    width_resid = rng.randn(n)
    brightness = rng.randn(n)
    z = np.column_stack([brightness + 0.2 * rng.randn(n),
                         width_resid + 0.2 * rng.randn(n)])
    df = latent_attribution(z, {"brightness": brightness, "width_resid": width_resid})
    assert df.loc[0, "brightness"] > 0.8 and df.loc[0, "width_resid"] < 0.1
    assert df.loc[1, "width_resid"] > 0.8 and df.loc[1, "brightness"] < 0.1


def test_constant_factor_is_reported_as_zero_not_nan():
    """A factor with no variance (e.g. d_mm within a single-diameter subset)
    must not poison the table with NaN."""
    from sprayvae.diagnostics import latent_attribution
    rng = np.random.RandomState(5)
    n = 200
    z = rng.randn(n, 2)
    df = latent_attribution(z, {"const": np.full(n, 3.0), "ok": rng.randn(n)})
    assert np.isfinite(df["const"]).all() and (df["const"] == 0).all()


def test_dead_latent_dimension_is_flagged():
    """A collapsed dimension carries no information at all; reporting R^2 on it
    is meaningless and it should be marked rather than silently scored."""
    from sprayvae.diagnostics import latent_attribution
    rng = np.random.RandomState(6)
    n = 300
    z = np.column_stack([rng.randn(n), np.full(n, 0.5) + 1e-9 * rng.randn(n)])
    df = latent_attribution(z, {"a": rng.randn(n)})
    assert bool(df.loc[1, "is_collapsed"]) and not bool(df.loc[0, "is_collapsed"])


def test_rows_are_latent_dimensions_in_order():
    from sprayvae.diagnostics import latent_attribution
    rng = np.random.RandomState(7)
    z = rng.randn(100, 5)
    df = latent_attribution(z, {"a": rng.randn(100)})
    assert list(df.index) == [0, 1, 2, 3, 4]
    assert "latent_std" in df.columns


# ------------------------------------------------- between vs within experiment

def _two_level(n_exp=12, n_frame=40, seed=0):
    """Latent with one between-experiment component and one within-experiment
    component -- the two things that must not be conflated."""
    rng = np.random.RandomState(seed)
    groups = np.repeat(np.arange(n_exp), n_frame)
    exp_level = rng.randn(n_exp)                       # varies BETWEEN experiments only
    frame_level = rng.randn(n_exp * n_frame)           # varies WITHIN experiments
    z = np.column_stack([exp_level[groups] + 0.05 * rng.randn(n_exp * n_frame),
                         frame_level + 0.05 * rng.randn(n_exp * n_frame)])
    return z, groups, exp_level[groups], frame_level


def test_without_groups_a_per_experiment_factor_dominates():
    from sprayvae.diagnostics import latent_attribution
    z, _g, exp_f, frame_f = _two_level()
    df = latent_attribution(z, {"per_exp": exp_f, "per_frame": frame_f})
    assert df.loc[0, "per_exp"] > 0.9


def test_within_experiment_mode_removes_the_between_experiment_signal():
    """The point of the mode. ln_Ja, ln_Oh, ln_d, brightness and width_gold are
    all constant within an experiment, so an ungrouped fit largely measures
    'which experiment is this frame from'. Centring within groups strips that,
    leaving only frame-to-frame variation -- which is the physics question
    the latent-space diagnostics are actually asking."""
    from sprayvae.diagnostics import latent_attribution
    z, groups, exp_f, frame_f = _two_level()
    df = latent_attribution(z, {"per_exp": exp_f, "per_frame": frame_f}, groups=groups)
    assert df.loc[0, "per_exp"] < 0.05, "a per-experiment constant must vanish within groups"
    assert df.loc[1, "per_frame"] > 0.9, "the within-experiment factor must survive"


def test_grouped_and_ungrouped_disagree_when_they_should():
    from sprayvae.diagnostics import latent_attribution
    z, groups, exp_f, frame_f = _two_level()
    ung = latent_attribution(z, {"per_exp": exp_f}, groups=None)
    grp = latent_attribution(z, {"per_exp": exp_f}, groups=groups)
    assert ung.loc[0, "per_exp"] - grp.loc[0, "per_exp"] > 0.8


def test_groups_length_is_validated():
    from sprayvae.diagnostics import latent_attribution
    rng = np.random.RandomState(0)
    z = rng.randn(50, 2)
    with pytest.raises(ValueError, match="groups"):
        latent_attribution(z, {"a": rng.randn(50)}, groups=np.arange(10))
