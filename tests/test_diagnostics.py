"""Agreement between the differentiable width estimator and the gold standard.

Written BEFORE the implementation.

The residual head's target is `measured_width - experiment_mean_width`, both
measured with physics.row_widths. If that estimator disagrees with the
Gaussian-fit widths in step01_width_stats_z15mm.csv -- the gold standard behind
every reported MAE -- then the physics terms are optimising a different
quantity from the one the paper reports, and every downstream number inherits
the discrepancy.

What matters is NOT that the two agree exactly. They cannot: the gold standard
fits at native camera resolution with an R^2 >= 0.80 quality gate that drops
bad rows, while the estimator integrates every row of a 128x128 resample. What
matters is that the disagreement is a CONSISTENT SCALE FACTOR rather than
something that varies experiment to experiment -- a constant factor cancels in
the residual, a varying one does not.
"""
import numpy as np
import pandas as pd
import pytest


def _gold(per_exp_width, z=np.arange(0.5, 15.0, 0.5)):
    """Gold-standard frame in the shape 01_width_stats_z15mm.py writes."""
    rows = []
    for (b, e), w in per_exp_width.items():
        for zz in z:
            rows.append(dict(batch=b, exp=e, z_mm=zz, W_mean=w, regime="flashing"))
    return pd.DataFrame(rows)


def test_perfect_agreement_reports_unit_ratio():
    from sprayvae.diagnostics import width_estimator_agreement
    truth = {(1, 45): 2.0, (1, 61): 4.0, (2, 99): 7.0}
    stats = {k: (v, 0.1) for k, v in truth.items()}
    per_exp, summary = width_estimator_agreement(stats, _gold(truth))
    assert len(per_exp) == 3
    assert summary["ratio_mean"] == pytest.approx(1.0, rel=1e-9)
    assert summary["ratio_cv"] == pytest.approx(0.0, abs=1e-9)
    assert summary["pearson_r"] == pytest.approx(1.0, rel=1e-9)
    assert summary["outliers"] == []


def test_a_constant_scale_factor_is_acceptable():
    """The expected outcome. A uniform bias cancels in the residual target, so
    it must NOT be reported as a failure."""
    from sprayvae.diagnostics import width_estimator_agreement
    truth = {(1, 45): 2.0, (1, 61): 4.0, (2, 99): 7.0, (2, 100): 11.0}
    stats = {k: (v * 1.12, 0.1) for k, v in truth.items()}
    _per_exp, summary = width_estimator_agreement(stats, _gold(truth))
    assert summary["ratio_mean"] == pytest.approx(1.12, rel=1e-9)
    assert summary["ratio_cv"] < 1e-9, "a constant factor must show zero spread"
    assert summary["pearson_r"] == pytest.approx(1.0, rel=1e-9)
    assert summary["passed"], "a consistent scale factor is fine and must pass"


def test_diffuse_experiment_dependent_disagreement_fails():
    """The failure that actually matters: a ratio that drifts across
    experiments does not cancel in the residual.

    Note this is DIFFUSE disagreement -- every experiment off by a different
    amount, none of them an outlier. A single badly-wrong experiment is a
    different failure, caught by the outlier path below (which deliberately
    excludes it from the CV, so that one bad point cannot mask the spread of
    the rest). Both paths are needed; neither substitutes for the other.
    """
    from sprayvae.diagnostics import width_estimator_agreement
    truth = {(1, i): 3.0 + 0.4 * i for i in range(10)}
    ratios = np.linspace(0.80, 1.30, 10)          # smooth drift, no single outlier
    stats = {k: (v * r, 0.1) for (k, v), r in zip(sorted(truth.items()), ratios)}
    _per_exp, summary = width_estimator_agreement(stats, _gold(truth))
    assert summary["outliers"] == [], "no single experiment should look anomalous here"
    assert summary["ratio_cv"] > 0.10, f"CV {summary['ratio_cv']:.3f} should flag the drift"
    assert not summary["passed"]


def test_single_outlier_experiment_is_named():
    from sprayvae.diagnostics import width_estimator_agreement
    truth = {(1, i): 3.0 + 0.1 * i for i in range(12)}
    stats = {k: (v * 1.05, 0.1) for k, v in truth.items()}
    stats[(1, 7)] = (truth[(1, 7)] * 3.0, 0.1)          # one badly wrong
    per_exp, summary = width_estimator_agreement(stats, _gold(truth))
    assert (1, 7) in summary["outliers"], "the bad experiment must be named, not just counted"
    assert per_exp.loc[per_exp.exp == 7, "is_outlier"].all()


def test_experiments_missing_from_the_gold_standard_are_reported_not_dropped():
    """n68/n69 have no usable Gaussian fit within 0-15mm.
    They are legitimately absent, and must be surfaced rather than silently
    vanishing from the comparison."""
    from sprayvae.diagnostics import width_estimator_agreement
    truth = {(1, 45): 2.0, (1, 61): 4.0}
    stats = {(1, 45): (2.0, 0.1), (1, 61): (4.0, 0.1),
             (1, 68): (0.9, 0.05), (1, 69): (0.8, 0.05)}
    per_exp, summary = width_estimator_agreement(stats, _gold(truth))
    assert set(summary["missing_from_gold"]) == {(1, 68), (1, 69)}
    assert len(per_exp) == 2, "comparison rows only for experiments present in both"


def test_z_min_cut_matches_the_correlation_fits():
    """The gold standard includes rows below z=0.5mm that the correlation fits
    exclude; the comparison must apply the same cut or it compares different
    windows."""
    from sprayvae.diagnostics import width_estimator_agreement
    z = np.array([0.1, 0.2, 0.5, 1.0, 5.0, 10.0])
    rows = [dict(batch=1, exp=45, z_mm=zz, W_mean=(0.01 if zz < 0.5 else 4.0),
                 regime="flashing") for zz in z]
    gold = pd.DataFrame(rows)
    per_exp, _s = width_estimator_agreement({(1, 45): (4.0, 0.1)}, gold, z_min_mm=0.5)
    assert float(per_exp.gold_mm.iloc[0]) == pytest.approx(4.0), (
        "near-nozzle rows below z_min must be excluded before averaging"
    )


def test_summary_carries_enough_to_reproduce_the_verdict():
    from sprayvae.diagnostics import width_estimator_agreement
    truth = {(1, 45): 2.0, (1, 61): 4.0, (2, 99): 7.0}
    stats = {k: (v * 1.03, 0.1) for k, v in truth.items()}
    _p, summary = width_estimator_agreement(stats, _gold(truth))
    for key in ("n", "pearson_r", "ratio_mean", "ratio_cv", "outliers",
                "missing_from_gold", "passed", "thresholds"):
        assert key in summary
