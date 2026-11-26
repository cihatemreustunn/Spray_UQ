"""Tests for 26_interp_extrap.py's own logic.

Most numbered scripts are entry points and are validated by running them, but
three functions here carry the analysis's correctness rather than its plumbing:
the fixed-metric distance (whose whole point is that five folds share one
axis), the sweep grid, and the rank correlation. Those are tested directly.

The module is loaded by file path because a module name cannot start with a
digit, which is why the rest of the repo reaches numbered scripts by running
them rather than importing them.
"""
import importlib.util
import os

import numpy as np
import pandas as pd
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPT = os.path.join(_HERE, os.pardir, "Models", "cvae", "26_interp_extrap.py")


def _load():
    spec = importlib.util.spec_from_file_location("step26", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


step26 = pytest.importorskip("numpy") and _load()


def nd_frame(conditions):
    """A minimal nondimensional table: one row per (batch, exp) condition.

    load_nondim() derives ln_Ja/ln_Oh/ln_d from Ja_PZ/Oh/d_mm, and
    condition_points() reads the ln columns, so the fixture supplies both --
    exactly the columns the real nondim_full.csv carries.
    """
    rows = []
    for i, (ja, oh, d) in enumerate(conditions):
        rows.append(dict(batch=1, exp=100 + i, Ja_PZ=ja, Oh=oh, d_mm=d,
                         ln_Ja=np.log(ja), ln_Oh=np.log(oh), ln_d=np.log(d)))
    return pd.DataFrame(rows)


CONDS = [(40, 0.0026, 0.2), (50, 0.0028, 0.2), (60, 0.0030, 0.3),
         (70, 0.0031, 0.3), (25, 0.0021, 0.4), (30, 0.0022, 0.4)]


# ------------------------------------------------------------- gap_ratios


def test_a_training_condition_is_at_zero_distance_from_its_own_set():
    nd = nd_frame(CONDS)
    keys = [(1, 100 + i) for i in range(len(CONDS))]
    scale = step26.axis_scale(step26.condition_points(keys, nd))
    r = step26.gap_ratios(keys[0], keys, nd, scale)
    assert r["distance"] == pytest.approx(0.0)
    assert r["gap_ratio"] == pytest.approx(0.0)
    assert r["nearest_exp"] == "b1 n100"


def test_distance_to_a_subset_is_never_smaller_than_to_the_whole():
    """The invariant the fixed metric buys, and the reason `scale` is a
    parameter: with each set standardising by its own spread this fails, and
    then error-vs-distance pools five incomparable axes onto one plot."""
    nd = nd_frame(CONDS)
    keys = [(1, 100 + i) for i in range(len(CONDS))]
    scale = step26.axis_scale(step26.condition_points(keys, nd))
    for q in keys:
        others = [k for k in keys if k != q]
        for drop in range(len(others)):
            subset = [k for j, k in enumerate(others) if j != drop]
            d_all = step26.gap_ratios(q, others, nd, scale)["distance"]
            d_sub = step26.gap_ratios(q, subset, nd, scale)["distance"]
            assert d_sub >= d_all - 1e-12


def test_per_set_scaling_breaks_that_invariant():
    """Demonstrates the bug the fixed metric prevents, so the guard is not
    removed later as redundant."""
    nd = nd_frame(CONDS)
    keys = [(1, 100 + i) for i in range(len(CONDS))]
    q = keys[0]
    others = [k for k in keys if k != q]
    violated = False
    for drop in range(len(others)):
        subset = [k for j, k in enumerate(others) if j != drop]
        d_all = step26.gap_ratios(
            q, others, nd, step26.axis_scale(step26.condition_points(others, nd)))["distance"]
        d_sub = step26.gap_ratios(
            q, subset, nd, step26.axis_scale(step26.condition_points(subset, nd)))["distance"]
        violated |= d_sub < d_all - 1e-9
    assert violated, ("per-set scaling happened not to reorder these points; pick a "
                      "fixture where it does, or the guard is untested")


def test_nearest_neighbour_is_named_not_just_indexed():
    nd = nd_frame(CONDS)
    keys = [(1, 100 + i) for i in range(len(CONDS))]
    scale = step26.axis_scale(step26.condition_points(keys, nd))
    # (26, 0.00215, 0.4) sits next to the first non-flashing point, b1 n104
    probe = nd_frame(CONDS + [(26, 0.00215, 0.4)])
    r = step26.gap_ratios((1, 106), keys, probe, scale)
    assert r["nearest_exp"] == "b1 n104"


def test_gap_ratio_scales_with_the_training_sets_own_widest_gap():
    """The denominator is deliberately per-set (section 16's yardstick), so the
    same distance yields different ratios against a dense and a sparse set."""
    nd = nd_frame(CONDS)
    keys = [(1, 100 + i) for i in range(len(CONDS))]
    scale = step26.axis_scale(step26.condition_points(keys, nd))
    dense = step26.gap_ratios((1, 100), keys[1:], nd, scale)
    sparse = step26.gap_ratios((1, 100), [keys[1], keys[4]], nd, scale)
    # keys[1] is the nearest point in both sets, so the DISTANCE is identical...
    assert dense["distance"] == pytest.approx(sparse["distance"])
    # ...while the sparse set's own widest gap is larger, so the same distance
    # reads as a smaller fraction of it. That is the intended behaviour, and it
    # is why the fold and LOEO ratios are not orderable.
    assert sparse["widest_gap"] > dense["widest_gap"]
    assert sparse["gap_ratio"] < dense["gap_ratio"]


# --------------------------------------------------------------- axis_grid


def test_axis_grid_spans_the_measured_range_plus_the_margin():
    pts = np.array([[np.log(40), np.log(0.0026), np.log(0.2)],
                    [np.log(80), np.log(0.0031), np.log(0.4)]])
    vals, (lo, hi) = step26.axis_grid(pts, 0, n=11, margin=0.5)
    assert lo == pytest.approx(np.log(40)) and hi == pytest.approx(np.log(80))
    span = hi - lo
    assert vals[0] == pytest.approx(lo - 0.5 * span)
    assert vals[-1] == pytest.approx(hi + 0.5 * span)
    assert len(vals) == 11
    assert np.all(np.diff(vals) > 0)


def test_axis_grid_with_zero_margin_is_exactly_the_measured_range():
    pts = np.array([[0.0, 0.0, 0.0], [2.0, 1.0, 0.5]])
    vals, (lo, hi) = step26.axis_grid(pts, 1, n=5, margin=0.0)
    assert vals[0] == pytest.approx(lo) and vals[-1] == pytest.approx(hi)


def test_axis_grid_margin_is_relative_to_each_axis_span():
    """ln Ja spans roughly twice ln d in the real data (section 16), so an
    absolute margin would push one axis far further out than the other."""
    pts = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.5]])
    wide, _ = step26.axis_grid(pts, 0, n=3, margin=1.0)
    narrow, _ = step26.axis_grid(pts, 2, n=3, margin=1.0)
    # span + 2 * margin * span: 2 + 2*2 = 6 on axis 0, 0.5 + 2*0.5 = 1.5 on axis 2
    assert np.ptp(wide) == pytest.approx(6.0)
    assert np.ptp(narrow) == pytest.approx(1.5)


# ---------------------------------------------------------------- correlate


def test_correlate_recovers_a_monotone_trend():
    df = pd.DataFrame({"g": np.linspace(0.1, 2.0, 20)})
    df["mae"] = 0.2 + 0.5 * df.g
    r = step26.correlate(df, "g", "mae")
    assert r["spearman"] == pytest.approx(1.0)
    assert r["n"] == 20
    assert r["slope"] > 0


def test_correlate_is_near_zero_for_no_relationship():
    rng = np.random.RandomState(0)
    df = pd.DataFrame({"g": rng.rand(60), "mae": rng.rand(60)})
    assert abs(step26.correlate(df, "g", "mae")["spearman"]) < 0.35


def test_correlate_drops_nan_and_inf_rather_than_propagating_them():
    """gap_ratio is None/NaN when a training set has no measured spacing, and
    domain.axis_scale returns inf for a flat axis -- both reach this column, and
    a propagated NaN would silently report no correlation at all."""
    df = pd.DataFrame({"g": [0.1, 0.2, np.nan, 0.4, np.inf, 0.6, 0.7],
                       "mae": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]})
    r = step26.correlate(df, "g", "mae")
    assert r["n"] == 5
    assert r["spearman"] == pytest.approx(1.0)


def test_correlate_degrades_on_too_few_points():
    df = pd.DataFrame({"g": [0.1, 0.2], "mae": [1.0, 2.0]})
    r = step26.correlate(df, "g", "mae")
    assert r["n"] == 2 and np.isnan(r["spearman"])


def test_spearman_is_robust_to_the_outlier_pearson_is_not():
    """Section 5's n138 is exactly such a point, which is why the script leads
    with Spearman."""
    g = np.linspace(0.1, 1.0, 20)
    mae = 0.2 + 0.4 * g
    mae[0] = 12.0                     # one wild low-distance experiment
    r = step26.correlate(pd.DataFrame({"g": g, "mae": mae}), "g", "mae")
    # One rank inversion at the extreme costs Spearman a fixed amount (here
    # +0.71 from +1.0) but costs Pearson the sign of the whole relationship --
    # which is the difference that matters when reading the envelope.
    assert r["spearman"] > 0.6
    assert r["pearson"] < 0.1 < r["spearman"]


# ------------------------------------------------------------- campaigns


def test_campaign_of_strips_only_the_fold_suffix():
    """output/ holds several independent 5-fold campaigns. Grouping them wrongly
    is silent and fatal: the first real run pooled four campaigns into 228 rows
    from 56 experiments and reported a Spearman of +0.03 that meant nothing,
    because each condition carried four different models' errors at one gap
    ratio."""
    assert step26.campaign_of("cvae_final2_f3") == "cvae_final2"
    assert step26.campaign_of("cvae_batch3_f0") == "cvae_batch3"
    assert step26.campaign_of("cvae_ssim0.01_f0") == "cvae_ssim0.01"
    # multi-digit folds, and a name that merely contains "_f"
    assert step26.campaign_of("cvae_x_f12") == "cvae_x"
    assert step26.campaign_of("cvae_final3_prod") == "cvae_final3_prod"
    assert step26.campaign_of("cvae_freebits_f1") == "cvae_freebits"


def test_campaigns_of_the_real_run_names_separate_cleanly():
    """The exact run names that were wrongly pooled must fall into four groups."""
    runs = ["cvae_batch3_f0", "cvae_batch3_f1", "cvae_final2_f0", "cvae_final2_f1",
            "cvae_kfold_f0", "cvae_kfold_f1", "cvae_final_f0"]
    groups = {}
    for r in runs:
        groups.setdefault(step26.campaign_of(r), []).append(r)
    assert set(groups) == {"cvae_batch3", "cvae_final2", "cvae_kfold", "cvae_final"}
    assert len(groups["cvae_final"]) == 1        # single-fold, not a partition
