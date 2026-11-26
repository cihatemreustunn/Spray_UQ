"""How far outside the training set a requested condition really is.

Written BEFORE the implementation.

The recorded domain is an axis-aligned box, and section 12 of test_conditions.py
shows how weak that is: the box's Oh floor comes from the d=0.4 mm experiments
and its ceiling from the d=0.2 mm ones, so it admits combinations that were
never run -- and some, like (Oh=0.0021, d=0.2), that no ammonia state can
produce at all. Flashing occurs only at d in {0.2, 0.3} and non-flashing only at
d=0.4, with no overlap, so "inside the box" says almost nothing about whether
the 56 training points actually surround the query.

The replacement is a distance, not a verdict: standardise each ln axis by the
training spread, take the Euclidean distance to the nearest training condition,
and express it against the training set's own nearest-neighbour spacing. A
query as far from the data as the loneliest training point is from its neighbour
scores 1.0. That number is comparable across axes and across runs, and it
degrades smoothly instead of flipping at a box face.
"""
import os
import numpy as np
import pytest


# a small, exactly-known training set: unit spacing on each axis
GRID = np.array([[x, y, z] for x in (0.0, 1.0, 2.0)
                 for y in (0.0, 1.0) for z in (0.0, 1.0)], dtype=float)


# ------------------------------------------------------------ the metric

def test_a_training_point_is_at_zero_distance():
    from sprayvae.domain import nearest
    d, i = nearest(GRID[5], GRID)
    assert d == pytest.approx(0.0)
    assert i == 5


def test_distance_grows_with_displacement():
    from sprayvae.domain import nearest
    near, _ = nearest(np.array([0.0, 0.0, -0.5]), GRID)
    far, _ = nearest(np.array([0.0, 0.0, -3.0]), GRID)
    assert 0 < near < far


def test_the_nearest_point_is_the_one_reported():
    from sprayvae.domain import nearest
    _, i = nearest(np.array([1.9, 0.1, 0.9]), GRID)
    assert tuple(GRID[i]) == (2.0, 0.0, 1.0)


def test_axes_are_standardised_by_the_training_spread():
    """An axis the training set barely varies along must count for more: a
    0.1 excursion in ln d (which spans 0.69 in the real data) is a bigger
    departure than a 0.1 excursion in ln Ja (which spans 1.49)."""
    from sprayvae.domain import nearest
    wide = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 1.0], [10.0, 1.0]], dtype=float)
    along_wide, _ = nearest(np.array([1.0, 0.0]), wide)     # 1 unit on the wide axis
    along_narrow, _ = nearest(np.array([0.0, 1.0 + 1.0]), wide)  # 1 unit on the narrow one
    assert along_narrow > along_wide


def test_an_axis_with_no_training_spread_admits_only_its_one_value():
    """If every training experiment used the same nozzle, the model has seen
    exactly one diameter. Reporting a finite distance for a different one would
    imply an interpolation the data cannot support."""
    from sprayvae.domain import nearest
    flat = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], dtype=float)
    on, _ = nearest(np.array([0.5, 0.0]), flat)
    off, _ = nearest(np.array([0.5, 0.3]), flat)
    assert np.isfinite(on)
    assert np.isinf(off)


# ------------------------------------------------- the yardstick it is read against

def test_training_gaps_are_leave_one_out_nearest_neighbour_distances():
    """On the unit grid every point's nearest neighbour is one step away, which
    after standardisation is 1/sd on that axis -- the same for all points."""
    from sprayvae.domain import training_gaps
    g = training_gaps(GRID)
    assert g.shape == (len(GRID),)
    assert np.all(g > 0), "no point may be its own nearest neighbour"
    assert g.std() == pytest.approx(0.0, abs=1e-12), "a regular grid has uniform gaps"


def test_a_duplicated_condition_has_a_zero_gap():
    """Repeat experiments at one condition are real; the yardstick must not
    silently treat them as a zero-spacing dataset."""
    from sprayvae.domain import training_gaps
    pts = np.vstack([GRID, GRID[3]])
    g = training_gaps(pts)
    assert g.min() == pytest.approx(0.0)


def test_report_scores_a_training_point_as_well_inside():
    from sprayvae.domain import domain_report
    r = domain_report(GRID[0], GRID)
    assert r["distance"] == pytest.approx(0.0)
    assert r["gap_ratio"] == pytest.approx(0.0)
    assert r["nearest_index"] == 0


def test_report_scores_a_far_query_above_one():
    """gap_ratio > 1 means: further from the data than any training point ever
    was from its own neighbour. That is the line worth warning on."""
    from sprayvae.domain import domain_report
    r = domain_report(np.array([0.0, 0.0, 20.0]), GRID)
    assert r["gap_ratio"] > 1.0
    assert np.isfinite(r["distance"])


def test_report_of_a_point_beside_a_training_condition_stays_well_below_one():
    from sprayvae.domain import domain_report
    r = domain_report(np.array([0.1, 0.05, 0.05]), GRID)
    assert 0.0 < r["gap_ratio"] < 0.5


def test_the_centre_of_a_coarse_cell_can_exceed_one():
    """Not a bug, and worth pinning so nobody "fixes" it: on this deliberately
    coarse grid the middle of a cell IS further from every sample than any
    sample is from its own neighbour. gap_ratio measures distance from the
    data, not membership of its bounding region."""
    from sprayvae.domain import domain_report
    assert domain_report(np.array([0.5, 0.5, 0.5]), GRID)["gap_ratio"] > 1.0


def test_report_carries_the_nearest_condition_back():
    """A number alone is not actionable; "your nearest experiment is b1 n45"
    tells the user what to run instead."""
    from sprayvae.domain import domain_report
    r = domain_report(np.array([1.9, 0.1, 0.9]), GRID)
    assert np.allclose(r["nearest_point"], [2.0, 0.0, 1.0])


# ------------------------------------------------------------ degenerate input

def test_a_single_training_point_has_no_measurable_spacing():
    """One point gives no yardstick, so gap_ratio must be None rather than a
    fabricated number. The distance is infinite because a lone point has zero
    spread on every axis: the model saw one condition, so every other condition
    is outside its evidence, not merely far from it."""
    from sprayvae.domain import domain_report
    r = domain_report(np.array([1.0, 1.0, 1.0]), np.array([[0.0, 0.0, 0.0]]))
    assert r["gap_ratio"] is None and r["widest_training_gap"] is None
    assert np.isinf(r["distance"])


def test_a_single_training_point_is_still_matched_exactly():
    from sprayvae.domain import domain_report
    r = domain_report(np.array([0.0, 0.0, 0.0]), np.array([[0.0, 0.0, 0.0]]))
    assert r["distance"] == pytest.approx(0.0)


def test_empty_training_points_are_refused():
    from sprayvae.domain import nearest
    with pytest.raises(ValueError, match="no training"):
        nearest(np.array([0.0, 0.0, 0.0]), np.empty((0, 3)))


def test_a_query_of_the_wrong_width_is_refused():
    from sprayvae.domain import nearest
    with pytest.raises(ValueError, match="3"):
        nearest(np.array([0.0, 0.0]), GRID)


def test_a_non_finite_query_is_refused():
    from sprayvae.domain import nearest
    with pytest.raises(ValueError):
        nearest(np.array([0.0, np.nan, 0.0]), GRID)


# ------------------------------------------------------- against the real data

def test_the_real_training_set_is_dense_relative_to_the_extrapolation_that_failed():
    """The concrete case: d=1.5 mm, Oh=0.011, Ja=64.2 produced two vertical
    stripes. It should score far outside, while a real experiment scores inside.
    If this ever stops holding, the metric has stopped meaning anything."""
    import pandas as pd
    from sprayvae.domain import domain_report
    from sprayvae.paths import NONDIM_CSV
    if not os.path.exists(NONDIM_CSV):
        pytest.skip("needs the experimental condition table (not distributed)")
    nd = pd.read_csv(NONDIM_CSV)
    pts = np.log(nd[["Ja_PZ", "Oh", "d_mm"]].values.astype(float))

    real = domain_report(pts[0], pts)
    assert real["gap_ratio"] == pytest.approx(0.0)

    bad = domain_report(np.log([64.2, 0.011, 1.5]), pts)
    assert bad["gap_ratio"] > 5.0, "the failing command must score plainly outside"
