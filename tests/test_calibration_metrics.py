"""
Unit tests for Models/cvae/calibration.py -- the uncertainty calibration
magnitude ratio + shape correlation used by 11_uncertainty_calibration.py.

Synthetic std/mean maps only, no checkpoints or real frames needed.
"""
import numpy as np
import pytest

from sprayvae.calibration import calibration_metrics


def _decaying_profile(n_rows, n_cols, bright_cols=slice(10, 20), peak=0.3, floor=0.05):
    """Bright column whose std decays linearly with row index (like real
    frame-to-frame variability decaying with distance from the nozzle)."""
    mean_map = np.zeros((n_rows, n_cols))
    mean_map[:, bright_cols] = 0.5
    std_map = np.zeros((n_rows, n_cols))
    std_map[:, bright_cols] = np.linspace(peak, floor, n_rows)[:, None]
    return mean_map, std_map


def test_perfect_calibration_ratio_and_shape():
    mean_map, real_std = _decaying_profile(40, 30)
    gen_std = real_std.copy()  # identical magnitude and shape
    cm = calibration_metrics(real_std, gen_std, mean_map, bright_thresh=0.08)
    assert cm["ratio_gen_over_real"] == pytest.approx(1.0)
    assert cm["profile_corr"] == pytest.approx(1.0)


def test_magnitude_scaling_detected():
    mean_map, real_std = _decaying_profile(40, 30)
    gen_std = real_std * 2.0  # same shape, doubled magnitude (overconfident->inflated)
    cm = calibration_metrics(real_std, gen_std, mean_map, bright_thresh=0.08)
    assert cm["ratio_gen_over_real"] == pytest.approx(2.0)
    assert cm["profile_corr"] == pytest.approx(1.0)  # shape still perfect


def test_wrong_shape_detected_even_with_right_magnitude():
    """The whole point of profile_corr: a ratio near 1.0 does not by itself
    mean the spatial structure is right."""
    mean_map, real_std = _decaying_profile(40, 30)
    gen_std = real_std[::-1, :].copy()  # same values, reversed row order -> wrong shape
    cm = calibration_metrics(real_std, gen_std, mean_map, bright_thresh=0.08)
    assert cm["ratio_gen_over_real"] == pytest.approx(1.0)  # magnitude unaffected by row order
    assert cm["profile_corr"] < -0.5  # but shape is badly wrong


def test_thin_jet_fallback_mask():
    """When fewer than 20 pixels clear bright_thresh, falls back to the
    brightest 10% of pixels rather than returning an empty/degenerate mask."""
    n_rows, n_cols = 40, 30
    mean_map = np.full((n_rows, n_cols), 0.02)  # everything below default bright_thresh=0.08
    mean_map[:, 15] = 0.5  # a single thin bright column: 40 px, still < 20 only if narrower
    mean_map[5:10, 15] = 0.03  # punch a few holes below threshold too, to force <20 above 0.08
    std_map = np.full((n_rows, n_cols), 0.1)
    cm = calibration_metrics(std_map, std_map, mean_map, bright_thresh=0.08)
    assert cm["n_spray_px"] > 0
    assert np.isfinite(cm["ratio_gen_over_real"])


def test_zero_real_std_gives_nan_ratio_not_crash():
    mean_map, real_std = _decaying_profile(40, 30)
    real_std[:] = 0.0
    gen_std = np.ones_like(real_std) * 0.1
    cm = calibration_metrics(real_std, gen_std, mean_map, bright_thresh=0.08)
    assert np.isnan(cm["ratio_gen_over_real"])
