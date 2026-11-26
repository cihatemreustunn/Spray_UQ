"""
Unit tests for Models/widthcorrelation/gaussian_fit.py -- the per-row
Gaussian profile fit shared by 03b_batch_fit.py and 03b2_batch_fit_new.py.

All tests use synthetic rows built from gauss_bg() itself (plus noise), not
real experiment data, so they run fast, need no GPU, and need no local data
files -- suitable for CI.
"""
import numpy as np

from gaussian_fit import gauss_bg, fit_frame


def make_row(width, mu, sigma, A, B, noise_std=0.0, seed=0):
    rng = np.random.default_rng(seed)
    x = np.arange(width)
    row = gauss_bg(x, A, mu, sigma, B)
    if noise_std > 0:
        row = row + rng.normal(0, noise_std, width)
    return row


def make_frame(n_rows, width, mu, sigma, A, B, noise_std=0.0, seed=0):
    """Same profile repeated on every row -- window_mask all-True."""
    row = make_row(width, mu, sigma, A, B, noise_std=noise_std, seed=seed)
    im = np.tile(row, (n_rows, 1))
    mask = np.ones((n_rows, width), dtype=bool)
    return im, mask


def test_gauss_bg_matches_definition():
    x = np.array([0.0, 1.0, 2.0])
    y = gauss_bg(x, A=10.0, mu=1.0, s=2.0, B=5.0)
    expected = 5.0 + 10.0 * np.exp(-((x - 1.0) ** 2) / (2 * 2.0 ** 2))
    assert np.allclose(y, expected)


def test_fit_frame_recovers_clean_gaussian():
    true_mu, true_sigma, true_A, true_B = 100.0, 15.0, 500.0, 20.0
    im, mask = make_frame(3, 200, true_mu, true_sigma, true_A, true_B, noise_std=0.0)
    out = fit_frame(im, mask, rows=np.array([0, 1, 2]))
    assert np.allclose(out["mu"], true_mu, atol=1.0)
    assert np.allclose(out["sigma"], true_sigma, atol=1.0)
    assert np.allclose(out["A"], true_A, rtol=0.05)
    assert np.all(out["r2"] > 0.99)


def test_fit_frame_recovers_noisy_gaussian_with_refit():
    """Noisy enough that the fast log-parabola fit alone lands below
    r2_refit, exercising the scipy curve_fit hybrid-refit branch."""
    true_mu, true_sigma, true_A, true_B = 90.0, 12.0, 300.0, 10.0
    im, mask = make_frame(1, 180, true_mu, true_sigma, true_A, true_B, noise_std=8.0, seed=3)
    out = fit_frame(im, mask, rows=np.array([0]))
    assert np.allclose(out["mu"], true_mu, atol=3.0)
    assert np.allclose(out["sigma"], true_sigma, atol=3.0)


def test_fit_frame_rejects_below_min_peak():
    """A row with peak height under min_peak should come back all-NaN, not
    a spurious fit."""
    im, mask = make_frame(1, 100, mu=50.0, sigma=10.0, A=5.0, B=1.0)  # A=5 < default min_peak=15
    out = fit_frame(im, mask, rows=np.array([0]))
    assert np.isnan(out["sigma"][0])
    assert np.isnan(out["mu"][0])


def test_fit_frame_respects_min_region_px():
    """A very narrow peak (region width < min_region_px) should be skipped
    when min_region_px is high, but recovered when it's relaxed -- this is
    exactly the original-30-vs-new-13 distinction between 03b_batch_fit.py
    (min_region_px=8) and 03b2_batch_fit_new.py (min_region_px=6)."""
    # sigma=2 -> the >=30%-of-peak region is only a few px wide
    true_mu, true_sigma, true_A, true_B = 50.0, 2.0, 200.0, 5.0
    im, mask = make_frame(1, 100, true_mu, true_sigma, true_A, true_B)

    out_strict = fit_frame(im, mask, rows=np.array([0]), min_region_px=50)
    assert np.isnan(out_strict["sigma"][0]), "region should be rejected as too narrow"

    out_relaxed = fit_frame(im, mask, rows=np.array([0]), min_region_px=2)
    assert np.allclose(out_relaxed["sigma"][0], true_sigma, atol=1.0)


def test_fit_frame_masked_row_skipped():
    """A row with < 50 unmasked (in-window) pixels should be skipped, not
    fit garbage."""
    im, mask = make_frame(1, 100, mu=50.0, sigma=10.0, A=200.0, B=5.0)
    mask[0, :] = False
    mask[0, 45:55] = True  # only 10 px unmasked, < the 50px minimum
    out = fit_frame(im, mask, rows=np.array([0]))
    assert np.isnan(out["sigma"][0])


def test_fit_frame_handles_nan_polyfit_coefficients(monkeypatch):
    """Regression test for a real crash hit processing Batch 3 data:

        ValueError: cannot convert float NaN to integer

    at `int(mu - 3 * sigma)`. Root cause: np.polyfit can return NaN
    coefficients for an ill-conditioned/degenerate fit window (in
    production this happened via a baseline-subtracted pixel landing at
    exactly 0 inside the fit region -> log(0) = -inf -> NaN polyfit
    coefficients). The old guards `if c2 >= 0: return None` and
    `if log_amp > 12.0: return None` silently let NaN through, because NaN
    comparisons are always False in numpy/Python (`nan >= 0` and
    `nan > 12.0` both evaluate False) -- so a degenerate fit was treated as
    if it had passed validation, and the NaN propagated out to crash later.

    Rather than depend on a fragile, hard-to-construct pixel arrangement
    that happens to make polyfit itself return NaN (verified by hand while
    diagnosing this, but not a reliable/readable thing to assert on), this
    monkeypatches np.polyfit directly to return NaN coefficients -- which
    exercises the exact guard that was fixed, deterministically. Confirmed
    by hand that this test fails with the pre-fix guards (`c2 >= 0` /
    `log_amp > 12.0`) and passes with the fix (`np.isfinite(c2) and c2 < 0`
    / `np.isfinite(log_amp) and log_amp <= 12.0`)."""
    def fake_polyfit(*args, **kwargs):
        return np.array([np.nan, np.nan, np.nan])
    monkeypatch.setattr(np, "polyfit", fake_polyfit)

    width = 150
    x = np.arange(width)
    row = gauss_bg(x, 250.0, 75.0, 10.0, 8.0)
    im = np.tile(row, (1, 1))
    mask = np.ones((1, width), dtype=bool)

    out = fit_frame(im, mask, rows=np.array([0]))  # must not raise
    assert np.isnan(out["sigma"][0])
