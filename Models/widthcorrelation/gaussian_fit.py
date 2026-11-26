"""
Shared per-row Gaussian profile fitting, used by both 03b_batch_fit.py (the
original 30 experiments) and 03b2_batch_fit_new.py (13 new experiments).

Extracted from what used to be two near-identical copies of the same
function (see git history) during the Models/ repo restructuring. The two
callers had genuinely diverged in one place -- 03b2 relaxed the minimum
contiguous-fit-region width from 8px to 6px for the new, narrower
non-flashing jets (b1_n68-72) -- so that is kept as a parameter
(`min_region_px`) rather than silently unified. Everything else (the
log-parabola fast fit + scipy curve_fit hybrid refit for poor-R^2 rows) was
byte-for-byte identical between the two copies.

Method (per frame, per row) -- see 03b_batch_fit.py's module docstring for
the full narrative:
  1. valid columns = window region (avg image > 0 on that row)
  2. baseline B = 10th percentile of the frame row within the window (fog level)
  3. I' = max(I - B, 0); peak A0 = max of lightly smoothed I'
  4. fit pixels with I' >= rel_fit_level*A0 : parabola on ln(I') -> mu, sigma
     (analytic Gaussian LSQ, no iterative optimizer)
  5. R^2 of the model  B + A*exp(-(x-mu)^2/2sigma^2)  over the window columns
  6. if R^2 < r2_refit, one scipy.optimize.curve_fit refinement pass (skipped
     gracefully if scipy.optimize is unavailable, e.g. blocked by Windows
     Application Control / WDAC policies on some machines)
"""
import warnings

import numpy as np

try:
    from scipy.optimize import curve_fit, OptimizeWarning
    warnings.simplefilter("ignore", OptimizeWarning)
except ImportError as e:
    print(f"WARNING: scipy.optimize unavailable ({e}); disabling curve_fit refit fallback")
    curve_fit = None


def gauss_bg(x, A, mu, s, B):
    """B + A * exp(-(x-mu)^2 / 2s^2) -- Gaussian profile on a flat baseline."""
    return B + A * np.exp(-((x - mu) ** 2) / (2 * s ** 2))


def fit_frame(im, window_mask, rows,
              r2_refit=0.90, rel_fit_level=0.30, min_peak=15.0, min_region_px=8):
    """Fit all sampled rows of one frame. Returns dict of 1D arrays (len(rows)).

    Parameters
    ----------
    im : 2D array, one frame (rows x columns)
    window_mask : 2D bool array, same shape as im -- True where the pixel is
        inside the imaging window (from the average image being > 0 there)
    rows : 1D int array, which row indices of `im` to fit
    r2_refit : below this fast-fit R^2, attempt a scipy curve_fit refinement
    rel_fit_level : fit pixels above this fraction of the local peak
    min_peak : minimum baseline-subtracted peak to accept a row at all
    min_region_px : minimum contiguous above-threshold region width to
        attempt a fit (8 for the original 30 experiments' wide flashing
        plumes; 6 for the new narrower non-flashing jets -- see module
        docstring)
    """
    n = len(rows)
    out = {k: np.full(n, np.nan, np.float32) for k in ("sigma", "A", "mu", "B", "r2")}
    for i, r in enumerate(rows):
        wm = window_mask[r]
        if wm.sum() < 50:
            continue
        prof = im[r]
        vals = prof[wm]
        B = np.percentile(vals, 10)
        ip = prof - B
        ip[~wm] = 0.0
        np.maximum(ip, 0.0, out=ip)
        # light smoothing for peak estimate only
        k = np.convolve(ip, np.ones(5) / 5.0, mode="same")
        A0 = k.max()
        if A0 < min_peak:
            continue
        # contiguous region around the peak only (ignore detached fog lumps)
        peak_x = int(np.argmax(k))
        above = ip >= rel_fit_level * A0
        lo = peak_x
        while lo > 0 and above[lo - 1]:
            lo -= 1
        hi = peak_x
        while hi < above.size - 1 and above[hi + 1]:
            hi += 1
        xs = np.arange(lo, hi + 1)
        if xs.size < min_region_px:
            continue

        def logparab(xs_):
            y = np.log(ip[xs_])
            if not np.all(np.isfinite(y)):
                # a baseline-subtracted pixel hit exactly 0 inside the fit
                # window (sensor quantization/dark pixel) -> log(0) = -inf,
                # which would otherwise poison polyfit into returning NaN
                # coefficients that silently pass the `>=`/`>` guards below
                # (NaN comparisons are always False in numpy/Python, so
                # `nan >= 0` and `nan > 12.0` both evaluate False) and crash
                # much later at `int(mu - 3*sigma)`. Reject here instead.
                return None
            c2, c1, c0 = np.polyfit(xs_.astype(np.float64), y, 2)
            if not (np.isfinite(c2) and c2 < 0):
                return None
            s = np.sqrt(-1.0 / (2.0 * c2))
            log_amp = c0 - c1 * c1 / (4.0 * c2)
            if not (np.isfinite(log_amp) and log_amp <= 12.0):  # amplitude > ~1.6e5: degenerate row
                return None
            return (np.exp(log_amp), -c1 / (2.0 * c2), s)

        res = logparab(xs)
        if res is None:
            continue
        A, mu, sigma = res
        # one refinement pass: pixels within mu +/- 3 sigma that are above level
        lo2 = max(int(mu - 3 * sigma), 0)
        hi2 = min(int(mu + 3 * sigma) + 1, ip.size)
        xs2 = np.arange(lo2, hi2)
        xs2 = xs2[ip[xs2] >= rel_fit_level * A0]
        if xs2.size >= min_region_px:
            res2 = logparab(xs2)
            if res2 is not None:
                A, mu, sigma = res2
        if not (0 < sigma < im.shape[1]) or not (0 <= mu < im.shape[1]):
            continue
        xw = np.nonzero(wm)[0]

        def r2_of(Ax, mux, sx, Bx):
            model = Bx + Ax * np.exp(-((xw - mux) ** 2) / (2 * sx ** 2))
            resid = prof[xw] - model
            ss_tot = ((prof[xw] - prof[xw].mean()) ** 2).sum()
            return 1.0 - (resid ** 2).sum() / ss_tot if ss_tot > 0 else np.nan

        r2 = r2_of(A, mu, sigma, B)
        # hybrid: envelope refit with scipy where the local fit is poor
        if r2 < r2_refit and curve_fit is not None:
            try:
                popt, _ = curve_fit(
                    gauss_bg, xw, prof[xw],
                    p0=[A, mu, max(sigma, 30.0), B], maxfev=1000)
                A2, mu2, s2, B2 = popt
                s2 = abs(s2)
                r2b = r2_of(A2, mu2, s2, B2)
                if np.isfinite(r2b) and r2b > r2 and 0 < s2 < im.shape[1]:
                    A, mu, sigma, B, r2 = A2, mu2, s2, B2, r2b
            except RuntimeError:
                pass
        out["sigma"][i] = sigma
        out["A"][i] = A
        out["mu"][i] = mu
        out["B"][i] = B
        out["r2"][i] = r2
    return out
