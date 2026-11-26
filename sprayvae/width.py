"""Gaussian width fitting on 128x128 generated/real crops.

Moved verbatim from 04_validate_gaussian.py, which is where the log-parabola
fast fit and its scipy refit fallback were defined inline. Extracted so the
width measurement is importable and unit-testable on its own -- and so the
forthcoming differentiable width estimator can be checked against it.
"""
import warnings

import numpy as np

# scipy.optimize pulls in scipy.sparse.linalg (_superlu.pyd) even though we
# only need curve_fit -- on some locked-down Windows setups an Application
# Control / WDAC policy blocks that specific DLL. curve_fit here is only an
# optional refit fallback (used when the fast log-parabola fit's R2<0.85),
# so degrade gracefully instead of crashing the whole script if it's blocked.
try:
    from scipy.optimize import curve_fit, OptimizeWarning
    warnings.simplefilter("ignore", OptimizeWarning)
except ImportError as e:
    print(f"WARNING: scipy.optimize unavailable ({e}); disabling curve_fit refit fallback, "
          f"fast log-parabola fit only")
    curve_fit = None

OUT_SIZE = 128
CROP_MM = 15.0
EFF_PIX = CROP_MM / OUT_SIZE
FWHM = 2.3548
REL_FIT_LEVEL = 0.30
MIN_PEAK_NORM = 0.05     # images are normalized to [0,1] (not 0-255 like the native fit)
MIN_REGION_PX = 4        # lower-res crop; native used 6px at 0.056mm/px (~2x finer)
R2_REFIT = 0.85


def _gauss_bg(x, A, mu, s, B):
    return B + A * np.exp(-((x - mu) ** 2) / (2 * s ** 2))


def fit_row(prof):
    """Same log-parabola-fit-first, scipy-refit-fallback method as
    03b_batch_fit.py's fit_frame, adapted for a single dense 128px row
    (no window_mask -- the crop is already tightly windowed)."""
    B = np.percentile(prof, 10)
    ip = np.maximum(prof - B, 0.0)
    k = np.convolve(ip, np.ones(3) / 3.0, mode="same")
    A0 = k.max()
    if A0 < MIN_PEAK_NORM:
        return np.nan, np.nan
    peak_x = int(np.argmax(k))
    above = ip >= REL_FIT_LEVEL * A0
    lo = peak_x
    while lo > 0 and above[lo - 1]:
        lo -= 1
    hi = peak_x
    while hi < above.size - 1 and above[hi + 1]:
        hi += 1
    xs = np.arange(lo, hi + 1)
    if xs.size < MIN_REGION_PX:
        return np.nan, np.nan
    valid = ip[xs] > 0
    xs = xs[valid]
    if xs.size < MIN_REGION_PX:
        return np.nan, np.nan
    y = np.log(ip[xs])
    c2, c1, c0 = np.polyfit(xs.astype(np.float64), y, 2)
    if c2 >= 0:
        return np.nan, np.nan
    sigma = np.sqrt(-1.0 / (2.0 * c2))
    log_amp = c0 - c1 * c1 / (4.0 * c2)
    if log_amp > 5.0:
        return np.nan, np.nan
    A, mu = np.exp(log_amp), -c1 / (2.0 * c2)

    xw = np.arange(prof.size)

    def r2_of(Ax, mux, sx, Bx):
        model = Bx + Ax * np.exp(-((xw - mux) ** 2) / (2 * sx ** 2))
        resid = prof - model
        ss_tot = ((prof - prof.mean()) ** 2).sum()
        return 1.0 - (resid ** 2).sum() / ss_tot if ss_tot > 0 else np.nan

    r2 = r2_of(A, mu, sigma, B)
    if r2 < R2_REFIT and curve_fit is not None:
        try:
            popt, _ = curve_fit(_gauss_bg, xw, prof, p0=[A, mu, max(sigma, 3.0), B], maxfev=800)
            A2, mu2, s2, B2 = popt
            s2 = abs(s2)
            r2b = r2_of(A2, mu2, s2, B2)
            if np.isfinite(r2b) and r2b > r2 and 0 < s2 < prof.size:
                sigma, r2 = s2, r2b
        except RuntimeError:
            pass
    if not (0 < sigma < prof.size):
        return np.nan, np.nan
    return sigma, r2


def fit_image_profile(img):
    """img: (128,128) array, row 0 = far field, row 127 = at nozzle (same
    orientation as the crop builder: top=z_max, bottom=nozzle)."""
    sigmas = np.full(OUT_SIZE, np.nan)
    r2s = np.full(OUT_SIZE, np.nan)
    for r in range(OUT_SIZE):
        s, r2 = fit_row(img[r].astype(np.float64))
        sigmas[r], r2s[r] = s, r2
    z_mm = CROP_MM * (OUT_SIZE - 0.5 - np.arange(OUT_SIZE)) / OUT_SIZE
    w_mm = FWHM * sigmas * EFF_PIX
    return z_mm, w_mm, r2s


def normalize_cond(raw, mean, std):
    return (raw - mean) / std
