"""
Uncertainty calibration metrics -- extracted from 11_uncertainty_calibration.py
during the Models/ repo restructuring so the pure numpy math (no checkpoint
loading, no plotting, no MLflow) is importable and unit testable.

Two independent checks, both needed:
  ratio_gen_over_real : magnitude check. ~1.0 = well-calibrated, <1 =
    overconfident (generated frame-to-frame variability too small), >1 =
    inflated/underconfident.
  profile_corr : shape check, independent of the magnitude ratio above.
    Does the generated per-row uncertainty peak/decay where the real
    uncertainty does (e.g. high near the nozzle, decaying with z), or is the
    spatial pattern wrong even when the average magnitude lines up? A ratio
    near 1.0 with a near-zero or negative profile_corr means magnitude looks
    calibrated by coincidence, not because the model learned the right
    physical structure.
"""
import numpy as np


def calibration_metrics(real_std_map, gen_std_map, real_mean_map,
                         bright_thresh=0.08, z_max_mm=15.0):
    """Compute the magnitude ratio and shape correlation between real and
    generated per-pixel frame-to-frame standard deviation maps.

    Parameters
    ----------
    real_std_map, gen_std_map : 2D arrays (H, W) -- std across frames at
        each pixel, for the real held-out experiment and for k generated
        samples respectively (same H, W).
    real_mean_map : 2D array (H, W) -- mean intensity across real frames,
        used to build the spray-pixel mask (background is excluded).
    bright_thresh : normalized [0,1] intensity threshold; pixels at or
        below this are "background" and excluded from the mask. If fewer
        than 20 pixels pass, falls back to the brightest 10% of pixels
        (handles very thin non-flashing jets).
    z_max_mm : physical extent of the row axis (row 0 = deepest into the
        window, last row = z_max_mm from the nozzle), only used to build
        the returned z_mm axis for plotting -- doesn't affect the metrics.

    Returns a dict with: ratio_gen_over_real, profile_corr, real_std_mean,
    gen_std_mean, mask, z_real, z_gen, z_mm, n_spray_px.
    """
    mask = real_mean_map > bright_thresh
    if mask.sum() < 20:
        mask = real_mean_map > np.percentile(real_mean_map, 90)  # fallback for very thin jets

    real_std_mean = real_std_map[mask].mean()
    gen_std_mean = gen_std_map[mask].mean()
    ratio = gen_std_mean / real_std_mean if real_std_mean > 0 else np.nan

    n_rows = real_std_map.shape[0]
    z_real = np.array([real_std_map[row][mask[row]].mean() if mask[row].any() else np.nan
                        for row in range(n_rows)])
    z_gen = np.array([gen_std_map[row][mask[row]].mean() if mask[row].any() else np.nan
                       for row in range(n_rows)])
    z_mm = z_max_mm * (n_rows - 0.5 - np.arange(n_rows)) / n_rows

    valid = np.isfinite(z_real) & np.isfinite(z_gen)
    profile_corr = np.corrcoef(z_real[valid], z_gen[valid])[0, 1] if valid.sum() >= 5 else np.nan

    return dict(
        ratio_gen_over_real=ratio,
        profile_corr=profile_corr,
        real_std_mean=real_std_mean,
        gen_std_mean=gen_std_mean,
        mask=mask,
        z_real=z_real,
        z_gen=z_gen,
        z_mm=z_mm,
        n_spray_px=int(mask.sum()),
    )
