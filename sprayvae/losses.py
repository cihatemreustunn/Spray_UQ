"""
CVAE loss functions -- extracted from 02_train_conditional_vae_embed.py
during the Models/ repo restructuring so they're importable and unit
testable in isolation (pure torch tensor math, no dataset/checkpoint I/O).
"""
import torch
import torch.nn.functional as F

_SSIM_WINDOW_CACHE = {}


def _ssim_window(window_size, sigma, device, dtype):
    key = (window_size, sigma, device, dtype)
    if key not in _SSIM_WINDOW_CACHE:
        coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = (g / g.sum()).unsqueeze(0)
        window = (g.t() @ g).unsqueeze(0).unsqueeze(0)  # (1,1,ws,ws)
        _SSIM_WINDOW_CACHE[key] = window
    return _SSIM_WINDOW_CACHE[key]


def ssim_map(x, y, window_size=11, sigma=1.5):
    """Standard single-channel SSIM (Wang et al. 2004), computed with an
    11x11 Gaussian window via depthwise conv2d -- fully differentiable, no
    extra dependency. x, y: (B,1,H,W) in [0,1]. Returns the per-pixel SSIM
    map (B,1,H,W); caller reduces (mean) to get a scalar-per-sample term.
    Unweighted (whole image) for a first pass -- NOT plume-masked like the
    MSE term, deliberately, to see if structural similarity alone helps
    before compounding it with the width_weight design that's already
    implicated in the calibration problem."""
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    window = _ssim_window(window_size, sigma, x.device, x.dtype)
    pad = window_size // 2
    mu_x = F.conv2d(x, window, padding=pad)
    mu_y = F.conv2d(y, window, padding=pad)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sigma_x2 = F.conv2d(x * x, window, padding=pad) - mu_x2
    sigma_y2 = F.conv2d(y * y, window, padding=pad) - mu_y2
    sigma_xy = F.conv2d(x * y, window, padding=pad) - mu_xy
    return ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / \
           ((mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2))


def vae_losses(xh, im, mu, logvar, free_bits, width_weight=3.0, free_bits_mode="per_dim", ssim_weight=0.0):
    """width_weight upweights bright (plume/jet) pixels using the REAL image
    itself as the mask -- generalizes to both flashing cones and thin
    non-flashing jets without needing any correlation/template.

    free_bits_mode: "per_dim" (original) clamps EACH dimension's KL to
    >=free_bits independently. This has a known failure mode: once a
    dimension's true KL drops below the floor, clamp() makes the loss
    constant in that region, so the KL term contributes exactly zero
    gradient there -- only the reconstruction term keeps pushing, with
    nothing pushing back, and logvar is free to keep shrinking toward
    -inf (near-deterministic encoding) with no penalty. This is the most
    likely mechanism behind the severe calibration under-dispersion found
    in step 11 (generated std only 4-29% of real frame-to-frame std).
    "sum" instead clamps the TOTAL KL across dimensions to
    >=free_bits*latent_dim -- still protects against full collapse, but
    keeps a live gradient on every dimension as long as the aggregate is
    under budget, closing that loophole.

    ssim_weight: adds ssim_weight*(1-SSIM(xh,im)) to the plume-weighted MSE
    recon term (see ssim_map docstring). Default 0.0 reproduces the exact
    prior behavior -- only active if explicitly set."""
    weight = 1.0 + width_weight * im
    sq_err = (xh - im) ** 2 * weight
    recon = sq_err.mean(dim=[1, 2, 3])
    if ssim_weight > 0:
        smap = ssim_map(xh, im)
        recon = recon + ssim_weight * (1.0 - smap).mean(dim=[1, 2, 3])
    kl_per_dim_raw = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    if free_bits_mode == "sum":
        kl_total = kl_per_dim_raw.sum(dim=1)
        kl = torch.clamp(kl_total, min=free_bits * mu.shape[1])
    else:
        kl_per_dim = torch.clamp(kl_per_dim_raw, min=free_bits)
        kl = kl_per_dim.sum(dim=1)
    return recon.mean(), kl.mean()
