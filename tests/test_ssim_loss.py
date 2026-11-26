"""
Unit tests for Models/cvae/losses.py -- ssim_map and vae_losses.

Requires torch (CPU is fine, no GPU/CUDA needed -- these are small tensors).
"""
import pytest

torch = pytest.importorskip("torch")

from sprayvae.losses import ssim_map, vae_losses  # noqa: E402


def test_ssim_identical_images_is_one():
    x = torch.rand(2, 1, 32, 32)
    smap = ssim_map(x, x)
    assert torch.allclose(smap, torch.ones_like(smap), atol=1e-5)


def test_ssim_decreases_with_noise():
    torch.manual_seed(0)
    x = torch.rand(2, 1, 32, 32)
    y_small_noise = torch.clamp(x + 0.01 * torch.randn_like(x), 0, 1)
    y_large_noise = torch.clamp(x + 0.3 * torch.randn_like(x), 0, 1)
    ssim_small = ssim_map(x, y_small_noise).mean()
    ssim_large = ssim_map(x, y_large_noise).mean()
    assert ssim_small > ssim_large


def test_ssim_output_shape():
    x = torch.rand(3, 1, 20, 24)
    y = torch.rand(3, 1, 20, 24)
    smap = ssim_map(x, y)
    assert smap.shape == x.shape


def test_vae_losses_ssim_weight_zero_matches_prior_behavior():
    """Docstring's explicit claim: ssim_weight=0.0 (the default) must
    reproduce the exact prior (pre-SSIM) recon loss -- plain plume-weighted
    MSE, nothing added."""
    torch.manual_seed(0)
    xh = torch.rand(4, 1, 16, 16)
    im = torch.rand(4, 1, 16, 16)
    mu = torch.zeros(4, 8)
    logvar = torch.zeros(4, 8)

    recon_no_ssim, kl_no_ssim = vae_losses(xh, im, mu, logvar, free_bits=0.02, ssim_weight=0.0)

    weight = 1.0 + 3.0 * im  # default width_weight=3.0
    expected_recon = ((xh - im) ** 2 * weight).mean(dim=[1, 2, 3]).mean()
    assert torch.allclose(recon_no_ssim, expected_recon, atol=1e-6)


def test_vae_losses_ssim_weight_positive_changes_recon():
    torch.manual_seed(0)
    xh = torch.rand(4, 1, 16, 16)
    im = torch.rand(4, 1, 16, 16)
    mu = torch.zeros(4, 8)
    logvar = torch.zeros(4, 8)

    recon_no_ssim, _ = vae_losses(xh, im, mu, logvar, free_bits=0.02, ssim_weight=0.0)
    recon_with_ssim, _ = vae_losses(xh, im, mu, logvar, free_bits=0.02, ssim_weight=0.1)
    assert not torch.allclose(recon_no_ssim, recon_with_ssim)


def test_vae_losses_free_bits_modes_both_nonnegative():
    torch.manual_seed(0)
    xh = torch.rand(4, 1, 16, 16)
    im = torch.rand(4, 1, 16, 16)
    mu = torch.randn(4, 8)
    logvar = torch.randn(4, 8)

    _, kl_per_dim = vae_losses(xh, im, mu, logvar, free_bits=0.02, free_bits_mode="per_dim")
    _, kl_sum = vae_losses(xh, im, mu, logvar, free_bits=0.02, free_bits_mode="sum")
    assert kl_per_dim >= 0
    assert kl_sum >= 0


def test_vae_losses_kl_floor_enforced_sum_mode():
    """'sum' mode clamps total KL to >= free_bits * latent_dim even if the
    raw KL is near zero (near-deterministic encoding) -- the whole point of
    free bits, and the fix for the 'per_dim' loophole described in the
    module docstring."""
    latent_dim = 8
    free_bits = 0.05
    mu = torch.zeros(1, latent_dim)
    logvar = torch.zeros(1, latent_dim)  # raw per-dim KL = 0 here
    xh = torch.rand(1, 1, 8, 8)
    im = torch.rand(1, 1, 8, 8)

    _, kl_sum = vae_losses(xh, im, mu, logvar, free_bits=free_bits, free_bits_mode="sum")
    assert kl_sum.item() == pytest.approx(free_bits * latent_dim, rel=1e-5)
