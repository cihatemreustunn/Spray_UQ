"""Loss assembly for the training step, with and without the physics terms.

Written BEFORE the implementation. The contract these pin down:

  1. With physics off (the default), the loss is bit-identical to today's
     recon + beta*KL. The 108-trial sweep's winning configuration must remain
     exactly what you get unless physics is explicitly asked for.
  2. When on, every term is reported separately, so a silently-zero physics
     term is visible in MLflow instead of hiding inside a total.
  3. The head trains only when its term is active, and never leaks gradient
     into the model when it is off.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sprayvae import physics as ph          # noqa: E402
from sprayvae.losses import vae_losses      # noqa: E402
from sprayvae.model import CVAEEmbed        # noqa: E402


LATENT, EMBED, B = 5, 32, 4


@pytest.fixture
def batch():
    torch.manual_seed(0)
    model = CVAEEmbed(LATENT, embed_dim=EMBED)
    model.eval()
    im = torch.rand(B, 1, 128, 128)
    cond = torch.randn(B, 3)
    aux = torch.stack([
        torch.full((B,), 2.0),      # cond_mean_width mm
        torch.full((B,), 0.3),      # cond_std_width mm
        torch.tensor([0.2, 0.3, 0.4, 0.2]),   # d_mm
    ], dim=1)
    return model, im, cond, aux


LOSS_KW = dict(beta=3e-3, free_bits=0.02, width_weight=3.0,
               free_bits_mode="per_dim", ssim_weight=0.0)


def test_physics_off_is_bit_identical_to_the_current_two_term_loss(batch):
    from sprayvae.training import batch_losses
    model, im, cond, aux = batch

    torch.manual_seed(7)
    out = batch_losses(model, im, cond, epoch=99, **LOSS_KW)

    torch.manual_seed(7)
    xh, mu, logvar = model(im, cond)
    recon, kl = vae_losses(xh, im, mu, logvar, LOSS_KW["free_bits"],
                            LOSS_KW["width_weight"], LOSS_KW["free_bits_mode"],
                            LOSS_KW["ssim_weight"])
    expected = recon + LOSS_KW["beta"] * kl

    assert out["recon"] == float(recon.detach())
    assert out["kl"] == float(kl.detach())
    assert float(out["total"].detach()) == float(expected.detach()), \
        "physics-off must not perturb the loss"


def test_default_physics_config_is_indistinguishable_from_none(batch):
    from sprayvae.training import batch_losses
    model, im, cond, aux = batch
    torch.manual_seed(7)
    a = batch_losses(model, im, cond, epoch=99, **LOSS_KW)
    torch.manual_seed(7)
    b = batch_losses(model, im, cond, epoch=99, physics_cfg=ph.PhysicsConfig(), **LOSS_KW)
    assert float(a["total"].detach()) == float(b["total"].detach())


def test_no_physics_keys_reported_when_inactive(batch):
    from sprayvae.training import batch_losses
    model, im, cond, aux = batch
    out = batch_losses(model, im, cond, epoch=99, **LOSS_KW)
    assert not [k for k in out if k.startswith("phys_")]


def test_active_terms_are_reported_individually(batch):
    from sprayvae.training import batch_losses
    model, im, cond, aux = batch
    cfg = ph.PhysicsConfig(w_nozzle_floor=1.0, w_monotone=1.0, warmup_epochs=0)
    out = batch_losses(model, im, cond, epoch=99, physics_cfg=cfg, aux=aux, **LOSS_KW)
    assert {"phys_nozzle_floor", "phys_monotone"} <= set(out)
    assert all(np.isfinite(out[k]) for k in out if k.startswith("phys_"))


def test_physics_is_silent_during_warmup(batch):
    """An untrained decoder outputs noise; a width constraint on noise is a
    large meaningless gradient. At epoch 0 the contribution must be exactly
    zero while recon/kl are untouched."""
    from sprayvae.training import batch_losses
    model, im, cond, aux = batch
    cfg = ph.PhysicsConfig(w_monotone=10.0, warmup_epochs=15)
    torch.manual_seed(7)
    early = batch_losses(model, im, cond, epoch=0, physics_cfg=cfg, aux=aux, **LOSS_KW)
    torch.manual_seed(7)
    off = batch_losses(model, im, cond, epoch=0, **LOSS_KW)
    assert float(early["total"].detach()) == float(off["total"].detach())
    assert early["phys_monotone"] > 0, "the raw term should still be REPORTED at epoch 0"


def test_enabled_physics_changes_the_total(batch):
    from sprayvae.training import batch_losses
    model, im, cond, aux = batch
    cfg = ph.PhysicsConfig(w_monotone=1.0, warmup_epochs=0)
    torch.manual_seed(7)
    on = batch_losses(model, im, cond, epoch=99, physics_cfg=cfg, aux=aux, **LOSS_KW)
    torch.manual_seed(7)
    off = batch_losses(model, im, cond, epoch=99, **LOSS_KW)
    assert float(on["total"].detach()) > float(off["total"].detach())


def test_head_gets_gradient_only_when_its_term_is_active(batch):
    from sprayvae.training import batch_losses
    model, im, cond, aux = batch
    head = ph.WidthResidualHead(LATENT)

    out = batch_losses(model, im, cond, epoch=99, head=head, aux=aux,
                        physics_cfg=ph.PhysicsConfig(w_monotone=1.0, warmup_epochs=0),
                        **LOSS_KW)
    out["total"].backward()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in head.parameters()), \
        "the head must stay untouched when no head term is active"

    head.zero_grad(set_to_none=True)
    out = batch_losses(model, im, cond, epoch=99, head=head, aux=aux,
                        physics_cfg=ph.PhysicsConfig(w_residual_head=1.0, warmup_epochs=0),
                        **LOSS_KW)
    out["total"].backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in head.parameters())


def test_backward_is_finite_with_every_term_on(batch):
    from sprayvae.training import batch_losses
    model, im, cond, aux = batch
    head = ph.WidthResidualHead(LATENT)
    cfg = ph.PhysicsConfig(w_nozzle_floor=1.0, w_monotone=1.0, w_residual_head=1.0,
                            w_consistency=1.0, warmup_epochs=0)
    out = batch_losses(model, im, cond, epoch=99, physics_cfg=cfg, head=head,
                        aux=aux, **LOSS_KW)
    out["total"].backward()
    for p in model.parameters():
        assert p.grad is None or torch.isfinite(p.grad).all()
    for p in head.parameters():
        assert p.grad is None or torch.isfinite(p.grad).all()


def test_missing_aux_raises_rather_than_silently_skipping(batch):
    """A physics term whose inputs were never wired through must fail loudly.
    Silently skipping is how you train for 80 epochs and discover afterwards
    that the physics was never on -- the same class as the training-run history
    NO_HOLDOUT gotcha."""
    from sprayvae.training import batch_losses
    model, im, cond, _aux = batch
    cfg = ph.PhysicsConfig(w_nozzle_floor=1.0, warmup_epochs=0)
    with pytest.raises(ValueError, match="aux"):
        batch_losses(model, im, cond, epoch=99, physics_cfg=cfg, **LOSS_KW)


def test_residual_head_term_requires_a_head(batch):
    from sprayvae.training import batch_losses
    model, im, cond, aux = batch
    cfg = ph.PhysicsConfig(w_residual_head=1.0, warmup_epochs=0)
    with pytest.raises(ValueError, match="head"):
        batch_losses(model, im, cond, epoch=99, physics_cfg=cfg, aux=aux, **LOSS_KW)


# ------------------------------------------------- fluctuation-matching term

def test_fluctuation_term_activates_and_reports(batch):
    from sprayvae.training import batch_losses
    model, im, cond, aux = batch
    cfg = ph.PhysicsConfig(w_fluctuation=1.0, warmup_epochs=0,
                            fluctuation_k=4, fluctuation_n_cond=2)
    out = batch_losses(model, im, cond, epoch=99, physics_cfg=cfg, aux=aux, **LOSS_KW)
    assert "phys_fluctuation" in out and np.isfinite(out["phys_fluctuation"])


def test_fluctuation_term_needs_no_head(batch):
    """It acts on the decoder's own spread, so it must not demand a head."""
    from sprayvae.training import batch_losses
    model, im, cond, aux = batch
    cfg = ph.PhysicsConfig(w_fluctuation=1.0, warmup_epochs=0,
                            fluctuation_k=4, fluctuation_n_cond=2)
    batch_losses(model, im, cond, epoch=99, physics_cfg=cfg, aux=aux, **LOSS_KW)


def test_fluctuation_term_backpropagates_into_the_decoder(batch):
    """This is the one term meant to RAISE dispersion, so it has to reach the
    decoder weights -- if it only touched the encoder it could not widen the
    spread of samples drawn from the prior."""
    from sprayvae.training import batch_losses
    model, im, cond, aux = batch
    cfg = ph.PhysicsConfig(w_fluctuation=1.0, warmup_epochs=0,
                            fluctuation_k=4, fluctuation_n_cond=2)
    out = batch_losses(model, im, cond, epoch=99, physics_cfg=cfg, aux=aux, **LOSS_KW)
    out["total"].backward()
    dec = model.dec_conv[0].weight
    assert dec.grad is not None and torch.isfinite(dec.grad).all()
    assert float(dec.grad.abs().sum()) > 0
