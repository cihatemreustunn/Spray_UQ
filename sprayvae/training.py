"""Assembly of the per-batch training loss.

Extracted from 02_train_conditional_vae_embed.py's inner loop so that the loss
-- the part where a physics term can silently do nothing, or quietly change the
reported numbers -- is importable and unit-testable without running a
training job, a GPU, or the real dataset.

The contract, pinned by tests/test_training_integration.py:

  * With physics off (the default), the returned total is BIT-IDENTICAL to
    recon + beta*KL, including identical RNG consumption. The 108-trial sweep's
    winning configuration stays exactly what you get unless physics is asked
    for explicitly.
  * Every active term is returned under its own key, so a term that is
    silently zero shows up in MLflow instead of hiding inside a total.
  * A term whose inputs were never wired through raises, rather than skipping.
    Silently skipping is how you train for 80 epochs and find out afterwards
    that the physics was never on -- the same class of failure as the
    NO_HOLDOUT gotcha in the training-run history.
"""
import torch

from . import physics as ph
from .losses import vae_losses

# aux column layout, as produced by SprayFramesEmbed(physics_stats=...)
AUX_MEAN_W, AUX_STD_W, AUX_D_MM = 0, 1, 2


def _needs(cfg):
    """Which extra inputs the active terms require."""
    needs_aux = any((cfg.w_nozzle_floor, cfg.w_residual_head,
                     cfg.w_consistency, cfg.w_fluctuation))
    needs_head = any((cfg.w_residual_head, cfg.w_consistency))
    return needs_aux, needs_head


def batch_losses(model, im, cond, *, epoch, beta, free_bits, width_weight=3.0,
                  free_bits_mode="per_dim", ssim_weight=0.0,
                  physics_cfg=None, head=None, aux=None):
    """One training step's losses.

    Returns a dict with tensor `total` (call .backward() on it), float `recon`
    and `kl`, and one float per active physics term under a `phys_` prefix.
    """
    # Replicates CVAEEmbed.forward() step by step rather than calling it, so
    # that z is available for the head while the RNG is consumed in exactly the
    # same order -- otherwise "physics off" would not be bit-identical.
    mu, logvar = model.encode(im, cond)
    z = model.reparameterize(mu, logvar)
    xh = model.decode(z, cond)

    recon, kl = vae_losses(xh, im, mu, logvar, free_bits, width_weight,
                            free_bits_mode, ssim_weight)
    total = recon + beta * kl
    out = {"recon": float(recon.detach()), "kl": float(kl.detach())}

    cfg = physics_cfg
    if cfg is None or not cfg.any_active():
        out["total"] = total
        return out

    needs_aux, needs_head = _needs(cfg)
    if needs_aux and aux is None:
        raise ValueError(
            "physics terms are enabled that need per-sample statistics, but no `aux` "
            "was supplied. Build the dataset with SprayFramesEmbed(..., "
            "physics_stats=compute_physics_stats(...)) so each batch carries "
            "[mean_width_mm, std_width_mm, d_mm].")
    if needs_head and head is None:
        raise ValueError(
            "w_residual_head/w_consistency are enabled but no `head` was supplied. "
            "Construct a physics.WidthResidualHead(latent_dim) and add its parameters "
            "to the optimizer, or those terms would train nothing.")

    cond_mean_width = aux[:, AUX_MEAN_W] if aux is not None else None
    d_mm = aux[:, AUX_D_MM] if aux is not None else None

    sample_widths = target_std = None
    if cfg.w_fluctuation > 0:
        sample_widths, target_std = _sample_width_spread(model, cond, aux, cfg)

    phys_total, terms = ph.physics_losses(
        cfg, epoch,
        generated_img=xh, real_img=im, d_mm=d_mm,
        head=head, z=z, cond=cond, cond_mean_width=cond_mean_width,
        sample_widths=sample_widths, target_std_mm=target_std,
    )
    out.update(terms)
    out["total"] = total + phys_total
    return out


def _sample_width_spread(model, cond, aux, cfg):
    """Widths of k prior samples at each of a few conditions from this batch.

    The fluctuation term needs a SPREAD, which a single sample per condition
    cannot provide, so this costs k extra decodes per condition. Capped at
    cfg.fluctuation_n_cond conditions per step rather than the whole batch --
    with batch_size 64 and k 8, doing every sample would be 512 extra decodes a
    step, several times the cost of the step itself.
    """
    n = min(cfg.fluctuation_n_cond, cond.shape[0])
    idx = torch.randperm(cond.shape[0], device=cond.device)[:n]
    c = cond[idx]                                        # (n, 3)
    k = cfg.fluctuation_k
    c_rep = c.repeat_interleave(k, dim=0)                 # (n*k, 3)
    z = torch.randn(n * k, model.latent_dim, device=cond.device, dtype=cond.dtype)
    gen = model.decode(z, c_rep)
    widths = ph._masked_mean_width(gen, z_min_mm=cfg.z_min_mm, **cfg.width_kwargs())
    return widths.view(n, k), aux[idx, AUX_STD_W]
