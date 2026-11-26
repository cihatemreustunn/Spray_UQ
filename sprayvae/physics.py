"""Physics-informed loss terms for the conditional VAE.

WHAT THIS IS, AND WHAT IT DELIBERATELY IS NOT
=============================================
The canonical physics-informed move -- penalise the residual of a governing
PDE -- is not available here, and the reason is worth stating in the paper
rather than glossing. Shadowgraphy gives a line-of-sight projected intensity
field, not a resolved velocity or density field, and the governing system
(flashing multiphase ammonia spray with phase change) has no residual that can
be evaluated on a 128x128 grayscale image. So these are observational
constraints: known boundary behaviour, known monotonic trends, and measured
statistics. That is the standard family when the PDE is out of reach.

THE CALIBRATION TRAP THIS MODULE IS BUILT AROUND
================================================
The calibration analysis documents severe under-dispersion, and blames the
plume-weighted reconstruction MSE: it rewards low-variance, near-deterministic
output. The obvious physics loss -- penalise |W(generated) - W(expected)| per
sample -- is structurally the same kind of term, and would push the calibration
ratio back down from the 1.30 the sweep achieved toward the 0.47-0.6 cluster.

So the terms here are split by what they act on:

  MEAN-SHAPING (safe, applied to the k-sample ensemble mean or as one-sided
  hinges that are silent when satisfied):
      nozzle_floor_loss        W >= d, the jet cannot be narrower than the orifice
      monotone_spreading_loss  dW/dz >= 0, a jet does not un-spread

  DISPERSION-RESTORING (these deliberately INCREASE generated variance):
      fluctuation_matching_loss   generated width scatter should match the
                                  measured W'/W from Stage 1
      residual_head_loss          z must predict the frame's width residual,
                                  so the decoder has to map different z to
                                  different widths

Nothing here references the fitted width correlation. That is deliberate: the
paper's headline result is a three-way comparison (correlation / c-VAE /
physics-c-VAE), and putting the correlation into the loss would make the third
arm a partial distillation of the first, destroying the comparison. See
The validation results and the training-run history for the numbers that comparison rests on.

ROW / z CONVENTION
==================
Images follow the crop builder and 04_validate_gaussian: row 0 is the FAR
FIELD, row H-1 is AT THE NOZZLE, so z DECREASES with row index
(z_mm = CROP_MM * (H - 0.5 - row) / H). Every function here that needs a
z-ordered profile calls widths_by_z(), which flips to nozzle-first ordering so
that "increasing index" means "increasing z" and the sign of dW/dz is
unambiguous. Getting this backwards silently inverts the monotonicity
constraint, so it is centralised in one place.
"""
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .width import CROP_MM, EFF_PIX, FWHM, OUT_SIZE

# Guards. The Batch-3 retrain hit two production NaN crashes (gradient spike,
# and logvar overflowing exp()); every denominator and sqrt here is floored.
EPS = 1e-6


# --------------------------------------------------------------------------
# differentiable width
# --------------------------------------------------------------------------

def row_widths(img, baseline_q=0.10, eps=EPS):
    """Intensity-weighted second moment per row -- the differentiable analogue
    of width.fit_row's Gaussian sigma.

    fit_row cannot be a loss: there is no gradient through np.polyfit, through
    the scipy curve_fit refit, or through its np.nan rejection branches. This
    is the smooth substitute -- for a profile that really is Gaussian on a flat
    baseline, the second moment IS sigma, which is the same assumption the
    whole width pipeline already rests on.

    Parameters
    ----------
    img : (B, 1, H, W) or (B, H, W) tensor in [0, 1]
    baseline_q : per-row quantile subtracted as the fog/background level --
        0.10 matches fit_row's `B = np.percentile(prof, 10)`.

    Returns
    -------
    sigma_px : (B, H) tensor, Gaussian-equivalent half-width in pixels
    mass : (B, H) tensor, baseline-subtracted row integral. Rows with almost no
        signal have near-zero mass; use it to WEIGHT rows rather than masking
        them, so the loss stays differentiable everywhere.

    Accuracy: on analytic Gaussians this agrees with width.fit_row -- the numpy
    fit behind every reported MAE -- to better than 0.1% across sigma = 3 to
    12 px, so the training-time width and the reported width are the same
    quantity measured two ways. That is a stronger claim than either alone and
    is worth stating in the paper. On real frames, sensor noise surviving the
    baseline subtraction adds a small positive bias; it cancels in every term
    here, because prediction and target are always both measured with THIS
    estimator and never mixed with fit_row's. tests/test_physics.py pins both
    the analytic accuracy and the agreement.
    """
    if img.dim() == 4:
        img = img.squeeze(1)
    p = img - torch.quantile(img, baseline_q, dim=-1, keepdim=True)
    # relu, NOT softplus. The first version of this used softplus(p*s)/s as a
    # "smooth max(p, 0)" and was wrong by 232% on an analytic Gaussian, because
    # softplus(0) = ln 2: every background pixel picked up a constant positive
    # floor, and 120-odd columns of that floor at large |x - mu| swamped the
    # second moment. relu is exactly zero on background, and on a clean
    # Gaussian it recovers sigma to the last digit.
    p = F.relu(p)

    mass = p.sum(-1)                                  # (B, H)
    x = torch.arange(p.shape[-1], device=p.device, dtype=p.dtype)
    mu = (p * x).sum(-1) / (mass + eps)
    var = (p * (x - mu.unsqueeze(-1)) ** 2).sum(-1) / (mass + eps)
    return torch.sqrt(var + eps), mass


def widths_by_z(img, **kw):
    """Width profile ordered NOZZLE FIRST, i.e. by increasing z.

    Returns
    -------
    w_mm : (B, H) width in mm, index 0 = nearest the nozzle
    mass : (B, H) matching row masses, same ordering
    z_mm : (H,) the z axis those widths sit on, increasing

    Converts to physical width with the same constants 04_validate_gaussian
    uses (W = FWHM * sigma * EFF_PIX), so a number from here is directly
    comparable to a number from the validation pipeline.
    """
    sigma_px, mass = row_widths(img, **kw)
    w_mm = FWHM * sigma_px * EFF_PIX
    z_mm = CROP_MM * (torch.arange(w_mm.shape[-1], device=w_mm.device,
                                    dtype=w_mm.dtype) + 0.5) / OUT_SIZE
    return w_mm.flip(-1), mass.flip(-1), z_mm


# --------------------------------------------------------------------------
# mean-shaping constraints (one-sided: silent when satisfied)
# --------------------------------------------------------------------------

def nozzle_floor_loss(img, d_mm, z_min_mm=0.5, z_max_mm=2.0, **kw):
    """Near the nozzle the plume cannot be narrower than the orifice: W >= d.

    Deliberately an INEQUALITY, not `W(z->0) = d`. Equality would be wrong
    twice over: a flashing spray expands essentially at the orifice, so its
    width genuinely exceeds d almost immediately, and the first rows of the
    crop are the least trustworthy part of the image (which is why the
    correlation fits start at z >= 0.5 mm). A floor encodes what is actually
    certain -- the jet cannot be thinner than the hole it came out of -- and
    says nothing about how much wider it should be.

    Being one-sided also makes it dispersion-neutral: once satisfied it
    contributes exactly zero gradient, so it cannot quietly pull samples toward
    a common width the way an equality penalty would.

    d_mm : (B,) nozzle diameter per sample, in mm (NOT ln d).
    """
    w_mm, mass, z_mm = widths_by_z(img, **kw)
    band = (z_mm >= z_min_mm) & (z_mm <= z_max_mm)
    if not bool(band.any()):
        return img.sum() * 0.0
    w_band = w_mm[:, band]
    weight = mass[:, band]
    violation = F.relu(d_mm.unsqueeze(-1) - w_band)      # >0 only when too narrow
    return (violation * weight).sum() / (weight.sum() + EPS)


def monotone_spreading_loss(img, z_min_mm=0.5, **kw):
    """A jet does not un-spread: dW/dz >= 0 over the measured window.

    Hinge on the negative part of the forward difference only, so a profile
    that already widens monotonically contributes nothing. Row-mass weighted,
    so noise in near-empty rows (the thin non-flashing jets, especially) does
    not dominate.
    """
    w_mm, mass, z_mm = widths_by_z(img, **kw)
    keep = z_mm >= z_min_mm
    w_mm, mass = w_mm[:, keep], mass[:, keep]
    dw = w_mm[:, 1:] - w_mm[:, :-1]
    pair_weight = torch.minimum(mass[:, 1:], mass[:, :-1])
    return (F.relu(-dw) * pair_weight).sum() / (pair_weight.sum() + EPS)


# --------------------------------------------------------------------------
# dispersion-restoring terms
# --------------------------------------------------------------------------

class WidthResidualHead(nn.Module):
    """Predicts the per-frame width RESIDUAL from (z, c).

    Why the residual and not the width itself
    -----------------------------------------
    Width is very nearly determined by the conditions alone -- that is exactly
    what the fitted correlation demonstrates, at LOEO R^2 ~ 0.93 from
    (z/d, Ja, Oh). A head trained to predict absolute width from (z, c) would
    therefore learn to ignore z entirely, because c is sufficient. The loss
    would fall, the head would look like it worked, and the latent would have
    learned nothing: a silent no-op that reports as success.

    Predicting `W_frame - W_mean(c)` removes c's advantage by construction. The
    target has zero mean given the condition, so only z can explain it.

    That residual is not noise. Stage 1 measured it directly as the fluctuation
    intensity W'/W, which LOEO-regresses at R^2 = 0.328 from the conditions --
    conditions explain about a third, and the remaining two thirds are real,
    unexplained frame-to-frame variation. That remainder is what z should be
    carrying, instead of the inter-experiment brightness/exposure artifact it
    currently correlates with at ~0.47.

    c is still an input so the head can scale the residual by regime -- a wide
    flashing cone and a thin non-flashing jet do not fluctuate by the same
    number of millimetres -- it just cannot use c to solve the task outright.
    """

    def __init__(self, latent_dim, n_scalars=3, hidden=64, n_rows=None):
        super().__init__()
        self.n_rows = n_rows          # None -> one scalar (mean residual)
        out_dim = 1 if n_rows is None else n_rows
        self.net = nn.Sequential(
            nn.Linear(latent_dim + n_scalars, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, z, cond):
        out = self.net(torch.cat([z, cond], dim=1))
        return out.squeeze(-1) if self.n_rows is None else out


def _masked_mean_width(img, z_min_mm=0.5, **kw):
    """Mass-weighted mean width over the trustworthy part of the window."""
    w_mm, mass, z_mm = widths_by_z(img, **kw)
    keep = z_mm >= z_min_mm
    w, m = w_mm[:, keep], mass[:, keep]
    return (w * m).sum(-1) / (m.sum(-1) + EPS)


def residual_head_loss(head, z, cond, real_img, cond_mean_width, **kw):
    """Train the head to predict the real frame's width residual from (z, c).

    cond_mean_width : (B,) the mean width of THIS frame's experiment, measured
        with row_widths -- see experiment_mean_widths(). Measuring target and
        prediction with the same estimator matters: row_widths carries a small
        systematic offset relative to the Gaussian fit, and using it on both
        sides cancels that offset instead of baking it into the target.

    Note this trains the head on the REAL frame's residual, given the z the
    encoder produced for it. It is the consistency term below that then forces
    the decoder to honour what the head believes.
    """
    target = _masked_mean_width(real_img, **kw) - cond_mean_width
    return F.mse_loss(head(z, cond), target)


def head_consistency_loss(head, z, cond, generated_img, cond_mean_width, **kw):
    """Tie the head's belief to the image the decoder actually produced.

    Without this the head is a free-floating side task: it can predict a
    residual that nothing in the generated image reflects, organising the latent
    on paper while the decoder ignores it. Requiring
    width(decode(z, c)) == W_mean(c) + head(z, c) closes the loop, and is the
    mechanism by which z-variation becomes width-variation in the output --
    which is what makes this term dispersion-RESTORING rather than
    dispersion-suppressing.
    """
    predicted = cond_mean_width + head(z, cond).detach()
    return F.mse_loss(_masked_mean_width(generated_img, **kw), predicted)


def fluctuation_matching_loss(sample_widths, target_std_mm, **_kw):
    """Match generated width scatter to the measured frame-to-frame scatter.

    sample_widths : (n_cond, k) mean widths of k samples drawn at each of
        n_cond conditions, from row_widths.
    target_std_mm : (n_cond,) measured width std for those conditions -- from
        Stage 1's fluctuation intensity, target_std = fluct * W_mean.

    The only term here that acts directly on the spread, and the one aimed
    squarely at the calibration analysis. Everything else in this file either shapes
    the mean or is silent when satisfied; this one is unhappy when the model is
    too CONFIDENT, so it pushes the calibration ratio up rather than down.

    Compared in log space so a factor-of-two under-dispersion costs the same
    whether the spray is a 0.2 mm jet or a 5 mm cone.
    """
    gen_std = sample_widths.std(dim=-1, unbiased=False)
    return F.mse_loss(torch.log(gen_std + EPS), torch.log(target_std_mm + EPS))


# --------------------------------------------------------------------------
# configuration and scheduling
# --------------------------------------------------------------------------

@dataclass
class PhysicsConfig:
    """Weights and schedule for the physics terms.

    All weights default to 0.0: importing this module, or passing a default
    config, reproduces the existing two-term loss exactly. Every term is
    opt-in, so the 108-trial sweep's winning configuration remains the
    behaviour you get unless you deliberately ask for more.
    """
    w_nozzle_floor: float = 0.0
    w_monotone: float = 0.0
    w_residual_head: float = 0.0
    w_consistency: float = 0.0
    w_fluctuation: float = 0.0

    warmup_epochs: int = 15      # matches the existing beta warm-up
    z_min_mm: float = 0.5        # same near-nozzle cut the correlation fits use
    z_max_mm_nozzle: float = 2.0
    baseline_q: float = 0.10     # matches fit_row's 10th-percentile fog level
    fluctuation_k: int = 8       # samples per condition for the spread estimate
    fluctuation_n_cond: int = 4  # conditions per step; the whole batch would cost
                                 # batch_size * k extra decodes per step

    _kw: dict = field(default_factory=dict, repr=False)

    def any_active(self):
        return any(w > 0 for w in (self.w_nozzle_floor, self.w_monotone,
                                    self.w_residual_head, self.w_consistency,
                                    self.w_fluctuation))

    def width_kwargs(self):
        return dict(baseline_q=self.baseline_q)


def physics_ramp(epoch, warmup_epochs):
    """Linear 0 -> 1 over warmup_epochs, same shape as the beta schedule.

    An untrained decoder outputs noise, and a width constraint applied to noise
    is a large, meaningless gradient -- the same failure mode as the logvar
    overflow that produced train_kl = 1.26e15 at epoch 0 before the clamp.
    Ramping means the physics terms only start to bite once the reconstruction
    is producing something plume-shaped enough for a width to mean anything.
    """
    if warmup_epochs <= 0:
        return 1.0
    return min(1.0, max(0.0, epoch / warmup_epochs))


def physics_losses(cfg, epoch, *, generated_img=None, real_img=None, d_mm=None,
                    head=None, z=None, cond=None, cond_mean_width=None,
                    sample_widths=None, target_std_mm=None):
    """Evaluate every ACTIVE term and return them individually.

    Returns (total, terms) where `terms` maps name -> float. Log every entry
    separately to MLflow rather than only the total: the training-run history's
    gotcha -- a production run that silently trained in the wrong mode and was
    caught only by eye in a gallery figure -- is exactly what per-term metrics
    catch automatically. A physics term that is silently zero for 80 epochs
    looks identical to one that is working, unless you log it.

    Every argument is optional; a term is skipped when its weight is zero or
    its inputs were not supplied, so callers can enable terms one at a time.
    """
    kw = cfg.width_kwargs()
    scale = physics_ramp(epoch, cfg.warmup_epochs)
    terms, total = {}, None

    def add(name, weight, value):
        """Always REPORT the raw term; only ADD it once the ramp is open.

        Reporting before it bites is what makes a silently-zero physics term
        visible in MLflow from epoch 0. Skipping the addition (rather than
        multiplying by a zero scale) keeps warm-up an exact no-op: 0 * inf is
        nan, and a term evaluated on an untrained decoder's noise is exactly
        where a non-finite value would come from.
        """
        nonlocal total
        terms[name] = float(value.detach())
        if scale == 0.0:
            return
        contribution = weight * scale * value
        total = contribution if total is None else total + contribution

    if cfg.w_nozzle_floor > 0 and generated_img is not None and d_mm is not None:
        add("phys_nozzle_floor", cfg.w_nozzle_floor,
            nozzle_floor_loss(generated_img, d_mm, cfg.z_min_mm,
                               cfg.z_max_mm_nozzle, **kw))

    if cfg.w_monotone > 0 and generated_img is not None:
        add("phys_monotone", cfg.w_monotone,
            monotone_spreading_loss(generated_img, cfg.z_min_mm, **kw))

    if cfg.w_residual_head > 0 and head is not None and real_img is not None:
        add("phys_residual_head", cfg.w_residual_head,
            residual_head_loss(head, z, cond, real_img, cond_mean_width,
                                z_min_mm=cfg.z_min_mm, **kw))

    if cfg.w_consistency > 0 and head is not None and generated_img is not None:
        add("phys_consistency", cfg.w_consistency,
            head_consistency_loss(head, z, cond, generated_img, cond_mean_width,
                                   z_min_mm=cfg.z_min_mm, **kw))

    if cfg.w_fluctuation > 0 and sample_widths is not None:
        add("phys_fluctuation", cfg.w_fluctuation,
            fluctuation_matching_loss(sample_widths, target_std_mm))

    if total is None:
        # nothing active -- return a real zero tensor tied to the graph so the
        # caller can add it unconditionally without a None check
        anchor = generated_img if generated_img is not None else real_img
        total = anchor.sum() * 0.0 if anchor is not None else torch.zeros(())
    return total, terms


# --------------------------------------------------------------------------
# precomputation helper
# --------------------------------------------------------------------------

@torch.no_grad()
def experiment_mean_widths(frames_by_exp, device="cpu", batch=64, **kw):
    """Per-experiment mean and std of frame width, measured with row_widths.

    frames_by_exp : {(batch, exp): uint8/float array (n_frames, H, W)}

    Returns {(batch, exp): (mean_width_mm, std_width_mm)}.

    `mean` supplies cond_mean_width for the residual target; `std` supplies
    target_std_mm for fluctuation matching -- the same quantity Stage 1 reports
    as fluct * W_mean, but measured here with the estimator the loss uses, so
    prediction and target share their systematic bias instead of fighting it.
    """
    out = {}
    for key, frames in frames_by_exp.items():
        widths = []
        for i in range(0, len(frames), batch):
            chunk = torch.as_tensor(frames[i:i + batch], dtype=torch.float32,
                                     device=device)
            if chunk.max() > 1.5:                     # uint8 frames
                chunk = chunk / 255.0
            widths.append(_masked_mean_width(chunk.unsqueeze(1), **kw))
        w = torch.cat(widths)
        out[key] = (float(w.mean()), float(w.std(unbiased=False)))
    return out
