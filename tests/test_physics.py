"""Unit tests for the physics-informed loss terms.

Two jobs. First the ordinary one: each term does what its name says. Second,
and more important, the guard-the-guard job -- several of these terms have a
failure mode where they run, report a falling loss, and teach the model
nothing. Those get explicit tests, because a silently-inactive physics term is
indistinguishable from a working one in the training log.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="physics losses are torch")

from sprayvae import physics as ph          # noqa: E402
from sprayvae.width import EFF_PIX, FWHM, fit_row   # noqa: E402


def gaussian_image(sigma_px_by_row, amp=0.85, size=128, centre=None, batch=1):
    """Analytic plume: each row a Gaussian of prescribed sigma.

    sigma_px_by_row is indexed by ROW (row 0 = far field, row H-1 = nozzle),
    matching the crop convention.
    """
    centre = size // 2 if centre is None else centre
    rows = np.asarray(sigma_px_by_row, dtype=np.float64)[:, None]
    cols = np.arange(size)[None, :]
    img = amp * np.exp(-((cols - centre) ** 2) / (2 * rows ** 2))
    return torch.tensor(np.tile(img, (batch, 1, 1, 1)), dtype=torch.float32)


def spreading_plume(size=128, sigma_nozzle=3.0, slope=0.09, **kw):
    """Widens with z: narrow at the nozzle (row H-1), wide far field (row 0)."""
    sig = [sigma_nozzle + slope * (size - 1 - r) for r in range(size)]
    return gaussian_image(sig, size=size, **kw)


# ---------------------------------------------------------------- estimator

def test_row_widths_recovers_analytic_sigma():
    """The second moment must actually measure sigma, not merely be smooth."""
    true_sigma = np.full(128, 6.0)
    img = gaussian_image(true_sigma)
    sigma_px, mass = ph.row_widths(img)
    rel_err = float((sigma_px[0] - 6.0).abs().max() / 6.0)
    # exact, not approximate: relu + second moment IS sigma for a Gaussian.
    # The original softplus version failed this at 232% -- see row_widths().
    assert rel_err < 0.01, f"sigma off by {100 * rel_err:.1f}% on an exact Gaussian"
    assert torch.isfinite(sigma_px).all() and (mass > 0).all()


def test_row_widths_agrees_with_the_gaussian_fit_used_for_validation():
    """Anchor the differentiable estimator to fit_row, the numpy fit the
    validation pipeline and the reported MAE numbers are built on. They will not
    agree exactly -- fit_row fits the contiguous above-threshold region while
    this integrates the whole row -- but on clean Gaussians they agree to well
    under a percent, and a large disagreement would mean the training-time
    width and the reported width are different quantities."""
    sig = np.array([4.0, 6.0, 9.0, 12.0])
    img = gaussian_image(np.repeat(sig, 32))
    soft, _ = ph.row_widths(img)
    for row in (0, 40, 80, 120):
        fitted, _r2 = fit_row(img[0, 0, row].double().numpy())
        assert np.isfinite(fitted), "the reference fit failed on a clean Gaussian"
        rel = abs(float(soft[0, row]) - fitted) / fitted
        assert rel < 0.02, f"row {row}: soft {float(soft[0,row]):.2f} vs fit {fitted:.2f}"


def test_row_widths_is_differentiable():
    img = spreading_plume().requires_grad_(True)
    ph.row_widths(img)[0].mean().backward()
    assert img.grad is not None and torch.isfinite(img.grad).all()


def test_widths_by_z_is_nozzle_first():
    """Ordering is the one place a sign error silently inverts the physics."""
    w_mm, _mass, z_mm = ph.widths_by_z(spreading_plume())
    assert z_mm[0] < z_mm[-1], "z axis must increase with index"
    assert float(w_mm[0, 0]) < float(w_mm[0, -1]), (
        "a spreading plume must be NARROW at index 0 (nozzle) and WIDE at the "
        "end (far field) -- if this fails, monotone_spreading_loss is inverted"
    )


def test_width_is_reported_in_millimetres():
    img = gaussian_image(np.full(128, 5.0))
    w_mm, _, _ = ph.widths_by_z(img)
    assert abs(float(w_mm[0, 64]) - FWHM * 5.0 * EFF_PIX) < 0.15


# ------------------------------------------------------- one-sided hinges

def test_monotone_loss_silent_on_a_spreading_plume():
    assert float(ph.monotone_spreading_loss(spreading_plume())) < 1e-4


def test_monotone_loss_fires_on_a_narrowing_plume():
    shrinking = spreading_plume(slope=-0.06, sigma_nozzle=12.0)
    assert float(ph.monotone_spreading_loss(shrinking)) > 1e-3


def test_nozzle_floor_silent_when_wider_than_the_orifice():
    img = spreading_plume(sigma_nozzle=6.0)
    d = torch.tensor([0.2])
    assert float(ph.nozzle_floor_loss(img, d)) < 1e-6


def test_nozzle_floor_fires_when_narrower_than_the_orifice():
    img = spreading_plume(sigma_nozzle=1.2, slope=0.01)
    huge_d = torch.tensor([5.0])          # physically impossible: W < d
    assert float(ph.nozzle_floor_loss(img, huge_d)) > 0.1


def test_hinges_are_dispersion_neutral_once_satisfied():
    """A satisfied one-sided constraint must contribute exactly zero gradient,
    otherwise it quietly pulls samples toward a common width -- the mechanism
    behind the under-dispersion in the calibration analysis."""
    img = spreading_plume(sigma_nozzle=6.0).requires_grad_(True)
    ph.monotone_spreading_loss(img).backward()
    assert float(img.grad.abs().max()) < 1e-6


# ----------------------------------------------------- the residual head

def _train_head(z_train, cond_train, target_train, z_test, cond_test, target_test,
                 latent, steps=400, seed=1):
    """Fit a head and report HELD-OUT mse.

    Held out, not training, and that distinction is the whole point. A first
    version of this test measured training loss and "proved" that conditions
    alone explain the residual -- they do not; a 32-unit head simply memorised
    512 samples of a 3-dimensional condition vector. Training loss cannot tell
    memorisation from predictability, which is precisely the confusion that
    would let a useless auxiliary head look like a working physics term.
    """
    torch.manual_seed(seed)
    head = ph.WidthResidualHead(latent, hidden=32)
    opt = torch.optim.Adam(head.parameters(), lr=0.02)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(head(z_train, cond_train), target_train)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return float(torch.nn.functional.mse_loss(head(z_test, cond_test), target_test))


def test_absolute_width_is_solvable_from_conditions_alone():
    """The motivation for predicting the residual. If a head can hit absolute
    width from c with z zeroed out, then a head given (z, c) has no reason to
    use z -- it would train to a low loss having learned nothing, which is the
    failure this design exists to avoid."""
    torch.manual_seed(0)
    n, latent = 512, 5
    cond = torch.randn(n, 3)
    width = 2.0 + 1.5 * cond[:, 0] - 0.7 * cond[:, 1]      # a function of c only
    tr, te = slice(0, n // 2), slice(n // 2, n)
    zeros = torch.zeros(n, latent)
    mse = _train_head(zeros[tr], cond[tr], width[tr], zeros[te], cond[te], width[te], latent)
    assert mse < 0.05 * float(width[te].var()), (
        "conditions alone should explain absolute width -- if they cannot, the "
        "premise for using the residual target needs rechecking"
    )


def test_residual_target_cannot_be_solved_from_conditions_alone():
    """The design's whole point: with a zero-mean-given-c target, c is useless
    and only z can do the work."""
    torch.manual_seed(0)
    n, latent = 1024, 5
    cond = torch.randn(n, 3)
    z = torch.randn(n, latent)
    residual = 0.8 * z[:, 0] - 0.4 * z[:, 2]               # a function of z only
    tr, te = slice(0, n // 2), slice(n // 2, n)
    var = float(residual[te].var())

    with_z = _train_head(z[tr], cond[tr], residual[tr], z[te], cond[te], residual[te], latent)
    zeros = torch.zeros(n, latent)
    without_z = _train_head(zeros[tr], cond[tr], residual[tr],
                             zeros[te], cond[te], residual[te], latent)

    assert without_z > 0.7 * var, (
        f"c alone should NOT explain the residual (held-out mse {without_z:.3f} "
        f"vs variance {var:.3f})")
    assert with_z < 0.2 * var, f"z should explain the residual (held-out mse {with_z:.3f})"
    assert with_z < 0.4 * without_z


def test_residual_head_loss_runs_and_is_finite():
    img = spreading_plume(batch=4)
    head = ph.WidthResidualHead(5)
    z, cond = torch.randn(4, 5), torch.randn(4, 3)
    cmw = ph._masked_mean_width(img)
    out = ph.residual_head_loss(head, z, cond, img, cmw)
    assert torch.isfinite(out) and out.requires_grad


def test_consistency_loss_pushes_generated_width_toward_the_head():
    img = spreading_plume(batch=2).requires_grad_(True)
    head = ph.WidthResidualHead(5)
    z, cond = torch.randn(2, 5), torch.randn(2, 3)
    cmw = ph._masked_mean_width(img.detach()) + 1.0     # ask for a wider plume
    ph.head_consistency_loss(head, z, cond, img, cmw).backward()
    assert torch.isfinite(img.grad).all() and float(img.grad.abs().max()) > 0


# -------------------------------------------------- fluctuation matching

def test_fluctuation_loss_is_zero_when_spread_matches():
    torch.manual_seed(0)
    widths = torch.randn(3, 64) * 0.5 + 4.0
    target = widths.std(dim=-1, unbiased=False)
    assert float(ph.fluctuation_matching_loss(widths, target)) < 1e-8


def test_fluctuation_loss_penalises_under_dispersion():
    """The term that exists to raise the calibration ratio: it must be UNHAPPY
    when the model is too confident, and get happier as spread grows toward the
    measured value -- the opposite direction to every other term here."""
    torch.manual_seed(0)
    base = torch.randn(1, 64)
    base = base / base.std(dim=-1, unbiased=False, keepdim=True)   # exactly unit std
    target = torch.tensor([1.0])
    losses = [float(ph.fluctuation_matching_loss(base * s + 4.0, target))
              for s in (0.1, 0.3, 0.6, 1.0)]
    assert losses == sorted(losses, reverse=True), f"not monotone: {losses}"
    assert losses[-1] < 1e-3


# ----------------------------------------------------- config and wiring

def test_default_config_is_an_exact_no_op():
    """Importing this module or passing a default config must reproduce the
    existing two-term loss exactly -- the 108-trial sweep's winning
    configuration stays the default behaviour."""
    cfg = ph.PhysicsConfig()
    assert not cfg.any_active()
    img = spreading_plume(batch=2)
    total, terms = ph.physics_losses(cfg, epoch=99, generated_img=img)
    assert terms == {} and float(total) == 0.0


def test_ramp_matches_the_beta_warmup_shape():
    assert ph.physics_ramp(0, 15) == 0.0
    assert ph.physics_ramp(15, 15) == 1.0
    assert ph.physics_ramp(99, 15) == 1.0
    assert 0.0 < ph.physics_ramp(7, 15) < 1.0
    assert ph.physics_ramp(0, 0) == 1.0


def test_active_terms_are_reported_individually():
    """Per-term reporting is what makes a silently-zero physics term visible in
    MLflow instead of hiding inside a total."""
    cfg = ph.PhysicsConfig(w_nozzle_floor=1.0, w_monotone=0.5)
    img = spreading_plume(batch=2, sigma_nozzle=1.0, slope=-0.005)
    total, terms = ph.physics_losses(cfg, epoch=99, generated_img=img,
                                      d_mm=torch.tensor([4.0, 4.0]))
    assert set(terms) == {"phys_nozzle_floor", "phys_monotone"}
    assert all(np.isfinite(v) for v in terms.values())
    assert float(total) > 0


def test_ramp_scales_the_total_but_not_the_reported_terms():
    cfg = ph.PhysicsConfig(w_monotone=1.0, warmup_epochs=10)
    img = spreading_plume(batch=1, sigma_nozzle=12.0, slope=-0.06)
    early, t_early = ph.physics_losses(cfg, epoch=0, generated_img=img)
    late, t_late = ph.physics_losses(cfg, epoch=99, generated_img=img)
    assert float(early) == 0.0, "physics must be silent at epoch 0"
    assert float(late) > 0
    assert t_early["phys_monotone"] == pytest.approx(t_late["phys_monotone"]), (
        "reported term should be the raw value, so a log shows the constraint's "
        "true magnitude rather than its ramped contribution"
    )


# ------------------------------------------------------------ robustness

def test_no_nan_on_a_blank_image():
    """Two production NaN crashes are documented in the training-run history. An
    all-zero frame is the obvious degenerate input; it must not produce one."""
    blank = torch.zeros(2, 1, 128, 128)
    sigma, mass = ph.row_widths(blank)
    assert torch.isfinite(sigma).all() and torch.isfinite(mass).all()
    assert torch.isfinite(ph.monotone_spreading_loss(blank))
    assert torch.isfinite(ph.nozzle_floor_loss(blank, torch.tensor([0.2, 0.3])))


def test_gradients_stay_finite_through_the_full_stack():
    cfg = ph.PhysicsConfig(w_nozzle_floor=1.0, w_monotone=1.0, w_consistency=1.0)
    img = spreading_plume(batch=3).requires_grad_(True)
    head = ph.WidthResidualHead(5)
    z, cond = torch.randn(3, 5), torch.randn(3, 3)
    total, _ = ph.physics_losses(
        cfg, epoch=99, generated_img=img, d_mm=torch.tensor([0.2, 0.3, 0.4]),
        head=head, z=z, cond=cond, cond_mean_width=ph._masked_mean_width(img.detach()))
    total.backward()
    assert torch.isfinite(img.grad).all()


def test_experiment_mean_widths_returns_mean_and_spread():
    frames = (spreading_plume(batch=6)[:, 0].numpy() * 255).astype(np.uint8)
    out = ph.experiment_mean_widths({(1, 45): frames})
    mean_mm, std_mm = out[(1, 45)]
    assert 0.1 < mean_mm < 15.0 and std_mm >= 0.0
