"""Dataset plumbing for the physics terms.

Written BEFORE the implementation. Two contracts:

  1. The existing (image, cond) return signature is UNCHANGED by default.
     Six scripts and the whole training loop depend on it.
  2. When per-experiment width statistics are supplied, each sample also
     carries the three numbers the physics terms need -- the experiment's mean
     width, its width std, and the nozzle diameter -- aligned to that sample's
     own experiment, not to batch position.

Contract 2's alignment is the part worth testing hardest: getting it wrong
gives a loss that trains happily against the wrong experiment's statistics.
"""
import os

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from sprayvae import physics as ph        # noqa: E402


N_FRAMES, SIZE = 6, 128


def _plume(sigma_nozzle, slope=0.09, n=N_FRAMES, seed=0):
    rng = np.random.RandomState(seed)
    cols = np.arange(SIZE)[None, :]
    sig = np.array([sigma_nozzle + slope * (SIZE - 1 - r) for r in range(SIZE)])[:, None]
    base = 200 * np.exp(-((cols - SIZE // 2) ** 2) / (2 * sig ** 2))
    return np.clip(base[None] + rng.randn(n, SIZE, SIZE) * 2.0, 0, 255).astype(np.uint8)


@pytest.fixture
def fake_repo(tmp_path):
    """Three experiments with deliberately DIFFERENT widths, so a mis-aligned
    lookup cannot pass by coincidence."""
    frames = tmp_path / "frames_z15mm"
    frames.mkdir()
    specs = {(1, 45): (2.0, 0.2), (1, 61): (5.0, 0.3), (2, 99): (9.0, 0.4)}
    for i, ((b, e), (sig, _d)) in enumerate(specs.items()):
        np.save(frames / f"b{b}_n{e}.npy", _plume(sig, seed=i))
    nd = pd.DataFrame([
        dict(batch=b, exp=e, d_mm=d, Ja_PZ=50.0 + 10 * i, Oh=0.003 + 0.001 * i)
        for i, ((b, e), (_s, d)) in enumerate(specs.items())
    ])
    nd["ln_Ja"], nd["ln_Oh"], nd["ln_d"] = np.log(nd.Ja_PZ), np.log(nd.Oh), np.log(nd.d_mm)
    csv = tmp_path / "nondim_full.csv"
    nd.to_csv(csv, index=False)
    return dict(frames=str(frames), nd=nd, csv=str(csv), specs=specs, tmp=tmp_path)


# ------------------------------------------------------------ stats helper

def test_width_stats_computed_per_experiment(fake_repo):
    from sprayvae.data import compute_physics_stats
    stats = compute_physics_stats(list(fake_repo["specs"]), frames_dir=fake_repo["frames"])
    assert set(stats) == set(fake_repo["specs"])
    for key, (mean_mm, std_mm) in stats.items():
        assert 0.0 < mean_mm < 15.0 and std_mm >= 0.0


def test_wider_experiments_get_larger_mean_width(fake_repo):
    """Sanity that the statistic tracks the thing it claims to."""
    from sprayvae.data import compute_physics_stats
    s = compute_physics_stats(list(fake_repo["specs"]), frames_dir=fake_repo["frames"])
    assert s[(1, 45)][0] < s[(1, 61)][0] < s[(2, 99)][0]


def test_stats_cache_roundtrips_and_is_reused(fake_repo):
    from sprayvae.data import compute_physics_stats
    cache = os.path.join(fake_repo["tmp"], "phys_stats.csv")
    a = compute_physics_stats(list(fake_repo["specs"]), frames_dir=fake_repo["frames"],
                               cache_path=cache)
    assert os.path.exists(cache)
    # second call must read the cache -- point frames somewhere invalid to prove it
    b = compute_physics_stats(list(fake_repo["specs"]), frames_dir="/nonexistent",
                               cache_path=cache)
    assert set(a) == set(b)
    for k in a:
        assert a[k][0] == pytest.approx(b[k][0], rel=1e-9)


# ---------------------------------------------------------------- dataset

def test_default_return_signature_is_unchanged(fake_repo):
    from sprayvae.data import SprayFramesEmbed
    ds = SprayFramesEmbed(list(fake_repo["specs"]), fake_repo["nd"],
                           frames_dir=fake_repo["frames"])
    item = ds[0]
    assert isinstance(item, tuple) and len(item) == 2, (
        "the (image, cond) contract is depended on by the training loop and six "
        "other scripts -- physics must be additive, not a signature change"
    )
    im, cond = item
    assert im.shape == (1, SIZE, SIZE) and cond.shape == (3,)


def test_aux_row_matches_the_sample_s_own_experiment(fake_repo):
    """The alignment test. Every sample's aux must describe ITS experiment."""
    from sprayvae.data import SprayFramesEmbed, compute_physics_stats
    keys = list(fake_repo["specs"])
    stats = compute_physics_stats(keys, frames_dir=fake_repo["frames"])
    ds = SprayFramesEmbed(keys, fake_repo["nd"], frames_dir=fake_repo["frames"],
                           physics_stats=stats)
    assert len(ds[0]) == 3
    for idx in range(len(ds)):
        _im, _cond, aux = ds[idx]
        b, e, _fi = ds.items[idx]
        mean_mm, std_mm = stats[(b, e)]
        assert float(aux[0]) == pytest.approx(mean_mm, rel=1e-6)
        assert float(aux[1]) == pytest.approx(std_mm, rel=1e-6)
        assert float(aux[2]) == pytest.approx(fake_repo["specs"][(b, e)][1], rel=1e-6)


def test_aux_survives_the_default_dataloader_collate(fake_repo):
    from torch.utils.data import DataLoader

    from sprayvae.data import SprayFramesEmbed, compute_physics_stats
    keys = list(fake_repo["specs"])
    stats = compute_physics_stats(keys, frames_dir=fake_repo["frames"])
    ds = SprayFramesEmbed(keys, fake_repo["nd"], frames_dir=fake_repo["frames"],
                           physics_stats=stats)
    im, cond, aux = next(iter(DataLoader(ds, batch_size=5, shuffle=False)))
    assert im.shape[0] == 5 and cond.shape == (5, 3) and aux.shape == (5, 3)
    assert torch.isfinite(aux).all()


def test_missing_experiment_in_stats_is_an_error_not_a_default(fake_repo):
    """Silently substituting a default width would train the residual head
    against a fabricated target for that experiment."""
    from sprayvae.data import SprayFramesEmbed, compute_physics_stats
    keys = list(fake_repo["specs"])
    stats = compute_physics_stats(keys, frames_dir=fake_repo["frames"])
    stats.pop((1, 61))
    with pytest.raises(KeyError):
        SprayFramesEmbed(keys, fake_repo["nd"], frames_dir=fake_repo["frames"],
                          physics_stats=stats)


def test_stats_agree_with_the_physics_estimator(fake_repo):
    """Target and prediction must be measured with the SAME estimator, so the
    estimator's systematic bias cancels instead of being baked into the target."""
    from sprayvae.data import compute_physics_stats
    keys = [(1, 61)]
    stats = compute_physics_stats(keys, frames_dir=fake_repo["frames"])
    frames = np.load(os.path.join(fake_repo["frames"], "b1_n61.npy"))
    direct = ph.experiment_mean_widths({(1, 61): frames})[(1, 61)]
    assert stats[(1, 61)][0] == pytest.approx(direct[0], rel=1e-6)
