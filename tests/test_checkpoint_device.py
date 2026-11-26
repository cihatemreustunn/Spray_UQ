"""Regression tests for loading a checkpoint onto a non-CPU device.

THE BUG. torch.load(path, map_location=device) puts EVERY tensor in the payload
on that device, including the conditioning statistics, which are metadata rather
than weights. load_checkpoint then called np.asarray on them, and numpy cannot
convert a CUDA tensor -- it raises

    TypeError: can't convert cuda:0 device type tensor to numpy.
               Use Tensor.cpu() to copy the tensor to host memory first.

on the very first field. So on any machine with a working CUDA build,
load_checkpoint(..., device="cuda") failed outright, which takes down
04_validate_gaussian.py, 23_effective_exponents.py, 25_distribution_comparison.py
and 26_interp_extrap.py's Part B alike -- all four pass
`"cuda" if torch.cuda.is_available() else "cpu"` straight through. It went
unnoticed because the loading scripts had in practice been run on CPU, while
training, which never loads a checkpoint, is what ran on the GPU.

TESTING IT WITHOUT A GPU. The failure is not specific to CUDA: np.asarray
refuses any tensor it cannot convert directly, and a tensor with
requires_grad=True is refused the same way ("Can't call numpy() on Tensor that
requires grad"). That gives a faithful reproduction on CPU-only CI, so the
regression stays guarded on every machine rather than only on the one where it
was found. The genuine CUDA round trip runs too, skipped when there is no GPU.
"""
import numpy as np
import pytest
import torch

from sprayvae.checkpoint import (
    ModelConfig,
    _to_numpy,
    load_checkpoint,
    save_checkpoint,
)
from sprayvae.model import CVAEEmbed

LATENT, EMBED = 5, 32
COND_MEAN = np.array([4.0, -5.9, -1.4])
COND_STD = np.array([0.31, 0.13, 0.26])
TRAIN = [(1, 45), (1, 46), (2, 138)]
POINTS = np.array([[4.1, -5.8, -1.6], [3.9, -6.0, -1.2], [4.4, -5.9, -0.9]])


@pytest.fixture
def ckpt_path(tmp_path):
    torch.manual_seed(0)
    model = CVAEEmbed(latent_dim=LATENT, embed_dim=EMBED)
    p = tmp_path / "run" / "last.pt"
    save_checkpoint(str(p), model=model,
                    config=ModelConfig(latent_dim=LATENT, embed_dim=EMBED),
                    run_name="device_test", epoch=7,
                    cond_mean=COND_MEAN, cond_std=COND_STD,
                    train_exps=TRAIN, val_exps=[],
                    hyperparams={"latent_dim": LATENT},
                    cond_min=POINTS.min(axis=0), cond_max=POINTS.max(axis=0),
                    cond_points=POINTS)
    return str(p)


# --------------------------------------------------------------- _to_numpy


def test_to_numpy_passes_none_through():
    """cond_min/cond_max/cond_points are absent on a v1 file, and None must stay
    None -- an array of zeros would read as a training domain of a single point
    at the origin."""
    assert _to_numpy(None) is None


@pytest.mark.parametrize("value", [[1.0, 2.0], (1.0, 2.0), np.array([1.0, 2.0]),
                                   torch.tensor([1.0, 2.0])])
def test_to_numpy_accepts_arrays_and_tensors(value):
    out = _to_numpy(value)
    assert isinstance(out, np.ndarray)
    assert out.dtype == np.float64
    assert out.tolist() == [1.0, 2.0]


def test_to_numpy_converts_a_tensor_numpy_itself_refuses():
    """The CPU stand-in for the CUDA failure: np.asarray raises on this tensor,
    _to_numpy must not."""
    t = torch.tensor([1.5, 2.5], requires_grad=True)
    with pytest.raises(RuntimeError, match="requires grad"):
        np.asarray(t, dtype=np.float64)
    assert _to_numpy(t).tolist() == [1.5, 2.5]


def test_to_numpy_does_not_detach_in_place():
    """Converting a stored tensor must not mutate the payload -- migrate_checkpoint
    re-saves what it loaded, and a silently detached tensor would be written back."""
    t = torch.tensor([1.0], requires_grad=True)
    _to_numpy(t)
    assert t.requires_grad


# ------------------------------------------------------------ round trips


def test_cpu_load_returns_numpy_not_tensors(ckpt_path):
    ck = load_checkpoint(ckpt_path, device="cpu")
    for name in ("cond_mean", "cond_std", "cond_min", "cond_max", "cond_points"):
        v = getattr(ck, name)
        assert isinstance(v, np.ndarray), f"{name} came back as {type(v)}"
        assert v.dtype == np.float64
    assert ck.cond_mean == pytest.approx(COND_MEAN)
    assert ck.cond_points == pytest.approx(POINTS)


def test_load_survives_tensors_numpy_cannot_convert(ckpt_path, monkeypatch):
    """Stand-in for map_location="cuda": every tensor in the payload comes back
    in a state np.asarray refuses. load_checkpoint must still produce host
    numpy, because sprayvae.domain does real arithmetic on cond_points and
    cannot take a device tensor."""
    real_load = torch.load

    def hostile_load(*a, **kw):
        state = real_load(*a, **kw)
        for k in ("cond_mean", "cond_std", "cond_min", "cond_max", "cond_points"):
            if isinstance(state.get(k), torch.Tensor):
                state[k] = state[k].clone().requires_grad_(True)
        return state

    monkeypatch.setattr(torch, "load", hostile_load)
    ck = load_checkpoint(ckpt_path, device="cpu")
    assert isinstance(ck.cond_points, np.ndarray)
    assert ck.cond_points == pytest.approx(POINTS)
    assert ck.cond_mean == pytest.approx(COND_MEAN)


def test_loaded_domain_fields_work_with_sprayvae_domain(ckpt_path):
    """The point of the fix: what comes out of a checkpoint has to be usable by
    the distance check without any further conversion by the caller."""
    from sprayvae.domain import domain_report

    ck = load_checkpoint(ckpt_path, device="cpu")
    r = domain_report(POINTS[0], ck.cond_points)
    assert r["distance"] == pytest.approx(0.0)
    assert r["n_training_conditions"] == len(TRAIN)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_real_cuda_load(ckpt_path):
    """The actual reported failure, on a machine that has a GPU."""
    ck = load_checkpoint(ckpt_path, device="cuda")
    assert isinstance(ck.cond_mean, np.ndarray)
    assert ck.cond_mean == pytest.approx(COND_MEAN)
    assert ck.cond_points == pytest.approx(POINTS)
    model = ck.build_model("cuda")
    assert next(model.parameters()).is_cuda
