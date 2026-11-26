"""End-to-end smoke test: does 02_train_conditional_vae_embed.py still run?

Two epochs, eight synthetic frames, CPU, in a throwaway repo layout. Seconds to
run, and it covers what no unit test can: that the script's argument parsing,
dataset construction, optimizer setup, checkpointing and loss wiring still fit
together after the physics work.

The training-run history records two production NaN crashes and one run that trained
silently in the wrong mode -- all of them things a two-epoch run on fake data
would have surfaced before a night of cluster time.
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO, "Models", "cvae", "02_train_conditional_vae_embed.py")
SIZE, N_FRAMES = 128, 8


@pytest.fixture(scope="module")
def fake_run(tmp_path_factory):
    """A miniature copy of the repo layout the script expects."""
    root = tmp_path_factory.mktemp("smoke")
    cvae = root / "Models" / "cvae"
    (cvae / "frames_z15mm").mkdir(parents=True)
    (cvae / "output").mkdir(parents=True)

    rng = np.random.RandomState(0)
    cols = np.arange(SIZE)[None, :]
    specs = {(1, 45): (2.0, 0.2), (1, 61): (5.0, 0.3), (2, 99): (9.0, 0.4)}
    for i, ((b, e), (sig0, _d)) in enumerate(specs.items()):
        sig = np.array([sig0 + 0.09 * (SIZE - 1 - r) for r in range(SIZE)])[:, None]
        base = 200 * np.exp(-((cols - SIZE // 2) ** 2) / (2 * sig ** 2))
        frames = np.clip(base[None] + rng.randn(N_FRAMES, SIZE, SIZE) * 2.0, 0, 255)
        np.save(cvae / "frames_z15mm" / f"b{b}_n{e}.npy", frames.astype(np.uint8))

    nd = pd.DataFrame([dict(batch=b, exp=e, d_mm=d, Ja_PZ=50.0 + 10 * i, Oh=0.003 + 0.001 * i)
                       for i, ((b, e), (_s, d)) in enumerate(specs.items())])
    nd.to_csv(cvae / "output" / "nondim_full.csv", index=False)
    return root


def _run(fake_run, *extra):
    """Run the real script against the fake repo, with sprayvae's paths pointed
    at it. Returns the completed process."""
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO + os.pathsep + env.get("PYTHONPATH", "")
    env["SPRAYVAE_CVAE_DIR"] = str(fake_run / "Models" / "cvae")
    cmd = [sys.executable, SCRIPT, "--epochs", "2", "--batch_size", "4",
           "--latent_dim", "3", "--embed_dim", "8", "--num_workers", "0",
           "--no_holdout", "--run_name", "smoke", *extra]
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)


def test_training_runs_with_physics_off(fake_run):
    p = _run(fake_run)
    assert p.returncode == 0, f"stdout:\n{p.stdout[-3000:]}\nstderr:\n{p.stderr[-3000:]}"
    assert "no_holdout mode" in p.stdout, "self-reported mode line guards against mislabelled runs"
    ckpt = fake_run / "Models" / "cvae" / "checkpoints" / "smoke" / "last.pt"
    assert ckpt.exists()
    hist = pd.read_csv(fake_run / "Models" / "cvae" / "output" / "train_history_smoke.csv")
    assert len(hist) == 2 and np.isfinite(hist.train_recon).all()


def test_training_runs_with_every_physics_term_on(fake_run):
    p = _run(fake_run, "--run_name", "smoke_phys",
             "--phys_nozzle_floor", "1.0", "--phys_monotone", "1.0",
             "--phys_residual_head", "1.0", "--phys_consistency", "0.5",
             "--phys_fluctuation", "0.5", "--phys_warmup", "0")
    assert p.returncode == 0, f"stdout:\n{p.stdout[-3000:]}\nstderr:\n{p.stderr[-3000:]}"
    out = fake_run / "Models" / "cvae" / "output"
    phys = pd.read_csv(out / "train_physics_smoke_phys.csv")
    assert len(phys) == 2
    for col in ("phys_nozzle_floor", "phys_monotone", "phys_residual_head",
                "phys_consistency", "phys_fluctuation"):
        assert col in phys.columns, f"{col} must be logged per epoch, not folded into a total"
        assert np.isfinite(phys[col]).all()


def test_physics_run_saves_the_head_in_the_checkpoint(fake_run):
    """Without the head in the checkpoint the run is not reproducible: you
    could not resume it, and could not reuse the latent-to-width mapping the
    interpretability figures depend on."""
    from sprayvae import load_checkpoint
    ckpt = fake_run / "Models" / "cvae" / "checkpoints" / "smoke_phys" / "last.pt"
    ck = load_checkpoint(ckpt)
    assert ck.head_state is not None, "physics head missing from the checkpoint"
    assert ck.hyperparams["phys_residual_head"] == 1.0


def test_physics_off_run_saves_no_head(fake_run):
    from sprayvae import load_checkpoint
    ck = load_checkpoint(fake_run / "Models" / "cvae" / "checkpoints" / "smoke" / "last.pt")
    assert ck.head_state is None


def test_training_writes_the_new_schema_and_records_its_mode(fake_run):
    """The whole point of the format: the file says what the run did, and can
    be read without unpickling."""
    import torch

    from sprayvae import SCHEMA_VERSION, load_checkpoint
    ckpt = fake_run / "Models" / "cvae" / "checkpoints" / "smoke" / "last.pt"
    torch.load(ckpt, map_location="cpu", weights_only=True)     # no unpickling
    ck = load_checkpoint(ckpt)
    assert not ck.is_legacy and ck.meta.schema_version == SCHEMA_VERSION
    assert ck.meta.mode == "no_holdout" and not ck.meta.mode_inferred
    assert ck.meta.n_val_experiments == 0 and ck.meta.n_train_experiments == 3
    assert ck.config.latent_dim == 3 and ck.config.embed_dim == 8
