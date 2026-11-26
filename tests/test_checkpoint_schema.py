"""Typed configuration and a versioned, safe-to-load checkpoint format.

Written BEFORE the implementation. Three problems this fixes:

  1. `torch.load(..., weights_only=False)` in six scripts. Unpickling is
     arbitrary code execution -- fine while every .pt is one you made, a hole
     the moment a checkpoint arrives from a collaborator or a model registry.
  2. Hyperparameters live in an untyped `state["args"]` dict. Rename one and
     six call sites break at a dict lookup rather than at a schema boundary.
  3. Nothing in the file records what the run actually DID. The training-run history
     documents `cvae_final3_prod`'s predecessor training in the wrong mode and
     being caught only by eye in a gallery figure, because the checkpoint's
     label and its behaviour were never cross-checked.

The binding constraint: the 23 existing checkpoints, including the one the
paper's numbers come from, must keep loading. So legacy files are read, not
rejected -- but they are flagged, and there is a migration path.
"""
import os
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sprayvae.model import CVAEEmbed  # noqa: E402


class _Junk:
    """Stands in for whatever a real legacy optimizer state might hold that
    weights_only=True cannot read back. Module level because torch.save
    cannot pickle a class defined inside a test function."""


def _legacy_state(latent_dim=5, embed_dim=32, no_holdout=False, val_exps=None):
    """A checkpoint in the format 02_train wrote before this change."""
    m = CVAEEmbed(latent_dim, embed_dim=embed_dim)
    return {
        "model": m.state_dict(),
        "opt": {"state": {}, "param_groups": []},
        "epoch": 79,
        "args": {"latent_dim": latent_dim, "embed_dim": embed_dim, "lr": 5e-4,
                  "beta_max": 3e-3, "free_bits": 0.02, "batch_size": 64,
                  "no_holdout": no_holdout, "fold": None if no_holdout else 0,
                  "n_folds": 5, "run_name": "legacy_run"},
        "train_exps": [[1, 45], [1, 46]],
        "val_exps": val_exps if val_exps is not None else ([] if no_holdout else [[2, 99]]),
        "cond_mean": np.array([4.1, -5.7, -1.3]),
        "cond_std": np.array([0.2, 0.3, 0.4]),
    }


# ------------------------------------------------------------ round trip

def test_save_and_load_round_trips_exactly(tmp_path):
    from sprayvae.checkpoint import Checkpoint, ModelConfig, load_checkpoint, save_checkpoint
    cfg = ModelConfig(latent_dim=5, embed_dim=32)
    model = CVAEEmbed(cfg.latent_dim, embed_dim=cfg.embed_dim)
    p = tmp_path / "last.pt"
    save_checkpoint(p, model=model, config=cfg, run_name="r1", epoch=12,
                     cond_mean=np.array([1.0, 2.0, 3.0]), cond_std=np.array([0.1, 0.2, 0.3]),
                     train_exps=[(1, 45)], val_exps=[(2, 99)],
                     hyperparams={"lr": 5e-4, "beta_max": 3e-3})
    ck = load_checkpoint(p)
    assert isinstance(ck, Checkpoint)
    assert ck.config == cfg and ck.meta.run_name == "r1" and ck.meta.epoch == 12
    assert np.allclose(ck.cond_mean, [1.0, 2.0, 3.0])
    assert np.allclose(ck.cond_std, [0.1, 0.2, 0.3])
    assert ck.val_exps == [(2, 99)] and ck.train_exps == [(1, 45)]
    assert ck.hyperparams["lr"] == 5e-4
    assert not ck.is_legacy


def test_new_checkpoints_load_without_unpickling(tmp_path):
    """The security point: a file this writes must be readable with
    weights_only=True, so loading it cannot execute arbitrary code."""
    from sprayvae.checkpoint import ModelConfig, save_checkpoint
    cfg = ModelConfig(latent_dim=3, embed_dim=8)
    p = tmp_path / "last.pt"
    save_checkpoint(p, model=CVAEEmbed(3, embed_dim=8), config=cfg, run_name="r",
                     epoch=0, cond_mean=np.zeros(3), cond_std=np.ones(3),
                     train_exps=[], val_exps=[], hyperparams={})
    torch.load(p, map_location="cpu", weights_only=True)   # must not raise


def test_model_state_reloads_into_a_model(tmp_path):
    from sprayvae.checkpoint import ModelConfig, load_checkpoint, save_checkpoint
    cfg = ModelConfig(latent_dim=4, embed_dim=16)
    m = CVAEEmbed(cfg.latent_dim, embed_dim=cfg.embed_dim)
    p = tmp_path / "last.pt"
    save_checkpoint(p, model=m, config=cfg, run_name="r", epoch=1,
                     cond_mean=np.zeros(3), cond_std=np.ones(3),
                     train_exps=[], val_exps=[], hyperparams={})
    ck = load_checkpoint(p)
    m2 = ck.build_model()
    im, cond = torch.rand(2, 1, 128, 128), torch.randn(2, 3)
    m.eval(); m2.eval()
    with torch.no_grad():
        assert torch.allclose(m.encode(im, cond)[0], m2.encode(im, cond)[0])


def test_optional_head_round_trips(tmp_path):
    from sprayvae.checkpoint import ModelConfig, load_checkpoint, save_checkpoint
    from sprayvae.physics import WidthResidualHead
    cfg = ModelConfig(latent_dim=5, embed_dim=32)
    head = WidthResidualHead(5)
    p = tmp_path / "last.pt"
    save_checkpoint(p, model=CVAEEmbed(5, embed_dim=32), config=cfg, run_name="r",
                     epoch=0, cond_mean=np.zeros(3), cond_std=np.ones(3),
                     train_exps=[], val_exps=[], hyperparams={}, head=head)
    assert load_checkpoint(p).head_state is not None
    p2 = tmp_path / "nohead.pt"
    save_checkpoint(p2, model=CVAEEmbed(5, embed_dim=32), config=cfg, run_name="r",
                     epoch=0, cond_mean=np.zeros(3), cond_std=np.ones(3),
                     train_exps=[], val_exps=[], hyperparams={})
    assert load_checkpoint(p2).head_state is None


# ------------------------------------------------------ legacy compatibility

def test_legacy_checkpoints_still_load(tmp_path):
    """23 existing checkpoints, one of which the paper's numbers come from.
    Breaking them is not an option."""
    from sprayvae.checkpoint import load_checkpoint
    p = tmp_path / "legacy.pt"
    torch.save(_legacy_state(), p)
    ck = load_checkpoint(p)
    assert ck.is_legacy
    assert ck.config.latent_dim == 5 and ck.config.embed_dim == 32
    assert np.allclose(ck.cond_mean, [4.1, -5.7, -1.3])
    assert ck.meta.epoch == 79 and ck.hyperparams["lr"] == 5e-4
    ck.build_model()


def test_legacy_embed_dim_defaults_when_absent(tmp_path):
    """Checkpoints predating --embed_dim have no such key; 64 was the hardcoded
    value at the time."""
    from sprayvae.checkpoint import load_checkpoint
    st = _legacy_state()
    del st["args"]["embed_dim"]
    p = tmp_path / "old.pt"
    torch.save(st, p)
    assert load_checkpoint(p).config.embed_dim == 64


def test_loading_a_legacy_file_warns_that_it_was_unpickled(tmp_path):
    from sprayvae.checkpoint import load_checkpoint
    p = tmp_path / "legacy.pt"
    torch.save(_legacy_state(), p)
    with pytest.warns(UserWarning, match="unpickl"):
        load_checkpoint(p)


def test_legacy_load_can_be_refused(tmp_path):
    """A deployment that only ever loads its own migrated files should be able
    to turn the unpickling path off entirely."""
    from sprayvae.checkpoint import load_checkpoint
    p = tmp_path / "legacy.pt"
    torch.save(_legacy_state(), p)
    with pytest.raises(ValueError, match="legacy"):
        load_checkpoint(p, allow_legacy=False)


def test_migration_produces_a_safe_file_with_identical_content(tmp_path):
    from sprayvae.checkpoint import load_checkpoint, migrate_checkpoint
    src, dst = tmp_path / "legacy.pt", tmp_path / "migrated.pt"
    torch.save(_legacy_state(), src)
    migrate_checkpoint(src, dst)
    torch.load(dst, map_location="cpu", weights_only=True)     # now safe
    old, new = load_checkpoint(src), load_checkpoint(dst)
    assert new.config == old.config and not new.is_legacy
    assert np.allclose(new.cond_mean, old.cond_mean)
    assert new.meta.epoch == old.meta.epoch
    for k in old.model_state:
        assert torch.equal(new.model_state[k], old.model_state[k])


# -------------------------------------------------------- recorded run mode

def test_run_mode_is_recorded_not_inferred_from_a_flag(tmp_path):
    from sprayvae.checkpoint import ModelConfig, load_checkpoint, save_checkpoint
    cfg = ModelConfig(latent_dim=5, embed_dim=32)
    p = tmp_path / "prod.pt"
    save_checkpoint(p, model=CVAEEmbed(5, embed_dim=32), config=cfg, run_name="prod",
                     epoch=0, cond_mean=np.zeros(3), cond_std=np.ones(3),
                     train_exps=[(1, 45), (1, 46)], val_exps=[], hyperparams={})
    ck = load_checkpoint(p)
    assert ck.meta.mode == "no_holdout" and ck.meta.n_val_experiments == 0


def test_a_no_holdout_label_contradicted_by_held_out_data_is_rejected(tmp_path):
    """The training-run history failure, made impossible to save silently: a run
    submitted as --no_holdout whose NO_HOLDOUT env var had not reached the
    cluster trained on fold 0 instead, kept the production run_name, and was
    caught only because a gallery figure looked wrong."""
    from sprayvae.checkpoint import ModelConfig, save_checkpoint
    cfg = ModelConfig(latent_dim=5, embed_dim=32)
    with pytest.raises(ValueError, match="no_holdout"):
        save_checkpoint(tmp_path / "bad.pt", model=CVAEEmbed(5, embed_dim=32),
                         config=cfg, run_name="prod", epoch=0,
                         cond_mean=np.zeros(3), cond_std=np.ones(3),
                         train_exps=[(1, 45)], val_exps=[(2, 99)],
                         hyperparams={}, mode="no_holdout")


def test_legacy_mode_is_inferred_and_marked_as_inferred(tmp_path):
    from sprayvae.checkpoint import load_checkpoint
    p = tmp_path / "legacy.pt"
    torch.save(_legacy_state(no_holdout=True), p)
    ck = load_checkpoint(p)
    assert ck.meta.mode == "no_holdout" and ck.meta.mode_inferred


def test_a_legacy_file_whose_label_contradicts_its_data_is_flagged(tmp_path):
    """Exactly the cvae_final2_prod situation: labelled no_holdout, but held-out
    experiments are present. Loading must surface it rather than trusting the
    label."""
    from sprayvae.checkpoint import load_checkpoint
    p = tmp_path / "wrong.pt"
    torch.save(_legacy_state(no_holdout=True, val_exps=[[2, 99], [2, 100]]), p)
    with pytest.warns(UserWarning, match="contradict"):
        ck = load_checkpoint(p)
    # Which non-no_holdout mode it really was cannot be recovered from the file:
    # cvae_final2_prod fell through to `--fold 0` while `fold` stayed at its
    # None default, so the checkpoint records no evidence either way. The
    # substantive claim is that the no_holdout label is not believed.
    assert ck.meta.mode != "no_holdout" and ck.meta.n_val_experiments == 2


# ------------------------------------------------------------- versioning

def test_a_future_schema_version_is_refused_clearly(tmp_path):
    from sprayvae.checkpoint import SCHEMA_VERSION, load_checkpoint
    p = tmp_path / "future.pt"
    torch.save({"schema_version": SCHEMA_VERSION + 1, "model": {}}, p)
    with pytest.raises(ValueError, match="schema"):
        load_checkpoint(p)


# ------------------------------------------------- backfilling the domain

def test_condition_domain_computed_from_experiment_keys():
    """A legacy checkpoint has no recorded domain but DOES record which
    experiments it trained on -- so the domain is recoverable by looking those
    up, rather than being lost."""
    import pandas as pd

    from sprayvae.data import condition_domain
    nd = pd.DataFrame([
        dict(batch=1, exp=45, Ja_PZ=50.0, Oh=0.003, d_mm=0.2),
        dict(batch=1, exp=46, Ja_PZ=70.0, Oh=0.005, d_mm=0.3),
        dict(batch=2, exp=99, Ja_PZ=60.0, Oh=0.004, d_mm=0.4),
    ])
    for c in ("Ja_PZ", "Oh", "d_mm"):
        nd["ln_" + {"Ja_PZ": "Ja", "Oh": "Oh", "d_mm": "d"}[c]] = np.log(nd[c])
    lo, hi = condition_domain([(1, 45), (1, 46)], nd)
    assert np.allclose(np.exp(lo), [50.0, 0.003, 0.2])
    assert np.allclose(np.exp(hi), [70.0, 0.005, 0.3])
    assert not np.allclose(np.exp(hi), [70.0, 0.005, 0.4]), "b2_n99 was not in the list"


def test_condition_domain_rejects_an_unknown_experiment():
    import pandas as pd

    from sprayvae.data import condition_domain
    nd = pd.DataFrame([dict(batch=1, exp=45, Ja_PZ=50.0, Oh=0.003, d_mm=0.2,
                             ln_Ja=np.log(50.0), ln_Oh=np.log(0.003), ln_d=np.log(0.2))])
    with pytest.raises(KeyError, match="99"):
        condition_domain([(1, 45), (2, 99)], nd)


def test_migration_backfills_the_domain_from_the_training_experiments(tmp_path):
    """The whole point: a migrated production checkpoint should gain a domain,
    so its predictions can be checked for extrapolation."""
    import pandas as pd

    from sprayvae.checkpoint import load_checkpoint, migrate_checkpoint
    nd = pd.DataFrame([
        dict(batch=1, exp=45, Ja_PZ=50.0, Oh=0.003, d_mm=0.2),
        dict(batch=1, exp=46, Ja_PZ=70.0, Oh=0.005, d_mm=0.3),
    ])
    nd["ln_Ja"], nd["ln_Oh"], nd["ln_d"] = np.log(nd.Ja_PZ), np.log(nd.Oh), np.log(nd.d_mm)
    src, dst = tmp_path / "legacy.pt", tmp_path / "new.pt"
    st = _legacy_state()
    st["train_exps"] = [[1, 45], [1, 46]]
    torch.save(st, src)

    assert load_checkpoint(src).cond_min is None
    migrate_checkpoint(src, dst, nondim=nd)
    ck = load_checkpoint(dst)
    assert ck.cond_min is not None
    assert np.allclose(np.exp(ck.cond_min), [50.0, 0.003, 0.2])
    assert np.allclose(np.exp(ck.cond_max), [70.0, 0.005, 0.3])


def test_migration_without_a_table_leaves_the_domain_absent(tmp_path):
    """Never invent a domain. No table, no domain -- and the prediction path
    then says the check was impossible, which is the honest state."""
    from sprayvae.checkpoint import load_checkpoint, migrate_checkpoint
    src, dst = tmp_path / "legacy.pt", tmp_path / "new.pt"
    torch.save(_legacy_state(), src)
    migrate_checkpoint(src, dst)
    assert load_checkpoint(dst).cond_min is None


# ------------------------------------------- v2: the conditions, not just the box

def test_cond_points_survive_a_round_trip(tmp_path):
    from sprayvae.checkpoint import ModelConfig, load_checkpoint, save_checkpoint
    pts = np.log(np.array([[50.0, 0.003, 0.2], [72.0, 0.013, 0.4]]))
    p = tmp_path / "pts.pt"
    save_checkpoint(p, model=CVAEEmbed(4, embed_dim=16), config=ModelConfig(4, 16),
                     run_name="r", epoch=1, cond_mean=np.zeros(3),
                     cond_std=np.ones(3), train_exps=[(1, 45), (2, 10)],
                     val_exps=[], hyperparams={}, cond_points=pts)
    assert np.allclose(load_checkpoint(p).cond_points, pts)


def test_cond_points_must_line_up_with_the_training_experiments(tmp_path):
    """They are stored in the same order so a nearest neighbour can be NAMED.
    A length mismatch would silently attribute a condition to the wrong run."""
    from sprayvae.checkpoint import ModelConfig, save_checkpoint
    pts = np.log(np.array([[50.0, 0.003, 0.2], [72.0, 0.013, 0.4]]))
    with pytest.raises(ValueError, match="train_exps"):
        save_checkpoint(tmp_path / "bad.pt", model=CVAEEmbed(4, embed_dim=16),
                         config=ModelConfig(4, 16), run_name="r", epoch=1,
                         cond_mean=np.zeros(3), cond_std=np.ones(3),
                         train_exps=[(1, 45)], val_exps=[], hyperparams={},
                         cond_points=pts)


def test_a_checkpoint_without_points_loads_with_none(tmp_path):
    from sprayvae.checkpoint import ModelConfig, load_checkpoint, save_checkpoint
    p = tmp_path / "nopts.pt"
    save_checkpoint(p, model=CVAEEmbed(4, embed_dim=16), config=ModelConfig(4, 16),
                     run_name="r", epoch=1, cond_mean=np.zeros(3),
                     cond_std=np.ones(3), train_exps=[(1, 45)], val_exps=[],
                     hyperparams={})
    assert load_checkpoint(p).cond_points is None


def test_migration_backfills_the_conditions_not_just_their_box(tmp_path):
    """A legacy checkpoint recorded neither, but it did record which experiments
    it trained on -- so both are recoverable from the nondimensional table, and
    a migrated production model can be distance-checked, not just bounds-checked."""
    from sprayvae.checkpoint import load_checkpoint, migrate_checkpoint
    from sprayvae.data import load_nondim
    from sprayvae.paths import NONDIM_CSV
    if not os.path.exists(NONDIM_CSV):
        pytest.skip("needs the experimental condition table (not distributed)")

    # load_nondim(), not a raw read: COND_COLS are the ln_* columns it derives.
    nd = load_nondim()
    exps = [(int(r.batch), int(r.exp)) for r in nd.head(6).itertuples()]
    src, dst = tmp_path / "legacy.pt", tmp_path / "v2.pt"
    torch.save(_legacy_state(), src)
    state = torch.load(src, weights_only=False)
    state["train_exps"] = exps
    torch.save(state, src)

    migrate_checkpoint(src, dst, nondim=nd)
    ck = load_checkpoint(dst)
    assert ck.cond_points is not None and ck.cond_points.shape == (len(exps), 3)
    assert np.allclose(ck.cond_min, ck.cond_points.min(axis=0))
    # order is preserved, so index -> experiment is meaningful
    assert ck.train_exps[0] == exps[0]


# ------------------------------------------- migration must not drop the optimizer

def test_migration_preserves_optimizer_state(tmp_path):
    """It silently did not. save_checkpoint takes an optimizer OBJECT and calls
    .state_dict() on it, but migrate_checkpoint holds an already-extracted dict,
    so it simply never passed one -- and an 18 MB legacy file came out at 6 MB
    with the difference unremarked. The weights were fine; the ability to RESUME
    the run was gone, which is exactly the kind of loss a migration must not
    make quietly."""
    from sprayvae.checkpoint import load_checkpoint, migrate_checkpoint

    src, dst = tmp_path / "legacy.pt", tmp_path / "v2.pt"
    state = _legacy_state()
    state["opt"] = {
        "state": {0: {"step": torch.tensor(79.0),
                      "exp_avg": torch.randn(4, 3),
                      "exp_avg_sq": torch.rand(4, 3)}},
        "param_groups": [{"lr": 5e-4, "betas": (0.9, 0.999), "params": [0]}],
    }
    torch.save(state, src)
    migrate_checkpoint(src, dst)

    got = load_checkpoint(dst).opt_state
    assert got, "optimizer state must survive migration"
    assert torch.allclose(got["state"][0]["exp_avg"], state["opt"]["state"][0]["exp_avg"])
    assert got["param_groups"][0]["lr"] == 5e-4


def test_a_migrated_file_with_optimizer_state_still_loads_without_unpickling(tmp_path):
    """The whole point of the schema. Carrying the optimizer across must not
    reintroduce the unsafe load it was meant to eliminate."""
    from sprayvae.checkpoint import load_checkpoint, migrate_checkpoint

    src, dst = tmp_path / "legacy.pt", tmp_path / "v2.pt"
    state = _legacy_state()
    state["opt"] = {"state": {0: {"step": torch.tensor(1.0), "exp_avg": torch.randn(2)}},
                    "param_groups": [{"lr": 1e-3, "params": [0]}]}
    torch.save(state, src)
    migrate_checkpoint(src, dst)

    import warnings as w
    with w.catch_warnings():
        w.simplefilter("error")          # a legacy fallback warns; that would fail here
        ck = load_checkpoint(dst)
    assert ck.is_legacy is False


def test_unreadable_optimizer_entries_are_dropped_with_a_warning(tmp_path):
    """A legacy file was unpickled to read, so its optimizer state can hold
    arbitrary objects. Those cannot go into a weights_only-safe file. Dropping
    them is right; dropping them silently is not."""
    from sprayvae.checkpoint import load_checkpoint, migrate_checkpoint

    src, dst = tmp_path / "legacy.pt", tmp_path / "v2.pt"
    state = _legacy_state()
    state["opt"] = {"state": {0: {"exp_avg": torch.randn(2), "weird": _Junk()}},
                    "param_groups": [{"lr": 1e-3, "params": [0]}]}
    torch.save(state, src)
    with pytest.warns(UserWarning, match="optimizer"):
        migrate_checkpoint(src, dst)

    got = load_checkpoint(dst).opt_state
    assert "weird" not in got["state"][0]
    assert torch.allclose(got["state"][0]["exp_avg"], state["opt"]["state"][0]["exp_avg"])
