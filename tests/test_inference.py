"""The inference surface: ask the model a question without rebuilding the world.

Written BEFORE the implementation.

Today, answering "what does a d=0.3 mm spray at Ja=64, Oh=0.011 look like?"
means reproducing forty lines of checkpoint loading, condition normalisation and
decoding from one of the numbered scripts. Every consumer -- a notebook, a REST
handler, a co-author -- re-derives it and can get it subtly wrong.

The riskiest part is not the plumbing, it is the DOMAIN. The validation results
shows a diameter sweep across 0.2-0.4 mm and labels it "an honest
extrapolation/exploration panel, not a validated result", because no experiment
was ever run between those diameters. A deployed model that answers confidently
outside its training range, with no signal that it is extrapolating, is the most
likely way this work gets misused. So that is tested hardest.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sprayvae.checkpoint import ModelConfig, save_checkpoint  # noqa: E402
from sprayvae.model import CVAEEmbed  # noqa: E402

# a compact stand-in for the real training domain (ln Ja, ln Oh, ln d)
COND_MIN = np.array([np.log(50.0), np.log(0.003), np.log(0.2)])
COND_MAX = np.array([np.log(72.0), np.log(0.013), np.log(0.4)])


@pytest.fixture
def ckpt(tmp_path):
    torch.manual_seed(0)
    cfg = ModelConfig(latent_dim=5, embed_dim=16)
    p = tmp_path / "run" / "last.pt"
    save_checkpoint(p, model=CVAEEmbed(5, embed_dim=16), config=cfg, run_name="testrun",
                     epoch=42, cond_mean=(COND_MIN + COND_MAX) / 2,
                     cond_std=np.array([0.3, 0.5, 0.3]),
                     train_exps=[(1, 45), (1, 46)], val_exps=[], hyperparams={"lr": 5e-4},
                     cond_min=COND_MIN, cond_max=COND_MAX)
    return p


# --------------------------------------------------------------- basics

def test_predict_returns_the_requested_number_of_images(ckpt):
    from sprayvae.inference import SprayModel
    out = SprayModel.from_checkpoint(ckpt).predict(ja=60.0, oh=0.008, d_mm=0.3, n=7)
    assert out.images.shape == (7, 128, 128)
    assert out.images.min() >= 0.0 and out.images.max() <= 1.0


def test_predict_is_deterministic_given_a_seed(ckpt):
    from sprayvae.inference import SprayModel
    m = SprayModel.from_checkpoint(ckpt)
    a = m.predict(ja=60.0, oh=0.008, d_mm=0.3, n=4, seed=1)
    b = m.predict(ja=60.0, oh=0.008, d_mm=0.3, n=4, seed=1)
    c = m.predict(ja=60.0, oh=0.008, d_mm=0.3, n=4, seed=2)
    assert np.array_equal(a.images, b.images)
    assert not np.array_equal(a.images, c.images), "different seeds must differ"


def test_prediction_carries_a_width_profile(ckpt):
    """Width is the quantity the paper reports; a prediction that does not
    carry it forces every caller to re-derive it."""
    from sprayvae.inference import SprayModel
    out = SprayModel.from_checkpoint(ckpt).predict(ja=60.0, oh=0.008, d_mm=0.3, n=5, seed=0)
    assert out.z_mm.shape == (128,) and out.width_mm.shape == (5, 128)
    assert out.width_mean_mm.shape == (128,) and out.width_std_mm.shape == (128,)
    assert out.z_mm[0] < out.z_mm[-1], "z axis increases away from the nozzle"


def test_prediction_carries_per_pixel_uncertainty(ckpt):
    from sprayvae.inference import SprayModel
    out = SprayModel.from_checkpoint(ckpt).predict(ja=60.0, oh=0.008, d_mm=0.3, n=6, seed=0)
    assert out.pixel_std.shape == (128, 128) and (out.pixel_std >= 0).all()


def test_prediction_records_what_it_was_asked(ckpt):
    from sprayvae.inference import SprayModel
    out = SprayModel.from_checkpoint(ckpt).predict(ja=60.0, oh=0.008, d_mm=0.3, n=2, seed=0)
    assert out.conditions == {"ja": 60.0, "oh": 0.008, "d_mm": 0.3}
    assert out.run_name == "testrun" and out.n_samples == 2


def test_model_exposes_its_provenance(ckpt):
    from sprayvae.inference import SprayModel
    m = SprayModel.from_checkpoint(ckpt)
    assert m.run_name == "testrun" and m.config.latent_dim == 5
    assert m.meta.epoch == 42 and "testrun" in repr(m)


# ------------------------------------------------------- domain guarding

def test_in_domain_conditions_do_not_warn(ckpt):
    from sprayvae.inference import SprayModel
    m = SprayModel.from_checkpoint(ckpt)
    import warnings as w
    with w.catch_warnings():
        w.simplefilter("error")
        m.predict(ja=60.0, oh=0.008, d_mm=0.3, n=2, seed=0)


@pytest.mark.parametrize("kw,name", [
    (dict(ja=200.0, oh=0.008, d_mm=0.3), "Ja"),
    (dict(ja=60.0, oh=0.5, d_mm=0.3), "Oh"),
    (dict(ja=60.0, oh=0.008, d_mm=1.5), "d"),
])
def test_out_of_domain_conditions_warn_and_name_the_variable(ckpt, kw, name):
    """The validation results: the diameter sweep between 0.2 and 0.4 mm is an
    honest extrapolation, never validated. A deployed model must say so."""
    from sprayvae.inference import SprayModel
    m = SprayModel.from_checkpoint(ckpt)
    with pytest.warns(UserWarning, match=name):
        m.predict(n=2, seed=0, **kw)


def test_extrapolation_is_flagged_on_the_prediction_itself(ckpt):
    """A warning is lost the moment output is written to a file. The flag has
    to travel with the result."""
    from sprayvae.inference import SprayModel
    m = SprayModel.from_checkpoint(ckpt)
    with pytest.warns(UserWarning):
        out = m.predict(ja=200.0, oh=0.008, d_mm=0.3, n=2, seed=0)
    assert out.extrapolating and "Ja" in out.out_of_domain
    ok = m.predict(ja=60.0, oh=0.008, d_mm=0.3, n=2, seed=0)
    assert not ok.extrapolating and ok.out_of_domain == []


def test_domain_can_be_enforced_rather_than_warned(ckpt):
    from sprayvae.inference import SprayModel
    m = SprayModel.from_checkpoint(ckpt)
    with pytest.raises(ValueError, match="outside"):
        m.predict(ja=200.0, oh=0.008, d_mm=0.3, n=2, seed=0, strict_domain=True)


def test_a_checkpoint_without_a_recorded_domain_says_so(tmp_path):
    """Legacy checkpoints carry no domain. Silently skipping the check would be
    the worst option: no warning, and no way to tell that none was possible."""
    from sprayvae.inference import SprayModel
    cfg = ModelConfig(latent_dim=3, embed_dim=8)
    p = tmp_path / "nodomain" / "last.pt"
    save_checkpoint(p, model=CVAEEmbed(3, embed_dim=8), config=cfg, run_name="nd",
                     epoch=0, cond_mean=np.zeros(3), cond_std=np.ones(3),
                     train_exps=[], val_exps=[], hyperparams={})
    m = SprayModel.from_checkpoint(p)
    assert m.domain is None
    with pytest.warns(UserWarning, match="no recorded training domain"):
        out = m.predict(ja=60.0, oh=0.008, d_mm=0.3, n=2, seed=0)
    assert out.domain_checked is False


# ------------------------------------------------------ input validation

@pytest.mark.parametrize("kw", [
    dict(ja=-1.0, oh=0.008, d_mm=0.3),
    dict(ja=60.0, oh=0.0, d_mm=0.3),
    dict(ja=60.0, oh=0.008, d_mm=-0.3),
])
def test_non_physical_inputs_are_rejected(ckpt, kw):
    """The conditioning is logarithmic, so a non-positive input is not merely
    out of range -- it has no representation at all."""
    from sprayvae.inference import SprayModel
    with pytest.raises(ValueError, match="positive"):
        SprayModel.from_checkpoint(ckpt).predict(n=2, **kw)


def test_zero_samples_is_rejected(ckpt):
    from sprayvae.inference import SprayModel
    with pytest.raises(ValueError, match="n"):
        SprayModel.from_checkpoint(ckpt).predict(ja=60.0, oh=0.008, d_mm=0.3, n=0)


# ----------------------------------------------------------- convenience

def test_load_model_finds_a_run_by_name(ckpt, monkeypatch):
    import sprayvae.inference as inf
    monkeypatch.setattr(inf, "CHECKPOINTS_DIR", str(ckpt.parent.parent))
    m = inf.load_model("run")
    assert m.run_name == "testrun"


def test_load_model_error_names_the_available_runs(ckpt, monkeypatch):
    import sprayvae.inference as inf
    monkeypatch.setattr(inf, "CHECKPOINTS_DIR", str(ckpt.parent.parent))
    with pytest.raises(FileNotFoundError, match="run"):
        inf.load_model("does_not_exist")


def test_predict_many_evaluates_a_batch_of_conditions(ckpt):
    from sprayvae.inference import SprayModel
    m = SprayModel.from_checkpoint(ckpt)
    outs = m.predict_many([dict(ja=55.0, oh=0.005, d_mm=0.2),
                            dict(ja=65.0, oh=0.010, d_mm=0.3)], n=3, seed=0)
    assert len(outs) == 2 and all(o.images.shape == (3, 128, 128) for o in outs)
    assert outs[0].conditions["ja"] == 55.0


# ------------------------------------------- asking in physical units

# The ckpt fixture's domain covers Ja 50-72, Oh 0.003-0.013, d 0.2-0.4 mm.
# b1_n45 (T=261.4 K, Pamb=0.1 MPa, d=0.2 mm -> Ja=56.8, Oh=0.00315) sits inside
# it, so these tests exercise the conversion rather than the domain warning.
IN_DOMAIN = dict(T_K=261.4, Pamb_MPa=0.1, d_mm=0.2)


def test_predict_from_conditions_matches_the_equivalent_nondimensional_call(ckpt):
    """The physical-units entry point must be a pure change of variables, not a
    second code path that can drift from predict()."""
    pytest.importorskip("CoolProp")
    from sprayvae.conditions import to_nondimensional
    from sprayvae.inference import SprayModel
    m = SprayModel.from_checkpoint(ckpt)
    c = to_nondimensional(**IN_DOMAIN)
    a = m.predict_from_conditions(n=4, seed=3, **IN_DOMAIN)
    b = m.predict(ja=c["Ja_PZ"], oh=c["Oh"], d_mm=IN_DOMAIN["d_mm"], n=4, seed=3)
    assert np.array_equal(a.images, b.images)


def test_predict_from_conditions_records_the_physical_condition(ckpt):
    """A .npz written from a sweep has to say what T and P produced it, or the
    conversion has to be redone by hand to interpret the file."""
    pytest.importorskip("CoolProp")
    from sprayvae.inference import SprayModel
    out = SprayModel.from_checkpoint(ckpt).predict_from_conditions(n=2, seed=0, **IN_DOMAIN)
    assert out.physical["T_K"] == pytest.approx(261.4)
    assert out.physical["Pamb_MPa"] == pytest.approx(0.1)
    assert out.physical["Superheat_K"] > 0
    assert out.conditions["ja"] == pytest.approx(56.80358666, rel=1e-6)
    assert out.conditions["oh"] == pytest.approx(0.00314599898, rel=1e-6)


def test_predict_leaves_physical_unset_when_asked_nondimensionally(ckpt):
    """Not knowing the physical condition is different from guessing one: the
    (Ja, Oh, d) entry point genuinely does not know Pamb."""
    from sprayvae.inference import SprayModel
    out = SprayModel.from_checkpoint(ckpt).predict(ja=60.0, oh=0.008, d_mm=0.3, n=2, seed=0)
    assert out.physical is None


def test_predict_from_conditions_refuses_a_subcooled_condition(ckpt):
    """Below Tsat there is no superheat, Ja_PZ is negative and ln(Ja) -- what
    the network actually consumes -- does not exist. Refuse in physical terms,
    where the user can act on it, not with a log-domain error."""
    pytest.importorskip("CoolProp")
    from sprayvae.inference import SprayModel
    m = SprayModel.from_checkpoint(ckpt)
    with pytest.raises(ValueError, match="superheat"):
        m.predict_from_conditions(T_K=235.0, Pamb_MPa=0.1, d_mm=0.3, n=2)


def test_predict_from_conditions_still_guards_the_training_domain(ckpt):
    """The conversion must not become a way around the extrapolation check."""
    pytest.importorskip("CoolProp")
    from sprayvae.inference import SprayModel
    m = SprayModel.from_checkpoint(ckpt)
    with pytest.raises(ValueError, match="training domain"):
        # d = 0.4 mm drops Oh to ~0.0023, below the fixture domain's 0.003
        m.predict_from_conditions(T_K=261.4, Pamb_MPa=0.1, d_mm=0.4,
                                   n=2, strict_domain=True)


def test_predict_from_conditions_accepts_mass_flow_without_using_it(ckpt):
    """mdot buys We/Re for the record; it cannot move the conditioning vector,
    and a caller supplying it must not get a different spray."""
    pytest.importorskip("CoolProp")
    from sprayvae.inference import SprayModel
    m = SprayModel.from_checkpoint(ckpt)
    a = m.predict_from_conditions(n=3, seed=1, **IN_DOMAIN)
    b = m.predict_from_conditions(n=3, seed=1, mdot_g_min=30.55, **IN_DOMAIN)
    assert np.array_equal(a.images, b.images)
    assert a.physical["We"] is None and b.physical["We"] > 0


# --------------------------------------- distance to the nearest measurement

# Two tight clusters at opposite corners of the fixture's box. Everything
# between them is INSIDE the box and nowhere near a measurement -- which is the
# whole reason a box is not enough.
CLUSTERED = np.log(np.array([[50.0, 0.0030, 0.2], [51.0, 0.0031, 0.2],
                             [72.0, 0.0130, 0.4], [71.0, 0.0128, 0.4]]))
CLUSTER_EXPS = [(1, 45), (1, 46), (2, 10), (2, 11)]


@pytest.fixture
def ckpt_pts(tmp_path):
    torch.manual_seed(0)
    cfg = ModelConfig(latent_dim=5, embed_dim=16)
    p = tmp_path / "runpts" / "last.pt"
    save_checkpoint(p, model=CVAEEmbed(5, embed_dim=16), config=cfg,
                     run_name="ptsrun", epoch=1,
                     cond_mean=(COND_MIN + COND_MAX) / 2,
                     cond_std=np.array([0.3, 0.5, 0.3]),
                     train_exps=CLUSTER_EXPS, val_exps=[], hyperparams={},
                     cond_min=COND_MIN, cond_max=COND_MAX, cond_points=CLUSTERED)
    return p


def test_a_measured_condition_scores_zero_distance(ckpt_pts):
    from sprayvae.inference import SprayModel
    out = SprayModel.from_checkpoint(ckpt_pts).predict(ja=50.0, oh=0.0030, d_mm=0.2,
                                                        n=2, seed=0)
    assert out.domain_distance == pytest.approx(0.0)
    assert out.gap_ratio == pytest.approx(0.0)
    assert out.nearest_experiment == (1, 45)


def test_a_condition_inside_the_box_but_far_from_the_data_warns(ckpt_pts):
    """THE POINT OF THE WHOLE MODULE. Ja=60, Oh=0.0062, d=0.3 is comfortably
    within Ja 50-72, Oh 0.003-0.013, d 0.2-0.4 -- the box waves it through --
    and it sits in the void between the two clusters."""
    from sprayvae.inference import SprayModel
    m = SprayModel.from_checkpoint(ckpt_pts)
    with pytest.warns(UserWarning, match="further from"):
        out = m.predict(ja=60.0, oh=0.0062, d_mm=0.3, n=2, seed=0)
    assert out.extrapolating is False, "the box check must still say it is inside"
    assert out.gap_ratio > 1.0
    assert out.nearest_experiment in (tuple(e) for e in CLUSTER_EXPS)


def test_strict_domain_refuses_a_far_condition_the_box_allows(ckpt_pts):
    from sprayvae.inference import SprayModel
    m = SprayModel.from_checkpoint(ckpt_pts)
    with pytest.raises(ValueError, match="further from"):
        m.predict(ja=60.0, oh=0.0062, d_mm=0.3, n=2, strict_domain=True)


def test_a_nearby_condition_does_not_warn(ckpt_pts):
    """Guards against a check that simply always fires."""
    import warnings as w
    from sprayvae.inference import SprayModel
    m = SprayModel.from_checkpoint(ckpt_pts)
    with w.catch_warnings():
        w.simplefilter("error")
        out = m.predict(ja=50.5, oh=0.00305, d_mm=0.2, n=2, seed=0)
    assert 0 < out.gap_ratio <= 1.0


def test_a_checkpoint_without_points_reports_unknown_not_fine(ckpt):
    """Schema v1 and legacy files never recorded the conditions. Absent must
    read as absent -- a 0.0 here would say "as close as a real experiment"."""
    from sprayvae.inference import SprayModel
    out = SprayModel.from_checkpoint(ckpt).predict(ja=60.0, oh=0.008, d_mm=0.3,
                                                    n=2, seed=0)
    assert out.domain_distance is None and out.gap_ratio is None
    assert out.nearest_experiment is None
