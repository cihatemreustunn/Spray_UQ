"""Physical conditions <-> the nondimensional groups the model is conditioned on.

Written BEFORE the implementation.

The CVAE is conditioned on (ln Ja_PZ, ln Oh, ln d). Nobody runs an experiment by
dialling in a Jakob number: they set a temperature, an ambient pressure and a
nozzle. Leaving the conversion to the user is how `--oh 0.011` -- a value 3.4x
above anything in the training set -- ends up on a command line and produces two
vertical stripes that look nothing like a spray.

Reading Models/widthcorrelation/05a*_nondimensional*.py closely gives a stronger
result than "add a convenience wrapper". Ja_PZ and Oh depend ONLY on (T, Pamb)
and (T, d):

    Oh    = mu(T) / sqrt(rho_l(T) * sigma(T) * d)
    Ja_PZ = rho_l(T) * cp(T) * (T - Tsat(Pamb)) / (rho_v(Tsat(Pamb)) * L(T))

Mass flow and injection pressure never enter. The conditioning vector is
therefore a map from exactly three physical numbers, (T, Pamb, d), and on the
branch where Oh is monotone in T it is a BIJECTION -- so the nondimensional
numbers ARE revertible, to T and Pamb. mdot and Pinj are not recoverable
because they were never in the map to begin with; that is a property of the
conditioning, not a limitation of the inversion.

Both directions are pinned against Models/cvae/output/nondim_full.csv, which
was produced by the 05a scripts. If a CoolProp upgrade ever moves ammonia's
property correlations, these tests fail loudly rather than silently shifting
what the model thinks a condition means.
"""
import os
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("CoolProp", reason="CoolProp provides the ammonia properties")
pytest.importorskip("scipy", reason="scipy.optimize provides the 1-D root find")

from sprayvae.paths import NONDIM_CSV  # noqa: E402


@pytest.fixture(scope="module")
def nd():
    if not os.path.exists(NONDIM_CSV):
        pytest.skip("needs the experimental condition table (not distributed)")
    df = pd.read_csv(NONDIM_CSV)
    assert len(df) > 50, "the pinning set should be the full experiment table"
    return df


# ----------------------------------------------------- forward: T,P,d -> Ja,Oh

def test_forward_map_reproduces_every_stored_experiment(nd):
    """The whole point: one implementation, agreeing with the pipeline that
    produced the numbers the model was trained on."""
    from sprayvae.conditions import to_nondimensional
    for r in nd.itertuples():
        got = to_nondimensional(T_K=r.T_K, Pamb_MPa=r.Pamb_MPa, d_mm=r.d_mm)
        for key, stored in (("Ja_PZ", r.Ja_PZ), ("Oh", r.Oh),
                            ("Superheat_K", r.Superheat_K), ("Rp", r.Rp)):
            assert got[key] == pytest.approx(stored, rel=1e-9), \
                f"b{r.batch} n{r.exp}: {key} {got[key]!r} != stored {stored!r}"


def test_forward_map_reproduces_the_flow_groups_when_mass_flow_is_given(nd):
    """We/Re/v need mdot; they are not part of the conditioning but users have
    them, and a second implementation of them is a second thing to get wrong."""
    from sprayvae.conditions import to_nondimensional
    for r in nd.itertuples():
        got = to_nondimensional(T_K=r.T_K, Pamb_MPa=r.Pamb_MPa, d_mm=r.d_mm,
                                mdot_g_min=r.mdot_g_min)
        for key, stored in (("v_m_s", r.v_m_s), ("We", r.We),
                            ("Re", r.Re), ("DR", r.DR)):
            assert got[key] == pytest.approx(stored, rel=1e-9), \
                f"b{r.batch} n{r.exp}: {key}"


def test_flow_groups_are_absent_rather_than_wrong_without_mass_flow():
    from sprayvae.conditions import to_nondimensional
    got = to_nondimensional(T_K=265.0, Pamb_MPa=0.1, d_mm=0.3)
    for key in ("v_m_s", "We", "Re"):
        assert got[key] is None, f"{key} must be None, not a guess, without mdot"


# ------------------------------------------- the structural claim, tested

def test_mass_flow_cannot_change_the_conditioning_vector():
    """If this ever fails, the model's inputs have started depending on mdot and
    the inversion below is no longer well posed."""
    from sprayvae.conditions import to_nondimensional
    a = to_nondimensional(T_K=265.0, Pamb_MPa=0.1, d_mm=0.3, mdot_g_min=6.0)
    b = to_nondimensional(T_K=265.0, Pamb_MPa=0.1, d_mm=0.3, mdot_g_min=40.0)
    assert a["Ja_PZ"] == b["Ja_PZ"] and a["Oh"] == b["Oh"]
    assert a["We"] != b["We"], "We does depend on mdot -- guards a trivial pass"


def test_ohnesorge_ignores_ambient_pressure():
    from sprayvae.conditions import to_nondimensional
    a = to_nondimensional(T_K=265.0, Pamb_MPa=0.10, d_mm=0.3)
    b = to_nondimensional(T_K=265.0, Pamb_MPa=0.22, d_mm=0.3)
    assert a["Oh"] == b["Oh"]
    assert a["Ja_PZ"] != b["Ja_PZ"]


def test_jakob_ignores_nozzle_diameter():
    from sprayvae.conditions import to_nondimensional
    a = to_nondimensional(T_K=265.0, Pamb_MPa=0.1, d_mm=0.2)
    b = to_nondimensional(T_K=265.0, Pamb_MPa=0.1, d_mm=0.4)
    assert a["Ja_PZ"] == b["Ja_PZ"]
    assert a["Oh"] != b["Oh"]


# ----------------------------------------------------- inverse: Ja,Oh,d -> T,P

def test_inverse_recovers_every_stored_experiment(nd):
    """The revertibility claim, checked on real conditions rather than a
    self-consistent round trip of the implementation's own numbers."""
    from sprayvae.conditions import from_nondimensional
    for r in nd.itertuples():
        got = from_nondimensional(Ja_PZ=r.Ja_PZ, Oh=r.Oh, d_mm=r.d_mm)
        assert got["T_K"] == pytest.approx(r.T_K, abs=1e-6), f"b{r.batch} n{r.exp}: T"
        assert got["Pamb_MPa"] == pytest.approx(r.Pamb_MPa, abs=1e-9), \
            f"b{r.batch} n{r.exp}: Pamb"


def test_inverse_does_not_claim_to_recover_mass_flow(nd):
    """mdot never entered the map, so returning a value for it would be a lie."""
    from sprayvae.conditions import from_nondimensional
    got = from_nondimensional(Ja_PZ=56.8, Oh=0.00315, d_mm=0.2)
    assert "mdot_g_min" not in got and "Pinj_MPa" not in got


@pytest.mark.parametrize("T", [255.0, 262.5, 270.0, 277.0])
@pytest.mark.parametrize("Pamb", [0.10, 0.14, 0.20])
@pytest.mark.parametrize("d", [0.2, 0.3, 0.4])
def test_forward_then_inverse_is_the_identity(T, Pamb, d):
    from sprayvae.conditions import to_nondimensional, from_nondimensional
    fwd = to_nondimensional(T_K=T, Pamb_MPa=Pamb, d_mm=d)
    back = from_nondimensional(Ja_PZ=fwd["Ja_PZ"], Oh=fwd["Oh"], d_mm=d)
    assert back["T_K"] == pytest.approx(T, abs=1e-6)
    assert back["Pamb_MPa"] == pytest.approx(Pamb, abs=1e-9)


# ------------------------------------------- where the bijection stops holding

def test_ohnesorge_is_monotone_over_the_supported_temperature_bracket():
    """The inversion solves Oh(T) = Oh by bisection, which is only single-valued
    while Oh is monotone. Ammonia's Oh has a minimum near 328 K (surface tension
    collapsing towards the critical point at 405 K), so the bracket must stay
    below it. This test is what stops someone widening T_BRACKET carelessly."""
    from sprayvae.conditions import T_BRACKET, to_nondimensional
    lo, hi = T_BRACKET
    assert hi < 328.0, "bracket must not reach the Oh minimum"
    Ts = np.linspace(lo, hi, 200)
    oh = np.array([to_nondimensional(T_K=T, Pamb_MPa=0.1, d_mm=0.3)["Oh"] for T in Ts])
    assert np.all(np.diff(oh) < 0), "Oh must be strictly decreasing in T on the bracket"


def test_inverse_refuses_an_unreachable_ohnesorge():
    """Better a named refusal than a silent wrong root or a bisection crash."""
    from sprayvae.conditions import from_nondimensional
    with pytest.raises(ValueError, match="Oh"):
        from_nondimensional(Ja_PZ=60.0, Oh=0.05, d_mm=0.3)      # far too viscous
    with pytest.raises(ValueError, match="Oh"):
        from_nondimensional(Ja_PZ=60.0, Oh=1e-5, d_mm=0.3)      # far too thin


def test_inverse_refuses_an_unreachable_jakob():
    from sprayvae.conditions import from_nondimensional
    with pytest.raises(ValueError, match="Ja"):
        from_nondimensional(Ja_PZ=1e7, Oh=0.0028, d_mm=0.3)


# ---------------------------------------------------------- input validation

@pytest.mark.parametrize("kw", [
    dict(T_K=0.0, Pamb_MPa=0.1, d_mm=0.3),
    dict(T_K=265.0, Pamb_MPa=-0.1, d_mm=0.3),
    dict(T_K=265.0, Pamb_MPa=0.1, d_mm=0.0),
    dict(T_K=np.nan, Pamb_MPa=0.1, d_mm=0.3),
])
def test_forward_rejects_impossible_inputs(kw):
    from sprayvae.conditions import to_nondimensional
    with pytest.raises(ValueError):
        to_nondimensional(**kw)


def test_forward_rejects_a_temperature_outside_the_property_bracket():
    from sprayvae.conditions import to_nondimensional
    with pytest.raises(ValueError, match="T_K"):
        to_nondimensional(T_K=500.0, Pamb_MPa=0.1, d_mm=0.3)


def test_subcooled_conditions_are_reported_not_silently_signed():
    """T below Tsat(Pamb) is not superheated: Ja_PZ goes negative and ln(Ja) --
    what the model actually consumes -- does not exist. The physics function
    stays honest and returns the negative value; refusing is the caller's job,
    tested at the inference boundary."""
    from sprayvae.conditions import to_nondimensional
    got = to_nondimensional(T_K=235.0, Pamb_MPa=0.1, d_mm=0.3)
    assert got["Superheat_K"] < 0 and got["Ja_PZ"] < 0
    assert got["is_superheated"] is False


def test_superheated_conditions_are_flagged_as_such(nd):
    from sprayvae.conditions import to_nondimensional
    r = nd.iloc[0]
    got = to_nondimensional(T_K=r.T_K, Pamb_MPa=r.Pamb_MPa, d_mm=r.d_mm)
    assert got["is_superheated"] is True


# ------------------------------------------------------------------ mechanics

def test_property_lookups_are_cached():
    """One prediction sweep evaluates the same T many times; CoolProp calls are
    the expensive part of an otherwise trivial function."""
    from sprayvae.conditions import saturation_properties
    saturation_properties(265.0)
    before = saturation_properties.cache_info().hits
    saturation_properties(265.0)
    assert saturation_properties.cache_info().hits == before + 1


def test_the_forward_signature_does_not_admit_injection_pressure():
    """Pinj is recorded in the data and is NOT part of either group. Accepting
    it would imply it mattered."""
    import inspect
    from sprayvae.conditions import to_nondimensional
    params = set(inspect.signature(to_nondimensional).parameters)
    assert params == {"T_K", "Pamb_MPa", "d_mm", "mdot_g_min"}


# ------------------------------------------- the pieces the inversion is built from

def test_temperature_from_oh_is_the_first_half_of_the_inversion(nd):
    """Oh fixes T on its own, given d. Exposed separately because the domain
    reporting wants a temperature without having to invent a Jakob number."""
    from sprayvae.conditions import temperature_from_oh
    for r in nd.itertuples():
        assert temperature_from_oh(r.Oh, r.d_mm) == pytest.approx(r.T_K, abs=1e-6)


def test_ambient_pressure_from_ja_is_the_second_half(nd):
    from sprayvae.conditions import ambient_pressure_from_ja
    for r in nd.itertuples():
        assert ambient_pressure_from_ja(r.Ja_PZ, r.T_K) == pytest.approx(
            r.Pamb_MPa, abs=1e-9)


def test_achievable_oh_range_brackets_the_real_experiments(nd):
    """Every experiment must lie inside the range its own diameter admits --
    otherwise the bracket is wrong, not the data."""
    from sprayvae.conditions import achievable_oh_range
    for r in nd.itertuples():
        lo, hi = achievable_oh_range(r.d_mm)
        assert lo <= r.Oh <= hi, f"b{r.batch} n{r.exp}: Oh={r.Oh} outside [{lo}, {hi}]"


def test_achievable_oh_range_shrinks_with_diameter():
    """Oh ~ 1/sqrt(d): a wider nozzle can never reach the Oh a narrow one can."""
    from sprayvae.conditions import achievable_oh_range
    small, large = achievable_oh_range(0.2), achievable_oh_range(0.4)
    assert large[1] < small[1] and large[0] < small[0]


def test_the_recorded_domain_box_has_unrealizable_corners():
    """A LOAD-BEARING FACT, not a quirk. The training domain is stored as a
    per-axis box: Ja 20.83-92.59, Oh 0.002105-0.003195, d 0.2-0.4 mm. Its Oh
    minimum comes from the d=0.4 experiments and its maximum from the d=0.2
    ones, so the corner (Oh=0.002105, d=0.2) is not merely unobserved -- NO
    ammonia state produces it. The box therefore admits conditions that cannot
    physically exist, which is why an axis-aligned check is not a sufficient
    validity criterion and the nearest-neighbour work is next."""
    from sprayvae.conditions import achievable_oh_range
    box_oh_lo, box_oh_hi = 0.0021049, 0.0031946
    assert achievable_oh_range(0.2)[0] > box_oh_lo, "Oh floor unreachable at d=0.2"
    assert achievable_oh_range(0.4)[1] < box_oh_hi, "Oh ceiling unreachable at d=0.4"


# ------------------------------------------- how the domain gets reported

def test_info_reports_an_unreachable_domain_end_as_open_not_as_a_bound(capsys):
    """The regression this guards: inverting the box corner naively printed
    "d=0.2 mm : T 259.1 to 320.0 K". 320 K is the property bracket's edge, not
    anything the experiments support -- the real d=0.2 experiments span 259-277
    K. Reporting it as a range overstates the domain by 43 K."""
    from sprayvae.__main__ import _print_physical_domain
    lo = np.array([20.833, 0.0021049, 0.2])
    hi = np.array([92.592, 0.0031946, 0.4])
    _print_physical_domain(lo, hi)
    out = capsys.readouterr().out
    assert "320.0 K" not in out, "must not print the bracket edge as a bound"
    assert "T >= 259.1 K" in out and "open above" in out
    assert "T <= 270.6 K" in out and "open below" in out
    assert "per-axis box" in out, "the caveat is the point of the whole block"


def test_info_reports_a_fully_reachable_domain_as_a_closed_range(capsys):
    """A domain whose Oh interval is reachable at its diameter should still
    print a real range -- otherwise the test above passes for the wrong reason."""
    from sprayvae.__main__ import _print_physical_domain
    from sprayvae.conditions import achievable_oh_range
    oh_lo, oh_hi = achievable_oh_range(0.3)
    span = oh_hi - oh_lo
    lo = np.array([40.0, oh_lo + 0.25 * span, 0.3])
    hi = np.array([70.0, oh_hi - 0.25 * span, 0.3])
    _print_physical_domain(lo, hi)
    out = capsys.readouterr().out
    assert "open above" not in out and "open below" not in out
    assert "Pamb" in out and " to " in out


def test_a_missing_optional_dependency_exits_cleanly(monkeypatch, capsys):
    """--T/--Pamb needs CoolProp; the rest of the CLI does not. An environment
    without it got a 25-line traceback whose only actionable line was the last.
    A missing dependency is a user error like any other: one stderr line, exit 2.
    """
    from sprayvae import __main__ as cli

    def boom(_args):
        raise ImportError("sprayvae.conditions needs CoolProp for ammonia properties")

    monkeypatch.setattr(cli, "_cmd_predict", boom)
    code = cli.main(["predict", "--T", "261.4", "--Pamb", "0.1", "--d", "0.2"])
    assert code == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "CoolProp" in err
    assert "Traceback" not in err
