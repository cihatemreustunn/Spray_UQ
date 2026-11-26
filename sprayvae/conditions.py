"""Physical conditions <-> the nondimensional groups the model consumes.

    from sprayvae.conditions import to_nondimensional, from_nondimensional
    to_nondimensional(T_K=265.0, Pamb_MPa=0.10, d_mm=0.30)["Ja_PZ"]   # 64.4
    from_nondimensional(Ja_PZ=64.4, Oh=0.00263, d_mm=0.30)            # T, Pamb back

WHY THIS EXISTS
---------------
The CVAE is conditioned on (ln Ja_PZ, ln Oh, ln d). Nobody sets up a rig by
dialling in a Jakob number; they set a temperature, an ambient pressure and a
nozzle. Leaving the conversion to the user is how `--oh 0.011` -- 3.4x above
anything in the training set -- reaches a command line and produces two vertical
stripes that look nothing like a spray.

Until now the forward map existed only inside three near-identical numbered
scripts (Models/widthcorrelation/05a, 05a2, 05a3), as a loop body rather than a
function. This module is that loop body, lifted out and pinned by
tests/test_conditions.py against every row of the table those scripts produced,
so there is one implementation rather than four.

REVERTIBILITY -- THE USEFUL SURPRISE
------------------------------------
Reading 05a closely gives a stronger result than "add a wrapper". Ja_PZ and Oh
depend only on (T, Pamb) and (T, d):

    Oh    = mu(T) / sqrt(rho_l(T) * sigma(T) * d)
    Ja_PZ = rho_l(T) * cp(T) * (T - Tsat(Pamb)) / (rho_v(Tsat(Pamb)) * L(T))

Mass flow and injection pressure never enter either group. So the conditioning
vector is the image of exactly three physical numbers, (T, Pamb, d) -- and since
Oh is strictly monotone in T below ammonia's Oh minimum, and Ja_PZ strictly
monotone in Pamb, the map is a BIJECTION there. Two nested one-dimensional
bisections invert it exactly (round-trip error ~1e-10 K on all 58 experiments).

So the answer to "are the nondimensional numbers revertible?" is yes, to T and
Pamb. mdot and Pinj are NOT recoverable -- not because the inversion is weak,
but because they were never in the map. That is a real statement about the
model: two experiments differing only in mass flow are, to this network, the
same condition. It belongs in the paper, not in a docstring alone.

WHERE THE BIJECTION STOPS
-------------------------
Ammonia's Ohnesorge number has a minimum near 328 K, where surface tension is
collapsing towards the critical point (405.4 K). Above it, Oh rises again and a
given Oh has two roots. T_BRACKET deliberately stops below that minimum:
inverting into 330 K ammonia is not a spray-rig condition, and returning the
wrong root silently would be worse than refusing. A test asserts the bracket
stays below the turning point so it cannot be widened by accident.
"""
from functools import lru_cache

import numpy as np

try:
    from CoolProp.CoolProp import PropsSI
except ImportError as _exc:                                    # pragma: no cover
    raise ImportError(
        "sprayvae.conditions needs CoolProp for ammonia properties "
        "(`pip install CoolProp`, and it is in requirements.txt). The rest of "
        "the package does not, which is why this import is local to this module."
    ) from _exc

FLUID = "Ammonia"

#: Temperature range over which the property lookups and the inversion are
#: claimed valid. The upper end is set by the Oh minimum near 328 K (see the
#: module docstring), not by CoolProp, which is happy up to 405.4 K.
T_BRACKET = (230.0, 320.0)

#: Ammonia's triple point is ~6060 Pa; below it the saturation lookup has no
#: liquid branch. The inversion searches ambient pressure above this.
PAMB_MIN_MPa = 0.0062

_RTOL = 4 * np.finfo(float).eps          # scipy's floor for brentq


def _positive(name, value):
    v = float(value)
    if not np.isfinite(v) or v <= 0:
        raise ValueError(f"{name}={value!r} must be positive and finite")
    return v


@lru_cache(maxsize=4096)
def saturation_properties(T_K):
    """Saturated ammonia properties at T, exactly as the 05a scripts query them.

    Cached because a prediction sweep evaluates the same handful of temperatures
    repeatedly and the CoolProp calls dominate an otherwise trivial function.
    """
    T = _positive("T_K", T_K)
    lo, hi = T_BRACKET
    if not (lo <= T <= hi):
        raise ValueError(
            f"T_K={T!r} is outside the supported bracket [{lo}, {hi}] K. The "
            f"upper end stops below ammonia's Ohnesorge minimum (~328 K) so the "
            f"inverse map stays single-valued; see sprayvae.conditions.")
    return dict(
        rho_l=PropsSI("D", "T", T, "Q", 0, FLUID),
        cp=PropsSI("C", "T", T, "Q", 0, FLUID),
        L=PropsSI("H", "T", T, "Q", 1, FLUID) - PropsSI("H", "T", T, "Q", 0, FLUID),
        Psat_Pa=PropsSI("P", "T", T, "Q", 0, FLUID),
        mu=PropsSI("V", "T", T, "Q", 0, FLUID),
        sigma=PropsSI("I", "T", T, "Q", 0, FLUID),
        rho_v=PropsSI("D", "T", T, "Q", 1, FLUID),
    )


@lru_cache(maxsize=4096)
def _ambient_saturation(Pamb_Pa):
    """(Tsat, rho_v at Tsat) for the ambient pressure the jet discharges into."""
    Tsat = PropsSI("T", "P", Pamb_Pa, "Q", 0, FLUID)
    return Tsat, PropsSI("D", "T", Tsat, "Q", 1, FLUID)


def to_nondimensional(T_K, Pamb_MPa, d_mm, mdot_g_min=None):
    """Nondimensional groups for one experimental condition.

    T_K, Pamb_MPa, d_mm fix the two groups the model is conditioned on. Mass
    flow is optional and buys only the flow groups (v, We, Re) -- it cannot
    change Ja_PZ or Oh, which is what makes the inverse well posed. Injection
    pressure is not a parameter at all: it enters neither group, so accepting it
    would imply it mattered.

    Superheat is reported honestly rather than refused: a subcooled condition
    returns a negative Ja_PZ and `is_superheated=False`, and it is the caller
    reaching for ln(Ja) -- SprayModel.predict_from_conditions -- that raises.
    """
    T = _positive("T_K", T_K)
    Pamb = _positive("Pamb_MPa", Pamb_MPa) * 1e6
    d = _positive("d_mm", d_mm) * 1e-3

    p = saturation_properties(T)
    Tsat, rho_v_amb = _ambient_saturation(Pamb)
    dT = T - Tsat

    out = dict(
        T_K=T, Pamb_MPa=Pamb / 1e6, d_mm=d * 1e3,
        Superheat_K=dT,
        is_superheated=bool(dT > 0),
        Rp=p["Psat_Pa"] / Pamb,
        Ja=p["rho_l"] * p["cp"] * dT / (p["rho_v"] * p["L"]),
        Ja_classic=p["cp"] * dT / p["L"],
        Ja_PZ=p["rho_l"] * p["cp"] * dT / (rho_v_amb * p["L"]),
        DR=p["rho_l"] / rho_v_amb,
        Oh=p["mu"] / np.sqrt(p["rho_l"] * p["sigma"] * d),
        v_m_s=None, We=None, Re=None, mdot_g_min=None,
    )
    if mdot_g_min is not None:
        mdot = _positive("mdot_g_min", mdot_g_min)
        v = (mdot / 1000 / 60) / (p["rho_l"] * np.pi / 4 * d ** 2)
        out.update(mdot_g_min=mdot, v_m_s=v,
                   We=p["rho_l"] * v ** 2 * d / p["sigma"],
                   Re=p["rho_l"] * v * d / p["mu"])
    return out


@lru_cache(maxsize=256)
def achievable_oh_range(d_mm):
    """(min, max) Ohnesorge number any ammonia state can produce at this nozzle.

    Oh = mu/sqrt(rho*sigma*d) is a property curve, not a free parameter: at a
    given diameter it can only take the values the fluid allows over T_BRACKET.
    This is what makes the recorded training domain -- stored as an axis-aligned
    box -- weaker than it looks. Its Oh floor comes from the d=0.4 mm
    experiments and its ceiling from the d=0.2 mm ones, so the box's corners
    include (low Oh, small d) combinations that no temperature can realise.
    """
    d = _positive("d_mm", d_mm)
    lo, hi = T_BRACKET
    # Oh is strictly decreasing in T on the bracket, so the ends are the extremes.
    return (to_nondimensional(T_K=hi, Pamb_MPa=0.1, d_mm=d)["Oh"],
            to_nondimensional(T_K=lo, Pamb_MPa=0.1, d_mm=d)["Oh"])


def temperature_from_oh(Oh, d_mm):
    """Liquid temperature implied by an Ohnesorge number at a given diameter.

    Half of the inversion, exposed on its own because Oh fixes T without any
    reference to Ja -- so the domain reporting can state a temperature range
    without inventing a Jakob number to go with it.
    """
    from scipy.optimize import brentq

    oh = _positive("Oh", Oh)
    d = _positive("d_mm", d_mm)
    oh_lo, oh_hi = achievable_oh_range(d)
    if not (oh_lo <= oh <= oh_hi):
        raise ValueError(
            f"Oh={oh:.6g} is unreachable for d={d:g} mm: over T in "
            f"[{T_BRACKET[0]}, {T_BRACKET[1]}] K ammonia spans Oh in "
            f"[{oh_lo:.6g}, {oh_hi:.6g}]. Check the value -- the training set "
            f"spans roughly 0.0021 (at d=0.4) to 0.0032 (at d=0.2).")
    def residual(T):
        return to_nondimensional(T_K=T, Pamb_MPa=0.1, d_mm=d)["Oh"] - oh

    return brentq(residual, *T_BRACKET, xtol=1e-12, rtol=_RTOL)


def ambient_pressure_from_ja(Ja_PZ, T_K):
    """Ambient pressure implied by a Jakob number at a known temperature.

    The other half. Ja_PZ falls monotonically as Pamb rises towards Psat(T),
    where the superheat -- and so Ja -- reaches zero.
    """
    from scipy.optimize import brentq

    ja = _positive("Ja_PZ", Ja_PZ)
    T = _positive("T_K", T_K)
    p_lo = PAMB_MIN_MPa
    p_hi = saturation_properties(T)["Psat_Pa"] / 1e6 * (1 - 1e-12)
    if p_lo >= p_hi:                                          # pragma: no cover
        raise ValueError(f"no superheated ambient pressure exists at T={T:.3f} K")
    def ja_of(P):
        # d is irrelevant to Ja_PZ; 1.0 mm is a placeholder for the lookup.
        return to_nondimensional(T_K=T, Pamb_MPa=P, d_mm=1.0)["Ja_PZ"]

    ja_max = ja_of(p_lo)
    if ja > ja_max:
        raise ValueError(
            f"Ja_PZ={ja:.6g} is unreachable at T={T:.2f} K: the largest superheat "
            f"available down to Pamb={p_lo:g} MPa gives Ja_PZ={ja_max:.6g}. The "
            f"training set spans roughly 21 to 93.")
    return brentq(lambda P: ja_of(P) - ja, p_lo, p_hi, xtol=1e-14, rtol=_RTOL)


def from_nondimensional(Ja_PZ, Oh, d_mm):
    """Recover (T_K, Pamb_MPa) from the conditioning vector.

    Two nested one-dimensional bisections -- Oh fixes T, then Ja fixes Pamb.
    Exact to ~1e-10 K on every experiment in the table.

    mdot and Pinj are deliberately absent from the result. They were not in the
    forward map, so no inverse can produce them; inventing a plausible value
    would be the single most misleading thing this module could do.
    """
    T = temperature_from_oh(Oh, d_mm)
    Pamb = ambient_pressure_from_ja(Ja_PZ, T)
    return dict(T_K=T, Pamb_MPa=Pamb, d_mm=float(d_mm),
                Superheat_K=T - _ambient_saturation(Pamb * 1e6)[0])
