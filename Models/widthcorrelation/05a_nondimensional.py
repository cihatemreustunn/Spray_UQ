"""
Step 5a: nondimensional numbers per experiment from Spray_data_cleaned.csv
inputs + CoolProp (NIST-quality EOS). Conventions follow physics_correlation.py.

Inputs per experiment: d [mm], mdot [g/min], T_LNH3 [K], P_inj [MPa], P_amb [MPa]

Computed (liquid properties at T, saturated):
  v      = mdot / (rho_l * pi/4 d^2)          injection velocity [m/s]
  Rp     = Psat(T) / P_amb                    pressure ratio
  dT     = T - Tsat(P_amb)                    superheat [K]
  Ja     = rho_l cp dT / (rho_v(T) L)         Jakob number (script convention)
  Ja_cl  = cp dT / L                          classic Jakob number
  DR     = rho_l / rho_v(Tsat(P_amb))         density ratio
  We     = rho_l v^2 d / sigma                Weber number
  Re     = rho_l v d / mu                     Reynolds number
  Oh     = mu / sqrt(rho_l sigma d)  (= sqrt(We)/Re)

Output: output/step5a_nondim.csv  (all CSV experiments; joinable on batch, exp)
"""
import os

import numpy as np
import pandas as pd
from CoolProp.CoolProp import PropsSI

F = "Ammonia"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # Models/widthcorrelation -> Models -> repo root

csv = pd.read_csv(os.path.join(ROOT, "Spray_data_cleaned.csv"), header=1)
inp = csv.iloc[:, :7].copy()
inp.columns = ["batch", "exp", "d_mm", "mdot_g_min", "T_K", "Pinj_MPa", "Pamb_MPa"]
for c in inp.columns:
    inp[c] = pd.to_numeric(inp[c], errors="coerce")

rows = []
for r in inp.itertuples():
    T, Pamb = r.T_K, r.Pamb_MPa * 1e6
    try:
        rho_l = PropsSI("D", "T", T, "Q", 0, F)
        cp = PropsSI("C", "T", T, "Q", 0, F)
        L = PropsSI("H", "T", T, "Q", 1, F) - PropsSI("H", "T", T, "Q", 0, F)
        Psat = PropsSI("P", "T", T, "Q", 0, F)
        mu = PropsSI("V", "T", T, "Q", 0, F)
        sigma = PropsSI("I", "T", T, "Q", 0, F)
        rhov_T = PropsSI("D", "T", T, "Q", 1, F)
        Tsat = PropsSI("T", "P", Pamb, "Q", 0, F)
        rhov_amb = PropsSI("D", "T", Tsat, "Q", 1, F)
    except ValueError as e:
        print(f"b{r.batch} n{r.exp}: CoolProp failed ({e})")
        continue
    d = r.d_mm * 1e-3
    A = np.pi / 4 * d ** 2
    v = (r.mdot_g_min / 1000 / 60) / (rho_l * A)
    dT = T - Tsat
    rows.append(dict(
        batch=int(r.batch), exp=int(r.exp), d_mm=r.d_mm,
        mdot_g_min=r.mdot_g_min, T_K=T, Pinj_MPa=r.Pinj_MPa,
        Pamb_MPa=r.Pamb_MPa, v_m_s=v, Superheat_K=dT,
        Rp=Psat / Pamb,
        Ja=rho_l * cp * dT / (rhov_T * L),          # legacy convention (rho_v at T)
        Ja_classic=cp * dT / L,
        Ja_PZ=rho_l * cp * dT / (rhov_amb * L),     # Plesset-Zwick: rho_v at Tsat(Pamb)
        DR=rho_l / rhov_amb,
        We=rho_l * v ** 2 * d / sigma,
        Re=rho_l * v * d / mu,
        Oh=mu / np.sqrt(rho_l * sigma * d),
    ))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(HERE, "output", "step5a_nondim.csv"), index=False)

with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
    print(out.to_string(index=False))
print(f"\nsaved {len(out)} experiments -> output/step5a_nondim.csv")
neg = out[out.Superheat_K <= 0]
if len(neg):
    print("WARNING: non-superheated conditions:", list(zip(neg.batch, neg.exp)))
