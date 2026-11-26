"""
Step 5a-2: nondimensional numbers for the 13 newly added experiments
(Experimental_data.csv, d=0.4mm nozzle, all flagged Excluded=1 in the
original analysis -- these are the "non-flashing" images added for the
expanded VAE work, kept SEPARATE from the validated 30-experiment
flashing-only pipeline in step5a_nondim.csv / the archived precursor).

Same conventions as 05a_nondimensional.py (CoolProp, Plesset-Zwick Ja).
Superheat is reported explicitly and flagged if <= 0, since these are
exactly the conditions where flashing may not be strongly (or at all)
active -- that's expected here, not a data error.

Input: ../Experimental_data.csv (superset of Spray_data_cleaned.csv, has
       more experiments + an Excluded flag; columns differ slightly --
       fewer width/angle z-stations, not used here, only the input
       conditions columns 1-7 + Excluded (col 16) are read).
Output: output/step5a2_nondim_new.csv
"""
import csv
import os

import numpy as np
import pandas as pd
from CoolProp.CoolProp import PropsSI

F = "Ammonia"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # Models/widthcorrelation -> Models -> repo root

NEW_EXPS = {(1, 68), (1, 69), (1, 70), (1, 71), (1, 72),
            (2, 131), (2, 132), (2, 134), (2, 135), (2, 136), (2, 137), (2, 138), (2, 140)}

with open(os.path.join(ROOT, "Experimental_data.csv")) as f:
    raw = list(csv.reader(f))
data_rows = raw[2:]  # first two rows are the two-level header

inp = []
for row in data_rows:
    if not row or not row[0].startswith("Batch"):
        continue
    b = int(row[0].split()[1])
    e = int(row[1])
    if (b, e) not in NEW_EXPS:
        continue
    inp.append(dict(batch=b, exp=e, d_mm=float(row[2]), mdot_g_min=float(row[3]),
                     T_K=float(row[4]), Pinj_MPa=float(row[5]), Pamb_MPa=float(row[6]),
                     excluded=int(row[15])))
inp = pd.DataFrame(inp)
print(f"found {len(inp)} of {len(NEW_EXPS)} expected new experiments in Experimental_data.csv")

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
        batch=r.batch, exp=r.exp, d_mm=r.d_mm, mdot_g_min=r.mdot_g_min, T_K=T,
        Pinj_MPa=r.Pinj_MPa, Pamb_MPa=r.Pamb_MPa, v_m_s=v, Superheat_K=dT,
        Rp=Psat / Pamb,
        Ja=rho_l * cp * dT / (rhov_T * L),
        Ja_classic=cp * dT / L,
        Ja_PZ=rho_l * cp * dT / (rhov_amb * L),
        DR=rho_l / rhov_amb,
        We=rho_l * v ** 2 * d / sigma,
        Re=rho_l * v * d / mu,
        Oh=mu / np.sqrt(rho_l * sigma * d),
        excluded=r.excluded,
    ))

out = pd.DataFrame(rows)
out_path = os.path.join(HERE, "output", "step5a2_nondim_new.csv")
out.to_csv(out_path, index=False)

with pd.option_context("display.width", 220, "display.float_format", "{:.4g}".format):
    print(out[["batch", "exp", "d_mm", "mdot_g_min", "T_K", "Superheat_K", "Ja_PZ", "Oh", "We", "Rp"]].to_string(index=False))
print(f"\nsaved {len(out)} experiments -> {out_path}")
neg = out[out.Superheat_K <= 0]
if len(neg):
    print(f"\n{len(neg)} of {len(out)} have Superheat_K <= 0 (not superheated -> genuinely non-flashing, expected here):")
    print(neg[["batch", "exp", "Superheat_K"]].to_string(index=False))
