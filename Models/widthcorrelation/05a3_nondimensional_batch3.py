"""
Step 5a-3: nondimensional numbers for the 18 Batch 3 experiments (of 21
total; n39/n57/n59 excluded from the dataset -- see
03a3_geometry_detection_batch3.py's BATCH3_EXPS comment: these three show measurement-consistency issues, not just a poor
Gaussian fit, so they're dropped from the dataset everywhere, including
here).

Same conventions/CoolProp calculation as 05a_nondimensional.py /
05a2_..._new.py (Plesset-Zwick Ja, Oh, etc). Computed for all 18 kept
Batch 3 experiments regardless of geometry-detection status (n47/n48 were
flagged CHECK/NaN in 03a3_geometry_detection_batch3.py's Otsu cross-check,
but that only affects whether they get a Gaussian width fit -- the
nondimensional numbers here depend only on the input conditions, not on
geometry).

Input: ../Spray_data_clean_original.csv -- covers all three batches, one
row per experiment; columns 0-6 are batch/exp/d_mm/mdot/T/Pinj/Pamb, same
layout 05a_nondimensional.py reads from Spray_data_cleaned.csv (columns
7-66 are per-mm Otsu width/angle measurements, not used here -- see
03a3_geometry_detection_batch3.py's docstring for why those aren't treated
as ground truth). No Excluded flag in this CSV (unlike Experimental_data.csv
for 05a2) -- flashing vs non-flashing is read off Superheat_K's sign
instead, same as the fallback 05a/05a2 already print a warning for.

Output: output/step5a3_nondim_batch3.csv
"""
import os

import numpy as np
import pandas as pd
from CoolProp.CoolProp import PropsSI

F = "Ammonia"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # Models/widthcorrelation -> Models -> repo root

BATCH3_EXPS = {(3, 28), (3, 32), (3, 33), (3, 34), (3, 36), (3, 41), (3, 43),
               (3, 44), (3, 46), (3, 47), (3, 48), (3, 52), (3, 63),
               (3, 65), (3, 66), (3, 67), (3, 68), (3, 69)}

csv = pd.read_csv(os.path.join(ROOT, "Spray_data_clean_original.csv"), header=1)
inp = csv.iloc[:, :7].copy()
inp.columns = ["batch", "exp", "d_mm", "mdot_g_min", "T_K", "Pinj_MPa", "Pamb_MPa"]
for c in inp.columns:
    inp[c] = pd.to_numeric(inp[c], errors="coerce")
inp = inp[inp.apply(lambda r: (int(r.batch), int(r.exp)) in BATCH3_EXPS, axis=1)]
print(f"found {len(inp)} of {len(BATCH3_EXPS)} expected Batch 3 experiments in Spray_data_clean_original.csv")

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
        Ja=rho_l * cp * dT / (rhov_T * L),
        Ja_classic=cp * dT / L,
        Ja_PZ=rho_l * cp * dT / (rhov_amb * L),
        DR=rho_l / rhov_amb,
        We=rho_l * v ** 2 * d / sigma,
        Re=rho_l * v * d / mu,
        Oh=mu / np.sqrt(rho_l * sigma * d),
    ))

out = pd.DataFrame(rows)
out_path = os.path.join(HERE, "output", "step5a3_nondim_batch3.csv")
out.to_csv(out_path, index=False)

with pd.option_context("display.width", 220, "display.float_format", "{:.4g}".format):
    print(out[["batch", "exp", "d_mm", "mdot_g_min", "T_K", "Superheat_K", "Ja_PZ", "Oh", "We", "Rp"]].to_string(index=False))
print(f"\nsaved {len(out)} experiments -> {out_path}")
neg = out[out.Superheat_K <= 0]
if len(neg):
    print(f"\n{len(neg)} of {len(out)} have Superheat_K <= 0 (not superheated -> genuinely non-flashing):")
    print(neg[["batch", "exp", "Superheat_K"]].to_string(index=False))
