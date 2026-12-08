"""
03_posthoc_checks.py -- checks added AFTER seeing the scan results (post hoc: they probe the two results that stand out, they are
not part of the pre-registered design, and they are labelled as such in README.md).

1. Is exports -> unemployment (C1) an artefact of how unemployment is produced? WDI unemployment is mostly ILO *modelled*
   estimates, and the ILO model uses GDP growth as an input. Re-estimate C1 controlling for contemporaneous and lagged growth,
   and in the 1991-1999 and 2000-2023 halves separately.
2. How general is violence -> institutions? Re-estimate it (lag 1, 2, 3) outside the 18 study countries, from 2000 on,
   and separately for high-income and other economies.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("gscan", HERE / "02_scan.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)

d, _ = g.load()
LAC = g.lac18()
ex18 = ~d["iso3"].isin(LAC).to_numpy()
inc = pd.read_csv(HERE / "data" / "countries.csv").set_index("iso3")["income"]
d["income"] = d["iso3"].map(inc)
d["growth__lag0"] = d["growth"]


def fit(x, y, lag, mask, extra=(), B=20000):
    xc, yc = g.NODES[x], g.NODES[y]
    key = f"{xc}__lag{lag}"
    need = [yc, key, f"{yc}__lag1"] + g.CONTROLS + list(extra)
    w = d.loc[mask, ["iso3", "year"] + need].dropna()
    r = g.fe_fit(w["iso3"].to_numpy(), w["year"].to_numpy(), w[yc].to_numpy(float), w[key].to_numpy(float),
                 w[[f"{yc}__lag1"] + g.CONTROLS + list(extra)].to_numpy(float), B, 5)
    return {k: (float(v) if not isinstance(v, int) else v) for k, v in r.items()}


out = {"C1_exports_to_unemployment": {}, "violence_to_institutions": {}}
yr = d["year"].to_numpy()
print("== C1: exports -> unemployment (lag 1), global panel excluding the 18 study countries")
c1 = {
    "baseline": fit("exports", "unemployment", 1, ex18),
    "control_growth_t": fit("exports", "unemployment", 1, ex18, ["growth__lag0"]),
    "control_growth_t_and_lag": fit("exports", "unemployment", 1, ex18, ["growth__lag0", "growth__lag1"]),
    "years_1991_1999": fit("exports", "unemployment", 1, ex18 & (yr <= 1999)),
    "years_2000_2023": fit("exports", "unemployment", 1, ex18 & (yr >= 2000)),
    "high_income_only": fit("exports", "unemployment", 1, ex18 & (d["income"] == "High income").to_numpy()),
    "not_high_income": fit("exports", "unemployment", 1, ex18 & (d["income"] != "High income").to_numpy()),
}
for k, r in c1.items():
    print(f"   {k:<26} coef {r['coef']:+.4f} | p {r['p_wild']:.5f} | n {r['n_obs']} ({r['n_countries']} countries)")
out["C1_exports_to_unemployment"] = c1

print("== violence -> institutions")
vi = {}
masks = {"excluding_18": ex18, "from_2000": ex18 & (yr >= 2000), "high_income_only": ex18 & (d["income"] == "High income").to_numpy(),
         "not_high_income": ex18 & (d["income"] != "High income").to_numpy(), "only_18": ~ex18}
for name, mk in masks.items():
    for lag in (1, 2, 3):
        try:
            r = fit("violence", "institutions", lag, mk)
        except Exception as e:                     # a subsample can be too small for the engine
            r = None
        if r is None:
            continue
        vi[f"{name}@{lag}"] = r
        print(f"   {name:<18} lag {lag}: coef {r['coef']:+.3f} | p {r['p_wild']:.5f} | n {r['n_obs']} ({r['n_countries']} countries)")
out["violence_to_institutions"] = vi
json.dump(out, open(HERE / "outputs" / "posthoc_checks.json", "w"), indent=1)
print("saved outputs/posthoc_checks.json")
