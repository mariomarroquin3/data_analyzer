"""The global link scan's fixed-effects engine agrees with the pipeline's reference implementation (utils.fe_wild_test)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometric_pipeline" / "pipeline"))
from utils import fe_wild_test  # noqa: E402

_spec = importlib.util.spec_from_file_location("global_scan", ROOT / "global_link_scan" / "02_scan.py")
scan = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scan)


def _panel(seed=0, n_c=24, n_t=16, beta=0.5):
    rng = np.random.default_rng(seed)
    rows = []
    ce, te = rng.normal(size=n_c), rng.normal(size=n_t)
    for i in range(n_c):
        for t in range(n_t):
            if rng.random() < 0.15:          # unbalanced
                continue
            x, z = rng.normal() + 0.5 * ce[i], rng.normal()
            y = beta * x + 0.3 * z + ce[i] + te[t] + rng.normal()
            rows.append((f"C{i:02d}", 2000 + t, y, x, z))
    return pd.DataFrame(rows, columns=["iso3", "year", "y", "x", "z"])


def test_engine_matches_reference_implementation():
    df = _panel()
    mine = scan.fe_fit(df["iso3"].to_numpy(), df["year"].to_numpy(), df["y"].to_numpy(), df["x"].to_numpy(), df[["z"]].to_numpy(), B=4999, seed=3)
    ref = fe_wild_test(df.set_index(["iso3", "year"]), "y", "x", ["x", "z"], B=4999, seed=3)
    assert abs(mine["coef"] - ref["coef"]) < 1e-8
    assert abs(mine["se_cl"] - ref["se_cl"]) < 1e-8
    assert abs(mine["p_cl"] - ref["p_cl"]) < 1e-8
    assert abs(mine["p_wild"] - ref["p_wild"]) < 0.03          # Monte-Carlo error only
    assert mine["n_obs"] == ref["n_obs"] and mine["n_countries"] == df["iso3"].nunique()


def test_engine_recovers_a_planted_effect_and_rejects_a_null():
    strong = scan.fe_fit(*(lambda d: (d["iso3"].to_numpy(), d["year"].to_numpy(), d["y"].to_numpy(), d["x"].to_numpy(), d[["z"]].to_numpy()))(_panel(beta=0.8)), B=999, seed=1)
    null = scan.fe_fit(*(lambda d: (d["iso3"].to_numpy(), d["year"].to_numpy(), d["y"].to_numpy(), d["x"].to_numpy(), d[["z"]].to_numpy()))(_panel(seed=5, beta=0.0)), B=999, seed=1)
    assert abs(strong["coef"] - 0.8) < 0.15 and strong["p_wild"] < 0.01
    assert null["p_wild"] > 0.05


def test_benjamini_hochberg_and_holm():
    keys = list("abcde")
    p = [0.001, 0.008, 0.039, 0.041, 0.9]
    kept, k = scan.bh_set(keys, p, 0.10)
    assert k == 4 and kept == {"a", "b", "c", "d"}
    assert scan.holm_set(keys, np.array(p)) == {"a", "b"}      # 0.001 <= 0.05/5, 0.008 <= 0.05/4, 0.039 > 0.05/3


def test_readme_results_match_the_json():
    import json
    R = json.load(open(ROOT / "global_link_scan" / "outputs" / "global_scan.json", encoding="utf-8"))
    readme = (ROOT / "global_link_scan" / "README.md").read_text(encoding="utf-8")
    s = R["summary"]
    assert s["n_tests"] == 396 == 12 * 11 * 3
    assert f"**{s['n_bh']} survive Benjamini-Hochberg and {s['n_holm']} survive Holm**" in readme
    assert f"{s['n_raw_sig_05']} of {s['n_tests']} tests are significant" in readme
    for name, c in R["confirmatory"].items():
        assert f"| {name} | {c['link'].split('@')[0].replace('->', ' -> ')} |" in readme
        assert c["confirmed"] == (c["p_wild"] < 0.025 and (c["coef"] < 0) == (c["expected_sign"] < 0))
    assert s["placebo_bh_max"] == 0                                  # the placebo scans must not produce survivors for the text to hold
    assert set(R["survivors"]) == {k for k, v in R["links"].items() if v["bh"]}
