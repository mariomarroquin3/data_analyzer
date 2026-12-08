"""
02_scan.py -- global link scan (design and hypotheses: README.md, fixed before this was run)

396 tests = 12 variables -> 132 ordered links x cause lagged 1, 2, 3 years, one multiplicity family.
Country and year fixed effects, the outcome's own one-year lag as a control, wild cluster bootstrap by country.
The fixed-effects solver works on the unbalanced panel by alternating projections and the wild bootstrap is computed from
per-cluster sums (G x B arrays), so it scales to ~10,000 country-years; it is checked against utils.fe_wild_test in
tests/test_global_scan.py.

Stages are cached in outputs/cache_*.pkl so an interrupted run resumes.
"""
import warnings
warnings.filterwarnings("ignore")

import itertools
import json
import pickle
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse, stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "econometric_pipeline" / "pipeline"))
from utils import ENTITY_COL, WEBB_WEIGHTS  # noqa: E402

Q_FDR, LAGS = 0.10, (1, 2, 3)
B_MAIN, B_REFINE, B_PLACEBO, B_CHAIN, N_PLACEBO = 999, 20000, 199, 499, 10
MIN_COUNTRIES, MIN_OBS = 8, 150
YEAR0, YEAR1 = 1980, 2024


def log(msg):
    print(msg, flush=True)


# ───────────────────────── fixed-effects engine ─────────────────────────
def twoway_demean(M, ec, yc, nG, nT, tol=1e-9, maxit=5000):
    n = len(ec)
    Ce = sparse.csr_matrix((np.ones(n), (np.arange(n), ec)), shape=(n, nG))
    Ct = sparse.csr_matrix((np.ones(n), (np.arange(n), yc)), shape=(n, nT))
    ne = np.maximum(np.bincount(ec, minlength=nG), 1)[:, None].astype(float)
    nt = np.maximum(np.bincount(yc, minlength=nT), 1)[:, None].astype(float)
    M = M.copy()
    scale = max(np.abs(M).max(), 1.0)
    for _ in range(maxit):
        M -= Ce @ ((Ce.T @ M) / ne)
        M -= Ct @ ((Ct.T @ M) / nt)
        if np.abs((Ce.T @ M) / ne).max() < tol * scale:
            break
    return M


def fe_fit(ec, yc, y, xkey, others, B, seed, chunk=2000):
    """Coefficient on xkey in y ~ xkey + others + country FE + year FE; cluster-robust (CR1) and restricted wild cluster bootstrap p-values."""
    n = len(y)
    codes = np.unique(ec, return_inverse=True)[1]
    G = int(codes.max()) + 1
    ycodes = np.unique(yc, return_inverse=True)[1]
    T = int(ycodes.max()) + 1
    cols = [y, xkey] + ([others] if others.shape[1] else [])
    M = np.column_stack([c if c.ndim == 2 else c[:, None] for c in cols])
    M = twoway_demean(M, codes, ycodes, G, T)
    YX, O = M[:, :2], M[:, 2:]
    if O.shape[1]:
        YX = YX - O @ np.linalg.lstsq(O, YX, rcond=None)[0]
    e_u, xt = YX[:, 0], YX[:, 1]
    sxx = float(xt @ xt)
    if sxx < 1e-12:
        return None
    k = 1 + others.shape[1]                       # regressors: key + others (same convention as utils.fe_wild_test)
    cr1 = G / (G - 1) * (n - 1) / max(n - k, 1)
    C = sparse.csr_matrix((np.ones(n), (np.arange(n), codes)), shape=(n, G))
    beta = float(xt @ e_u) / sxx
    s = np.asarray(C.T @ (xt * (e_u - beta * xt))).ravel()
    se = np.sqrt(cr1 * float(s @ s)) / sxx
    t_obs = beta / se
    out = {"coef": beta, "se_cl": se, "t": float(t_obs), "p_cl": float(2 * stats.t.sf(abs(t_obs), df=G - 1)), "n_obs": n, "n_countries": G}
    if B:
        a = np.asarray(C.T @ (xt * e_u)).ravel()
        q = np.asarray(C.T @ (xt * xt)).ravel()
        rng = np.random.default_rng(seed)
        cnt, done = 0, 0
        while done < B:
            nb = min(chunk, B - done)
            W = WEBB_WEIGHTS[rng.integers(0, 6, size=(G, nb))]
            beta_b = (W * a[:, None]).sum(axis=0) / sxx
            s_b = W * a[:, None] - beta_b[None, :] * q[:, None]
            se_b = np.sqrt(cr1 * (s_b ** 2).sum(axis=0)) / sxx
            cnt += int(np.sum(np.abs(beta_b / se_b) >= abs(t_obs)))
            done += nb
        out["p_wild"] = float((cnt + 1) / (B + 1))
    return out


# ───────────────────────── data ─────────────────────────
NODES = {  # label -> column in the prepared frame
    "violence": "violence", "institutions": "institutions", "FDI": "fdi", "growth": "growth", "inflation": "inflation",
    "unemployment": "unemployment", "exports": "exports", "tourism": "tourism", "remittances": "remittances",
    "gov_consumption": "gov_consumption", "investment": "investment", "life_expectancy": "life_expectancy",
}
CONTROLS = ["log_gdp_pc", "log_pop"]
PAIRS = list(itertools.permutations(NODES, 2))


def load():
    raw = pd.read_csv(HERE / "data" / "long_panel.csv")
    pop2000 = raw[raw["year"] == 2000].set_index("iso3")["population"]
    first = raw.dropna(subset=["population"]).sort_values("year").groupby("iso3")["population"].first()
    base_pop = pop2000.combine_first(first)
    keep = base_pop[base_pop >= 1e6].index
    d = raw[raw["iso3"].isin(keep) & raw["year"].between(YEAR0, YEAR1)].copy()
    d["violence"] = np.log1p(d["homicide_rate"])
    d["institutions"] = d["inst_avg"]
    d["fdi"], d["growth"] = d["fdi_percent_gdp"], d["gdp_growth"]
    d["exports"], d["remittances"] = d["exports_percent_gdp"], d["remittances_percent_gdp"]
    d["gov_consumption"], d["investment"] = d["gov_consumption_percent_gdp"], d["investment_percent_gdp"]
    d["tourism"] = np.log(d["tourist_arrivals"])
    d["log_gdp_pc"], d["log_pop"] = np.log(d["gdp_per_capita"]), np.log(d["population"])
    for col in NODES.values():                                  # winsorise (pooled 1st / 99th percentile), fixed in the design
        lo, hi = d[col].quantile([0.01, 0.99])
        d[col] = d[col].clip(lo, hi)
    d = d.sort_values(["iso3", "year"]).reset_index(drop=True)
    g = d.groupby("iso3")
    for col in NODES.values():
        for L in LAGS:
            d[f"{col}__lag{L}"] = g[col].shift(L)
    return d, len(keep)


def lac18():
    p = pd.read_csv(ROOT / "econometric_pipeline" / "pipeline" / "panel_enriched.csv")
    return set(p[ENTITY_COL].unique())


def run_link(d, x, y, lag, rowmask, B, seed, cause_col=None):
    xc, yc_ = NODES[x], NODES[y]
    key = cause_col or f"{xc}__lag{lag}"
    need = [yc_, key, f"{yc_}__lag1"] + CONTROLS
    w = d.loc[rowmask, ["iso3", "year"] + need].dropna()
    if len(w) < MIN_OBS or w["iso3"].nunique() < MIN_COUNTRIES:
        return None
    r = fe_fit(w["iso3"].to_numpy(), w["year"].to_numpy(), w[yc_].to_numpy(float), w[key].to_numpy(float),
               w[[f"{yc_}__lag1"] + CONTROLS].to_numpy(float), B, seed)
    return r


def bh_set(keys, p, q):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    ok = p[order] <= q * np.arange(1, m + 1) / m
    k = int(np.max(np.where(ok)[0]) + 1) if ok.any() else 0
    return {keys[i] for i in order[:k]}, k


def holm_set(keys, p, alpha=0.05):
    order = np.argsort(p)
    m, out = len(p), set()
    for r, i in enumerate(order):
        if p[i] <= alpha / (m - r):
            out.add(keys[i])
        else:
            break
    return out


def scan(d, rowmask, B, seed=42, label=""):
    res = {}
    t0 = time.time()
    for lag in LAGS:
        for x, y in PAIRS:
            r = run_link(d, x, y, lag, rowmask, B, seed)
            if r is not None:
                res[f"{x}->{y}@{lag}"] = {"cause": x, "effect": y, "lag": lag, **r}
    log(f"   {label}: {len(res)} tests estimated in {time.time() - t0:.0f}s")
    return res


def summarize(res, pkey="p_wild"):
    keys = list(res)
    p = np.array([res[k][pkey] for k in keys])
    bh, kbh = bh_set(keys, p, Q_FDR)
    return {"n_tests": len(keys), "n_raw_sig_05": int((p < 0.05).sum()), "expected_by_chance": 0.05 * len(keys),
            "n_bh": kbh, "n_holm": len(holm_set(keys, p))}, bh


def cached(name, fn):
    f = OUT / f"cache_{name}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    v = fn()
    pickle.dump(v, open(f, "wb"))
    return v


if __name__ == "__main__":
    d, n_econ = load()
    LAC = lac18()
    allrows = np.ones(len(d), bool)
    log(f"sample: {n_econ} economies, {len(d)} country-years, {d['iso3'].nunique()} with data; 18 study countries present: {len(LAC & set(d['iso3']))}")

    # ── main scan ──
    log("== main scan (396 tests)")
    main = cached("main", lambda: scan(d, allrows, B_MAIN, label="all economies, 1980-2024"))
    keys = list(main)
    # refine the leaders (declared rule: first p < 0.01 or among the 40 smallest)
    order = sorted(keys, key=lambda k: main[k]["p_wild"])
    lead = set(k for k in keys if main[k]["p_wild"] < 0.01) | set(order[:40])

    def refine():
        out = {}
        for k in lead:
            v = main[k]
            out[k] = run_link(d, v["cause"], v["effect"], v["lag"], allrows, B_REFINE, 5)["p_wild"]
        return out
    refined = cached("refined", refine)
    for k in keys:
        main[k]["p_final"] = refined.get(k, main[k]["p_wild"])
    summ, bh = summarize(main, "p_final")
    holm = holm_set(keys, np.array([main[k]["p_final"] for k in keys]))
    for k in keys:
        main[k]["bh"], main[k]["holm"] = k in bh, k in holm
    by_lag = {str(L): {"raw_sig": sum(1 for v in main.values() if v["lag"] == L and v["p_final"] < 0.05),
                       "bh": sum(1 for v in main.values() if v["lag"] == L and v["bh"])} for L in LAGS}
    log(f"   raw p<0.05: {summ['n_raw_sig_05']} of {summ['n_tests']} (chance {summ['expected_by_chance']:.1f}) | BH survivors {summ['n_bh']} | Holm {summ['n_holm']} | by lag {by_lag}")
    surv = sorted([k for k in keys if main[k]["bh"]], key=lambda k: main[k]["p_final"])
    for k in surv:
        v = main[k]
        log(f"      {k:<34} coef {v['coef']:+.4f} | t {v['t']:+.2f} | p {v['p_final']:.5f} | Holm {'yes' if v['holm'] else 'no '} | n {v['n_obs']} ({v['n_countries']} countries)")

    # ── placebo calibration ──
    log("== placebo scans")

    def placebo():
        rng = np.random.default_rng(7)
        raw_rate, n_bh = [], []
        for s in range(N_PLACEBO):
            dd = d.copy()
            for col in NODES.values():
                for L in LAGS:
                    dd[f"{col}__plc{L}"] = dd.groupby("iso3")[f"{col}__lag{L}"].transform(lambda v: rng.permutation(v.to_numpy()))
            pp, kk = [], []
            for lag in LAGS:
                for x, y in PAIRS:
                    r = run_link(dd, x, y, lag, allrows, B_PLACEBO, s, cause_col=f"{NODES[x]}__plc{lag}")
                    if r is not None:
                        pp.append(r["p_wild"]); kk.append(f"{x}->{y}@{lag}")
            pp = np.array(pp)
            raw_rate.append(float((pp < 0.05).mean())); n_bh.append(bh_set(kk, pp, Q_FDR)[1])
            log(f"   placebo scan {s + 1}/{N_PLACEBO}: raw rate {raw_rate[-1]:.3f}, BH survivors {n_bh[-1]}")
        return {"raw_rate": raw_rate, "n_bh": n_bh}
    plc = cached("placebo", placebo)

    # ── confirmatory hypotheses on the data that did not suggest them ──
    log("== confirmatory tests (global panel excluding the 18 study countries)")
    ex18 = ~d["iso3"].isin(LAC).to_numpy()
    conf = {}
    for name, (x, y, expected) in {"C1": ("exports", "unemployment", -1), "C2": ("violence", "FDI", -1)}.items():
        r = run_link(d, x, y, 1, ex18, B_REFINE, 5)
        r["expected_sign"] = expected
        r["confirmed"] = bool(r["p_wild"] < 0.025 and np.sign(r["coef"]) == expected)
        conf[name] = {"link": f"{x}->{y}@1", **r}
        log(f"   {name} {x} -> {y} (lag 1): coef {r['coef']:+.4f}, p {r['p_wild']:.5f}, n {r['n_obs']} ({r['n_countries']} countries) -> {'CONFIRMED' if r['confirmed'] else 'not confirmed'}")

    # ── the paper's chain links at every lag ──
    paper = {}
    for lk in ("violence->institutions", "institutions->FDI", "FDI->growth"):
        paper[lk] = {str(L): {a: main[f"{lk}@{L}"][a] for a in ("coef", "t", "p_final", "n_obs", "n_countries")} for L in LAGS if f"{lk}@{L}" in main}
        log(f"   paper link {lk:<24} " + " | ".join(f"lag{L}: {v['coef']:+.3f} (p {v['p_final']:.3f})" for L, v in paper[lk].items()))

    # ── sensitivity ──
    log("== sensitivity families")
    sens = {}
    masks = {"from_2000": (d["year"] >= 2000).to_numpy(), "excluding_18": ex18, "only_18": (~ex18)}
    surv_keys = list(surv)
    for name, mk in masks.items():
        rs = cached(f"sens_{name}", lambda mk=mk, name=name: scan(d, mk, B_MAIN, label=name))
        sm, bhs = summarize(rs)
        rep = {k: (k in rs and np.sign(rs[k]["coef"]) == np.sign(main[k]["coef"]) and rs[k]["p_wild"] < 0.05) for k in surv_keys}
        sens[name] = {**sm, "bh_survivors": sorted(bhs), "main_survivors_replicated": rep}
        log(f"   {name}: raw {sm['n_raw_sig_05']}/{sm['n_tests']} | BH {sm['n_bh']} | main survivors replicated (same sign, p<0.05): {sum(rep.values())}/{len(rep)}")
    pc = np.array([main[k]["p_cl"] for k in keys])
    bh_cl, k_cl = bh_set(keys, pc, Q_FDR)
    sens["clustered_p"] = {"n_bh": k_cl, "overlap_with_bootstrap_bh": len(bh_cl & set(surv_keys)), "bh_survivors": sorted(bh_cl)}
    log(f"   clustered (CR1) p instead of bootstrap: BH {k_cl} survivors, {len(bh_cl & set(surv_keys))} shared with the bootstrap result")

    # ── chains ──
    log("== chains")
    # Deviation from the design (logged in README.md): 44 BH survivors compose 137 two-link chains, too many to bootstrap and
    # mostly trivial recombinations of the same few relations, so chains are built from the Holm survivors only.
    sv = [(main[k]["cause"], main[k]["effect"], main[k]["lag"]) for k in surv if main[k]["holm"]]
    chains = [(a, b, la, c, lb) for (a, b, la) in sv for (b2, c, lb) in sv if b2 == b and c != a]
    chain_res = []
    codes = d["iso3"].unique()
    for (x, m, la, y, lb) in chains:
        def indirect(dd):
            r1 = run_link(dd, x, m, la, np.ones(len(dd), bool), 0, 0); r2 = run_link(dd, m, y, lb, np.ones(len(dd), bool), 0, 0)
            return None if (r1 is None or r2 is None) else r1["coef"] * r2["coef"]
        obs = indirect(d)
        rng = np.random.default_rng(11)
        grp = {c: g for c, g in d.groupby("iso3")}
        draws = []
        for b in range(B_CHAIN):
            pick = rng.choice(codes, size=len(codes), replace=True)
            parts = [grp[c].assign(iso3=f"{c}#{i}") for i, c in enumerate(pick)]
            v = indirect(pd.concat(parts, ignore_index=True))
            if v is not None and np.isfinite(v):
                draws.append(v)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        chain_res.append({"chain": f"{x} -({la})-> {m} -({lb})-> {y}", "indirect": obs, "ci_lo": float(lo), "ci_hi": float(hi), "excludes_zero": bool(lo > 0 or hi < 0), "n_boot": len(draws)})
        log(f"   {chain_res[-1]['chain']}: {obs:+.5f} [{lo:+.5f}, {hi:+.5f}]")
    if not chains:
        log("   no pair of surviving links composes a chain")

    # ── figure ──
    names = list(NODES)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2))
    for ax, L in zip(axes, LAGS):
        mat = np.full((12, 12), np.nan)
        for k, v in main.items():
            if v["lag"] == L:
                i, j = names.index(v["cause"]), names.index(v["effect"])
                mat[i, j] = np.sign(v["coef"]) * -np.log10(max(v["p_final"], 1e-4))
                ax.text(j, i, "**" if v["bh"] else ("*" if v["p_final"] < 0.05 else ""), ha="center", va="center", fontsize=12)
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-4, vmax=4)
        ax.set_xticks(range(12)); ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(12)); ax.set_yticklabels(names if L == 1 else [], fontsize=8)
        ax.set_title(f"cause lagged {L} year{'s' if L > 1 else ''}", fontsize=10)
    fig.colorbar(im, ax=axes, fraction=0.02).set_label("sign(coef) x -log10(p)")
    fig.suptitle(f"Global link scan: {summ['n_tests']} tests, {d['iso3'].nunique()} economies, 1980-2024  (** survives BH q={Q_FDR}, * raw p<0.05)", fontsize=11)
    fig.savefig(OUT / "global_scan_map.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    json.dump({
        "design": {"years": [YEAR0, YEAR1], "n_economies": int(d["iso3"].nunique()), "n_country_years": int(len(d)), "lags": list(LAGS), "q_fdr": Q_FDR,
                   "b_main": B_MAIN, "b_refine": B_REFINE, "nodes": NODES, "controls": CONTROLS, "n_refined": len(lead)},
        "summary": {**summ, "by_lag": by_lag, "placebo_false_positive_rate_mean": float(np.mean(plc["raw_rate"])),
                    "placebo_false_positive_rate_max": float(np.max(plc["raw_rate"])), "placebo_bh_mean": float(np.mean(plc["n_bh"])),
                    "placebo_bh_max": int(np.max(plc["n_bh"])), "n_placebo_scans": N_PLACEBO},
        "links": main, "survivors": surv, "confirmatory": conf, "paper_links": paper, "sensitivity": sens, "chains": chain_res,
    }, open(OUT / "global_scan.json", "w"), indent=1, default=float)
    log("saved outputs/global_scan.json")
