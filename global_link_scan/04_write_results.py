"""04_write_results.py -- writes the results block of global_link_scan/README.md from outputs/*.json (no hand-typed numbers)."""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.load(open(HERE / "outputs" / "global_scan.json", encoding="utf-8"))
P = json.load(open(HERE / "outputs" / "posthoc_checks.json", encoding="utf-8"))
s, dz, L = R["summary"], R["design"], R["links"]
f = lambda x, k=3: f"{x:.{k}f}"
pv = lambda x: "<0.0001" if x < 1e-4 else f"{x:.4f}" if x < 0.01 else f"{x:.3f}"

top = sorted([k for k in R["survivors"]], key=lambda k: L[k]["p_final"])
holm = [k for k in top if L[k]["holm"]]
rows = "\n".join(f"| {k.replace('->', ' -> ')} | {L[k]['coef']:+.4f} | {pv(L[k]['p_final'])} | {'yes' if L[k]['holm'] else ''} | {L[k]['n_countries']} |" for k in top[:20])
c1, c2 = R["confirmatory"]["C1"], R["confirmatory"]["C2"]
pl = R["paper_links"]
pl_rows = "\n".join(f"| {k.replace('->', ' -> ')} | " + " | ".join(f"{v[str(l)]['coef']:+.3f} (p {pv(v[str(l)]['p_final'])})" for l in (1, 2, 3)) + " |" for k, v in pl.items())
sens = R["sensitivity"]
ph1, phv = P["C1_exports_to_unemployment"], P["violence_to_institutions"]
ph_rows = "\n".join(f"| {k.replace('_', ' ')} | {v['coef']:+.4f} | {pv(v['p_wild'])} | {v['n_countries']} |" for k, v in ph1.items())
pv_rows = "\n".join(f"| {k.replace('@', ', lag ').replace('_', ' ')} | {v['coef']:+.3f} | {pv(v['p_wild'])} | {v['n_countries']} |" for k, v in phv.items())
ch = "\n".join(f"- {c['chain']}: {c['indirect']:+.5f}, 95% CI [{c['ci_lo']:+.5f}, {c['ci_hi']:+.5f}]" for c in R["chains"])

n_chains = sum(1 for a in top for c in top if L[a]['effect'] == L[c]['cause'] and L[c]['effect'] != L[a]['cause'])
block = f"""## Results

**Scan** ({dz['n_economies']} economies, {dz['n_country_years']} country-years, {dz['years'][0]}-{dz['years'][1]}; the 18 study countries
are 16 of them, because the Bahamas and Belize fall below the 1-million rule).
{s['n_raw_sig_05']} of {s['n_tests']} tests are significant at 5% before correction (about {s['expected_by_chance']:.1f} expected by chance);
**{s['n_bh']} survive Benjamini-Hochberg and {s['n_holm']} survive Holm**. The placebo scans (cause shuffled within country, {s['n_placebo_scans']}
repetitions) give a false-positive rate of {f(s['placebo_false_positive_rate_mean'])} (max {f(s['placebo_false_positive_rate_max'])}) and
{s['placebo_bh_max']} BH survivors in any scan, so the procedure is calibrated. The 20 strongest survivors (all {len(top)} are in `outputs/global_scan.json`):

| link (cause lagged) | coef. | p | Holm | countries |
|---|---|---|---|---|
{rows}

Many survivors are textbook regularities (growth lowers unemployment: Okun's law; growth raises investment), which is a useful
positive control: the procedure finds known relations when the data have the power to show them. Several are bidirectional
(growth <-> unemployment), and the unemployment series is largely modelled (see the post hoc checks).

**Confirmatory hypotheses** (global panel excluding the 18 study countries; confirmed only if p < 0.025 with the declared sign):

| | link | coef. | p | countries | verdict |
|---|---|---|---|---|---|
| C1 | exports -> unemployment | {c1['coef']:+.4f} | {pv(c1['p_wild'])} | {c1['n_countries']} | {'confirmed' if c1['confirmed'] else 'not confirmed'} |
| C2 | violence -> FDI | {c2['coef']:+.4f} | {pv(c2['p_wild'])} | {c2['n_countries']} | {'confirmed' if c2['confirmed'] else 'not confirmed'} |

**The paper's chain links** (cause lagged 1 / 2 / 3 years; full panel):

| link | lag 1 | lag 2 | lag 3 |
|---|---|---|---|
{pl_rows}

**Sensitivity.** From 2000 on: {sens['from_2000']['n_bh']} BH survivors, {int(sum(sens['from_2000']['main_survivors_replicated'].values()))} of the {len(top)} main survivors replicate
(same sign, p < 0.05). Excluding the 18 study countries: {sens['excluding_18']['n_bh']} BH survivors, {int(sum(sens['excluding_18']['main_survivors_replicated'].values()))} of {len(top)} replicate. The
18 countries alone: {sens['only_18']['n_bh']} BH survivors and {int(sum(sens['only_18']['main_survivors_replicated'].values()))} of {len(top)} replicate, consistent with the
earlier null on that panel being a matter of power. Clustered (CR1) instead of bootstrap p-values: {sens['clustered_p']['n_bh']} survivors, {sens['clustered_p']['overlap_with_bootstrap_bh']} shared.

**Chains** (built from the Holm survivors only: the {len(top)} BH survivors compose {n_chains} two-link chains, too many to bootstrap and mostly
recombinations of the same few relations; a deviation from the design, made after seeing the number of survivors):

{ch}

### Post hoc checks (added after seeing the results)

*Exports -> unemployment (C1), excluding the 18 countries.* The ILO's modelled unemployment estimates use GDP growth as an input, which could
create the link; the first rows control for growth.

| specification | coef. | p | countries |
|---|---|---|---|
{ph_rows}

*Violence -> institutions, by sample.*

| sample | coef. | p | countries |
|---|---|---|---|
{pv_rows}

## Deviations from the design

1. Chains are built from the Holm survivors, not all BH survivors (see above). 2. `03_posthoc_checks.py` was written after the scan,
and its results are labelled post hoc.
"""
p = HERE / "README.md"
t = p.read_text(encoding="utf-8")
t = re.sub(r"<!-- RESULTS:BEGIN -->.*<!-- RESULTS:END -->", lambda m: "<!-- RESULTS:BEGIN -->\n" + block + "<!-- RESULTS:END -->", t, flags=re.S)
p.write_text(t, encoding="utf-8", newline="")
print("README results written")
