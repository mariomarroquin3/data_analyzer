# Global link scan (1980-2024)

Module 13 and Module 16 scanned lagged links among nine variables on the 18-country panel and found
nothing that survives multiplicity control. With 18 countries the limiting factor is statistical power,
so this extension repeats the scan on every economy the World Bank API covers, back to 1980 where the
data exist. It is exploratory except for two hypotheses that are declared below, **before any model was fitted**.

Only the coverage report (`01_fetch_long_panel.py`) had been seen when this design was written.

## Data

World Bank API only (WDI and the 2025 WGI revision), 217 economies, 1980-2024. Coverage is uneven, and
the scan uses whatever each link has:

| variable | first year | note |
|---|---|---|
| growth, FDI, inflation, exports, remittances, government consumption, investment, life expectancy | 1980 | |
| homicide rate | 1990 | ends 2023 |
| unemployment | 1991 | ILO *modelled* estimates for most economies: smooth, treat with caution |
| tourist arrivals | 1995 | |
| institutions (mean of the six WGI scores, all six required) | 1996 | biennial until 2002 |

## Design (fixed in advance)

- **Sample:** economies with at least 1 million inhabitants in 2000 (or the first year with data). Nothing else is excluded.
- **Variables (12 nodes):** violence = log(1 + homicide rate); institutions; FDI; growth; inflation; unemployment; exports;
  tourism = log(arrivals); remittances; government consumption; investment; life expectancy. Every node is winsorised
  at the pooled 1st and 99th percentiles (after the log transforms). Controls in every regression: log GDP per capita and
  log population (the only ones available for all years, and not themselves nodes).
- **Family of tests:** every ordered pair (132) x cause lagged 1, 2 or 3 years = **396 tests**, one multiplicity family.
- **Specification:** country and year fixed effects; the outcome's own one-year lag as a control (a link must predict
  *changes*); wild cluster bootstrap by country, Webb weights, 999 draws; every link whose first p-value is below 0.01, or among
  the 40 smallest, is re-estimated with 20,000 draws (the smallest p-value with 999 draws is 0.001, which could not pass
  the Benjamini-Hochberg thresholds of the top ranks). A test needs at least 8 countries and 150 observations.
- **Multiplicity:** Benjamini-Hochberg at q = 0.10 across the 396 tests, and Holm at 5%.
- **Calibration:** 10 placebo scans in which each cause is shuffled across years within country; the share of "significant"
  links and the number of BH survivors are the procedure's own false-positive behaviour.
- **Chains:** two surviving links X -> M and M -> Y compose a chain; the indirect effect gets a country-resampling
  bootstrap interval (499 draws).

## Confirmatory hypotheses (declared in advance)

Both come from the 18-country work and are tested on the **global panel excluding the 18 countries of the main study**, i.e. on
data that played no part in suggesting them. Each is confirmed only if p < 0.025 (Bonferroni for two) with the same sign.

- **C1.** Exports (% of GDP), lagged one year, predict *lower* unemployment (coefficient < 0). Excluded sample requires data from 1991.
- **C2.** Violence, lagged one year, predicts *lower* FDI (% of GDP) (coefficient < 0).

The paper's three chain links (violence -> institutions, institutions -> FDI, FDI -> growth; lags 1-3) are reported regardless of the outcome.

## Sensitivity (declared)

(a) 2000-2024 only (what the earlier panel could cover), (b) excluding the 18 countries, (c) the 18 countries alone
(consistency with Modules 13 and 16), (d) clustered (CR1) instead of bootstrap p-values.

## Limitations stated beforehand

Observational, lagged associations: nothing here identifies a causal effect. Several series are modelled or interpolated
by their producers (unemployment, parts of FDI, remittances), homicide coverage is uneven and mostly post-1990, the WGI are
perceptions, and a link that holds across countries on average says little about any one of them.

## Files

`01_fetch_long_panel.py` (download, coverage), `02_scan.py` (scan, placebo, chains, figure), `03_posthoc_checks.py` (post hoc checks), `04_write_results.py` (writes the results block below from the JSON), `data/`, `outputs/`.
Run with the main environment (`.venv`).

<!-- RESULTS:BEGIN -->
## Results

**Scan** (154 economies, 6920 country-years, 1980-2024; the 18 study countries
are 16 of them, because the Bahamas and Belize fall below the 1-million rule).
84 of 396 tests are significant at 5% before correction (about 19.8 expected by chance);
**44 survive Benjamini-Hochberg and 7 survive Holm**. The placebo scans (cause shuffled within country, 10
repetitions) give a false-positive rate of 0.046 (max 0.066) and
0 BH survivors in any scan, so the procedure is calibrated. The 20 strongest survivors (all 44 are in `outputs/global_scan.json`):

| link (cause lagged) | coef. | p | Holm | countries |
|---|---|---|---|---|
| growth -> unemployment@1 | -0.0440 | <0.0001 | yes | 152 |
| growth -> investment@1 | +0.1012 | <0.0001 | yes | 147 |
| gov_consumption -> unemployment@1 | +0.0478 | <0.0001 | yes | 146 |
| growth -> unemployment@2 | -0.0180 | <0.0001 | yes | 152 |
| unemployment -> growth@1 | +0.1506 | <0.0001 | yes | 152 |
| exports -> unemployment@1 | -0.0107 | <0.0001 | yes | 146 |
| unemployment -> gov_consumption@2 | -0.0450 | <0.0001 | yes | 146 |
| inflation -> exports@1 | -0.0126 | 0.0001 |  | 142 |
| gov_consumption -> unemployment@2 | +0.0294 | 0.0001 |  | 146 |
| unemployment -> growth@2 | +0.1293 | 0.0002 |  | 152 |
| violence -> inflation@3 | -5.2301 | 0.0003 |  | 136 |
| unemployment -> gov_consumption@3 | -0.0386 | 0.0004 |  | 146 |
| investment -> unemployment@3 | +0.0145 | 0.0004 |  | 146 |
| life_expectancy -> exports@1 | +0.1113 | 0.0005 |  | 147 |
| growth -> investment@2 | +0.0608 | 0.0006 |  | 147 |
| investment -> exports@2 | +0.0692 | 0.0006 |  | 146 |
| institutions -> growth@2 | -0.0995 | 0.0008 |  | 153 |
| growth -> violence@1 | -0.0029 | 0.0008 |  | 133 |
| life_expectancy -> exports@2 | +0.1243 | 0.0010 |  | 147 |
| FDI -> exports@1 | +0.0698 | 0.0011 |  | 146 |

Many survivors are textbook regularities (growth lowers unemployment: Okun's law; growth raises investment), which is a useful
positive control: the procedure finds known relations when the data have the power to show them. Several are bidirectional
(growth <-> unemployment), and the unemployment series is largely modelled (see the post hoc checks).

**Confirmatory hypotheses** (global panel excluding the 18 study countries; confirmed only if p < 0.025 with the declared sign):

| | link | coef. | p | countries | verdict |
|---|---|---|---|---|---|
| C1 | exports -> unemployment | -0.0094 | 0.0005 | 130 | confirmed |
| C2 | violence -> FDI | -0.5617 | 0.044 | 122 | not confirmed |

**The paper's chain links** (cause lagged 1 / 2 / 3 years; full panel):

| link | lag 1 | lag 2 | lag 3 |
|---|---|---|---|
| violence -> institutions | -0.501 (p 0.0014) | -0.444 (p 0.0043) | -0.405 (p 0.0058) |
| institutions -> FDI | +0.025 (p 0.351) | +0.051 (p 0.017) | +0.019 (p 0.444) |
| FDI -> growth | +0.051 (p 0.033) | +0.023 (p 0.303) | +0.022 (p 0.346) |

**Sensitivity.** From 2000 on: 28 BH survivors, 24 of the 44 main survivors replicate
(same sign, p < 0.05). Excluding the 18 study countries: 45 BH survivors, 44 of 44 replicate. The
18 countries alone: 0 BH survivors and 14 of 44 replicate, consistent with the
earlier null on that panel being a matter of power. Clustered (CR1) instead of bootstrap p-values: 55 survivors, 44 shared.

**Chains** (built from the Holm survivors only: the 44 BH survivors compose 137 two-link chains, too many to bootstrap and mostly
recombinations of the same few relations; a deviation from the design, made after seeing the number of survivors):

- growth -(1)-> unemployment -(2)-> gov_consumption: +0.00198, 95% CI [+0.00099, +0.00351]
- gov_consumption -(1)-> unemployment -(1)-> growth: +0.00719, 95% CI [+0.00340, +0.01288]
- growth -(2)-> unemployment -(2)-> gov_consumption: +0.00081, 95% CI [+0.00032, +0.00148]
- unemployment -(1)-> growth -(1)-> investment: +0.01524, 95% CI [+0.00744, +0.02530]
- exports -(1)-> unemployment -(1)-> growth: -0.00162, 95% CI [-0.00299, -0.00066]
- exports -(1)-> unemployment -(2)-> gov_consumption: +0.00048, 95% CI [+0.00020, +0.00089]

### Post hoc checks (added after seeing the results)

*Exports -> unemployment (C1), excluding the 18 countries.* The ILO's modelled unemployment estimates use GDP growth as an input, which could
create the link; the first rows control for growth.

| specification | coef. | p | countries |
|---|---|---|---|
| baseline | -0.0094 | 0.0005 | 130 |
| control growth t | -0.0105 | <0.0001 | 130 |
| control growth t and lag | -0.0103 | <0.0001 | 130 |
| years 1991 1999 | -0.0107 | 0.252 | 121 |
| years 2000 2023 | -0.0180 | <0.0001 | 130 |
| high income only | -0.0193 | <0.0001 | 42 |
| not high income | -0.0056 | 0.104 | 88 |

*Violence -> institutions, by sample.*

| sample | coef. | p | countries |
|---|---|---|---|
| excluding 18, lag 1 | -0.571 | 0.0029 | 123 |
| excluding 18, lag 2 | -0.492 | 0.016 | 123 |
| excluding 18, lag 3 | -0.399 | 0.039 | 123 |
| from 2000, lag 1 | -0.571 | 0.0029 | 123 |
| from 2000, lag 2 | -0.492 | 0.016 | 123 |
| from 2000, lag 3 | -0.399 | 0.039 | 123 |
| high income only, lag 1 | -0.568 | 0.024 | 43 |
| high income only, lag 2 | -0.430 | 0.137 | 43 |
| high income only, lag 3 | -0.352 | 0.183 | 43 |
| not high income, lag 1 | -0.585 | 0.032 | 80 |
| not high income, lag 2 | -0.471 | 0.085 | 80 |
| not high income, lag 3 | -0.413 | 0.112 | 80 |
| only 18, lag 1 | -0.256 | 0.337 | 16 |
| only 18, lag 2 | -0.103 | 0.689 | 16 |
| only 18, lag 3 | -0.169 | 0.458 | 16 |

## Deviations from the design

1. Chains are built from the Holm survivors, not all BH survivors (see above). 2. `03_posthoc_checks.py` was written after the scan,
and its results are labelled post hoc.
<!-- RESULTS:END -->
