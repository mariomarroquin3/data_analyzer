"""
01_fetch_long_panel.py
════════════════════════════════════════════════════════════════════════
Global link scan, step 1 -- a long country-year panel (1980-2024) from the World Bank API.

Twelve variables (the nine of Module 13 plus three more), every economy the API lists, no modelling.
The coverage report (observations per variable and year, per region) is printed and saved BEFORE any
model is fitted, so the sample rules in README.md can be fixed without looking at results.

Output (global_link_scan/data/): long_panel.csv, countries.csv, coverage.json, coverage_by_year.csv
════════════════════════════════════════════════════════════════════════
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

OUT = Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)
YEARS = (1980, 2024)

WGI_DIMS = {"RL": "rule_of_law", "PV": "political_stability", "CC": "control_corruption",
            "VA": "voice_accountability", "GE": "government_effectiveness", "RQ": "regulatory_quality"}
WDI = {
    "gdp_growth": "NY.GDP.MKTP.KD.ZG",
    "gdp_per_capita": "NY.GDP.PCAP.CD",
    "population": "SP.POP.TOTL",
    "fdi_percent_gdp": "BX.KLT.DINV.WD.GD.ZS",
    "unemployment": "SL.UEM.TOTL.ZS",
    "inflation": "FP.CPI.TOTL.ZG",
    "exports_percent_gdp": "NE.EXP.GNFS.ZS",
    "homicide_rate": "VC.IHR.PSRC.P5",
    "tourist_arrivals": "ST.INT.ARVL",
    "remittances_percent_gdp": "BX.TRF.PWKR.DT.GD.ZS",
    "gov_consumption_percent_gdp": "NE.CON.GOVT.ZS",
    "investment_percent_gdp": "NE.GDI.TOTL.ZS",
    "life_expectancy": "SP.DYN.LE00.IN",
}
INDICATORS = dict(WDI)
for k, name in WGI_DIMS.items():
    INDICATORS[name] = f"GOV_WGI_{k}.SC"

SESSION = requests.Session()


def get_json(url, tries=6):
    last = None
    for attempt in range(tries):
        try:
            r = SESSION.get(url, timeout=60)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}"
        except Exception as e:                       # transient failures must not drop a series silently
            last = e
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed after {tries} attempts: {url}: {last}")


def fetch_indicator(item):
    name, code = item
    rows, page = [], 1
    while True:
        js = get_json(f"https://api.worldbank.org/v2/country/all/indicator/{code}?format=json&per_page=1000"
                      f"&date={YEARS[0]}:{YEARS[1]}&page={page}")
        meta, data = js[0], (js[1] or [])
        rows += [(o["countryiso3code"], int(o["date"]), o["value"]) for o in data
                 if o.get("value") is not None and o.get("countryiso3code")]
        if page >= int(meta["pages"]):
            break
        page += 1
    return name, rows


print("== World Bank country list")
js = get_json("https://api.worldbank.org/v2/country?format=json&per_page=400")
countries = pd.DataFrame([{
    "iso3": c["id"], "name": c["name"], "region": c["region"]["value"].strip(), "income": c["incomeLevel"]["value"].strip()}
    for c in js[1] if c["region"]["id"] != "NA"])
print(f"   {len(countries)} economies (aggregates removed)")

print(f"== Downloading {len(INDICATORS)} indicators, {YEARS[0]}-{YEARS[1]}")
with ThreadPoolExecutor(max_workers=8) as ex:
    results = list(ex.map(fetch_indicator, INDICATORS.items()))
long = pd.concat([pd.DataFrame(rows, columns=["iso3", "year", "value"]).assign(var=name) for name, rows in results])
wide = long.pivot_table(index=["iso3", "year"], columns="var", values="value").reset_index()
wide = wide[wide["iso3"].isin(countries["iso3"])].copy()
wgi = list(WGI_DIMS.values())
wide["inst_avg"] = wide[wgi].mean(axis=1, skipna=False)          # same definition as the main pipeline: mean of the six scores, all six required
wide["n_wgi"] = wide[wgi].notna().sum(axis=1)
print(f"   panel: {len(wide)} country-years, {wide['iso3'].nunique()} economies")

print("== Coverage (reported BEFORE any modelling)")
vars_ = ["gdp_growth", "gdp_per_capita", "population", "fdi_percent_gdp", "unemployment", "inflation", "exports_percent_gdp",
         "homicide_rate", "tourist_arrivals", "remittances_percent_gdp", "gov_consumption_percent_gdp", "investment_percent_gdp",
         "life_expectancy", "inst_avg"]
cov_year = wide.groupby("year")[vars_].count()
print("   non-missing observations by year (selected years):")
print(cov_year.loc[[1980, 1985, 1990, 1995, 1996, 1998, 2000, 2005, 2010, 2015, 2020, 2024]].to_string())
cov_var = {v: {"n_obs": int(wide[v].notna().sum()), "first_year": int(wide.loc[wide[v].notna(), "year"].min()),
               "n_economies": int(wide.loc[wide[v].notna(), "iso3"].nunique())} for v in vars_}
for v, c in cov_var.items():
    print(f"   {v:<30} obs {c['n_obs']:>6} | economies {c['n_economies']:>4} | first year {c['first_year']}")

wide.to_csv(OUT / "long_panel.csv", index=False)
countries.to_csv(OUT / "countries.csv", index=False)
cov_year.to_csv(OUT / "coverage_by_year.csv")
json.dump({"years": list(YEARS), "n_country_years": int(len(wide)), "n_economies": int(wide["iso3"].nunique()), "variables": cov_var},
          open(OUT / "coverage.json", "w"), indent=2)
print(f"saved to {OUT}")
