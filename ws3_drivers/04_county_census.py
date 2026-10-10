"""WS3 check (step 9): Model B with the county share of Black residents (US Census ACS 5-year).

Why: the home's own Black share (CMS resident file) is missing for about half of the citations,
because CMS hides small counts (not missing at random). The analysis plan therefore checks the
result with the share of Black residents in the home's county, which exists for every home.

What the script does:
  1. Downloads the ACS 5-year county table B02001 (race): total population (B02001_001E) and
     Black or African American alone (B02001_003E). Saved once as a CSV in WS3 results and reused
     afterwards, so later runs use exactly the same numbers.
  2. Matches every home to its county by state + county name (prov_county_parish), with fixed
     rules for name forms (County / Parish / Borough / city, "St." / "Saint", Connecticut planning
     regions, District of Columbia). Unmatched names are printed.
  3. Runs Model B exactly as in 03_model_b.py, with the county share in place of the home's share:
       B_county_all   all citations with a county match
       B_county_race  only citations that also have the home's own share (same rows as B_main),
                      to see whether the county proxy gives the same answer on the same rows
  4. Prints the correlation between the county share and the home's own share (where both exist).

Census API key: free, request at https://api.census.gov/data/key_signup.html and put it into
config_local.py (never into this repository):
    CENSUS_KEY = "your key"

Run from the repository root:
    python ws3_drivers/04_county_census.py              # test set (default)
    python ws3_drivers/04_county_census.py --data full  # analysis_sample.parquet, group G1
    python ws3_drivers/04_county_census.py --year 2023  # another ACS 5-year vintage (default 2024)

Output (Teams 06 Workstreams/WS3_Drivers/WS3 results):
    acs_county_black_<year>.csv   the downloaded county table (input, reused)
    county_match_<data>.csv       homes without a county match
    model_b_county_<data>.csv     odds ratios per 10 percentage points of the county share
"""
import argparse
import json
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from ws3_common import (add_run_args, build_drivers, controls_for, fit_logit, load_data,
                        results_dir, rows_for, run_tag)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

STATE_FIPS = {
    "01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA", "08": "CO", "09": "CT", "10": "DE",
    "11": "DC", "12": "FL", "13": "GA", "15": "HI", "16": "ID", "17": "IL", "18": "IN", "19": "IA",
    "20": "KS", "21": "KY", "22": "LA", "23": "ME", "24": "MD", "25": "MA", "26": "MI", "27": "MN",
    "28": "MS", "29": "MO", "30": "MT", "31": "NE", "32": "NV", "33": "NH", "34": "NJ", "35": "NM",
    "36": "NY", "37": "NC", "38": "ND", "39": "OH", "40": "OK", "41": "OR", "42": "PA", "44": "RI",
    "45": "SC", "46": "SD", "47": "TN", "48": "TX", "49": "UT", "50": "VT", "51": "VA", "53": "WA",
    "54": "WV", "55": "WI", "56": "WY",
}
# CMS names that differ from the Census names beyond the general rules (state, CMS name) -> Census key
OVERRIDES = {
    ("DC", "the district"): "districtofcolumbia",
    ("MN", "lake of  woods"): "lakeofthewoods",
    ("MN", "lake of woods"): "lakeofthewoods",
    ("PA", "northumberlnd"): "northumberland",
    ("LA", "e. baton rouge"): "eastbatonrouge",
    ("NE", "scott bluff"): "scottsbluff",
    ("CT", "capitol"): "capitol",
    ("CT", "greater bridgeport"): "greaterbridgeport",
    ("CT", "lower ct river vly"): "lowerconnecticutrivervalley",
    ("CT", "naugatuck vly"): "naugatuckvalley",
    ("CT", "northeastern ct"): "northeasternconnecticut",
    ("CT", "nw hills"): "northwesthills",
    ("CT", "south central ct"): "southcentralconnecticut",
    ("CT", "southeastern ct"): "southeasternconnecticut",
    ("CT", "western ct"): "westernconnecticut",
}
SUFFIXES = [" city and borough", " planning region", " census area", " municipality", " borough",
            " county", " parish"]


def name_key(name):
    """Comparable county key: lower case, no accents, suffixes removed, 'saint' -> 'st', no spaces."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower().strip()
    for suf in SUFFIXES:
        if s.endswith(suf):
            s = s[: -len(suf)]
            break
    s = re.sub(r"\bsaint\b", "st", s)
    return re.sub(r"[^a-z]", "", s)


def get_acs(year):
    """County table from the Census API, cached as a CSV in WS3 results."""
    path = results_dir() / f"acs_county_black_{year}.csv"
    if path.exists():
        return pd.read_csv(path, dtype={"fips": str})
    try:
        import config_local
        key = config_local.CENSUS_KEY
    except (ImportError, AttributeError):
        sys.exit('No CENSUS_KEY in config_local.py. Request a free key at '
                 'https://api.census.gov/data/key_signup.html and add the line CENSUS_KEY = "..."')
    url = (f"https://api.census.gov/data/{year}/acs/acs5?get=NAME,B02001_001E,B02001_003E"
           f"&for=county:*&in=state:*&key={key}")
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            rows = json.loads(r.read().decode())
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Census download failed for ACS 5-year {year}: {e}. "
                 f"Check the key (activated via the e-mail link?) or try --year {year - 1}.")
    acs = pd.DataFrame(rows[1:], columns=rows[0])
    acs = acs[acs["state"].isin(STATE_FIPS)].copy()
    acs["state_abbr"] = acs["state"].map(STATE_FIPS)
    acs["fips"] = acs["state"] + acs["county"]
    acs["county_name"] = acs["NAME"].str.split(",").str[0]
    acs["population"] = acs["B02001_001E"].astype(int)
    acs["black_population"] = acs["B02001_003E"].astype(int)
    acs["county_black_pct"] = 100 * acs["black_population"] / acs["population"]
    acs["acs_year"] = year
    acs = acs[["fips", "state_abbr", "county_name", "population", "black_population",
               "county_black_pct", "acs_year"]]
    acs.to_csv(path, index=False)
    print(f"Downloaded ACS 5-year {year}: {len(acs):,} counties. Saved {path}")
    return acs


def match_counties(df, acs):
    acs = acs.copy()
    acs["key"] = acs["county_name"].map(name_key)
    dup = acs.duplicated(["state_abbr", "key"], keep=False)
    if dup.any():
        print(f"Note: {dup.sum()} Census counties share a key within their state: "
              f"{acs.loc[dup, ['state_abbr', 'county_name']].values.tolist()}")
    lookup = acs.drop_duplicates(["state_abbr", "key"]).set_index(["state_abbr", "key"])

    out = df.copy()
    cms = out["county_raw"].astype("string").str.strip().str.lower()
    keys = [OVERRIDES.get((st, c), name_key(c)) if pd.notna(c) else None
            for st, c in zip(out["state"], cms)]
    idx = pd.MultiIndex.from_arrays([out["state"].astype(str), keys])
    found = lookup.reindex(idx)
    out["county_fips"] = found["fips"].to_numpy()
    out["county_black_pct"] = found["county_black_pct"].to_numpy()
    out["county_black_10pp"] = out["county_black_pct"] / 10
    return out


def main():
    ap = add_run_args(argparse.ArgumentParser())
    ap.add_argument("--year", type=int, default=2024, help="ACS 5-year vintage (2024 = 2020-2024)")
    args = ap.parse_args()

    tag = run_tag(args)
    df = build_drivers(load_data(args.data, args.group, args.check))

    acs = get_acs(args.year)
    df = match_counties(df, acs)

    matched = df["county_fips"].notna()
    print(f"Data: {tag}, ACS 5-year {args.year}. County matched for {matched.sum():,} of "
          f"{len(df):,} citations ({matched.mean():.1%}); {df.loc[matched, 'county_fips'].nunique():,} counties")
    miss = (df.loc[~matched, ["state", "county_raw"]].value_counts().rename("citations").reset_index())
    if len(miss):
        print("Not matched (state, county, citations):")
        print(miss.to_string(index=False))
    out = results_dir()
    miss.to_csv(out / f"county_match_{tag}.csv", index=False)

    both = df[matched & df["black_pct"].notna()]
    r = np.corrcoef(both["black_pct"], both["county_black_pct"])[0, 1]
    print(f"Correlation of the home's own Black share with the county share: r = {r:.2f} "
          f"(n = {len(both):,} citations with both)")

    all_rows = df[matched].reset_index(drop=True)
    race_rows = df[matched & df["black_10pp"].notna()].reset_index(drop=True)
    results = []
    for name, data in [("B_county_all", all_rows), ("B_county_race", race_rows)]:
        res, n_used, notes = fit_logit(data, ["county_black_10pp"], len(data), controls_for(args.check))
        print(f"{name}: {notes.replace('with race data', 'in this sample')}")
        results += rows_for(name, res, n_used, ["county_black_10pp"])

    tab = pd.DataFrame(results)
    tab["label"] = "County share of Black residents, ACS (per 10 pp)"
    tab["role"] = "check"
    tab["acs_year"] = args.year
    tab["share_of_all_rows"] = tab["n_used"] / len(df)
    tab["corr_home_vs_county"] = r
    print("\nCounty check (odds ratio per 10 pp of the county share, 95% interval):")
    print(tab[["model", "odds_ratio", "ci_low", "ci_high", "p_value", "n_used"]].round(3).to_string(index=False))
    path = out / f"model_b_county_{tag}.csv"
    tab.to_csv(path, index=False)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
