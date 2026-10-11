"""WS4 step 1: state table, one row per state and year (2017 to 2026), with a source for every column.

Columns (hand-over spec, section 4 of the WS4 document):
  state, year
  governor_party                 Democrat / Republican / Independent: governor in office on 1 July
  inspection_frequency_months    average months between a home's two most recent standard inspections
  min_staffing_rule              not collected (P4 not tested, see source column)
  after_cms_guidance             share of the year after the CMS guidance of 28 Apr 2025 (0 to 1)
  ..._source                     one source column per column above
Extra columns: governor_name, cms_guidance_date, inspection_frequency_median_months,
inspection_frequency_n_homes.

Run from the repository root:
    python ws4_policies/01_state_table.py

Output: handover/state_table.parquet (for WS3 and WS4) and a CSV copy in WS4 results.
"""
from datetime import date

import numpy as np
import pandas as pd

from ws4_common import (CMS_GUIDANCE_DATE, CMS_GUIDANCE_SOURCE, US_TERRITORIES, config,
                        results_dir)

YEARS = range(2017, 2027)

# Governor in office on 1 July of each year. Each spell: (first year, party, name).
# A spell holds until the next spell starts. DC has no governor: the Mayor is used.
GOVERNORS = {
    "AL": [(2017, "Republican", "Kay Ivey")],
    "AK": [(2017, "Independent", "Bill Walker"), (2019, "Republican", "Mike Dunleavy")],
    "AZ": [(2017, "Republican", "Doug Ducey"), (2023, "Democrat", "Katie Hobbs")],
    "AR": [(2017, "Republican", "Asa Hutchinson"), (2023, "Republican", "Sarah Huckabee Sanders")],
    "CA": [(2017, "Democrat", "Jerry Brown"), (2019, "Democrat", "Gavin Newsom")],
    "CO": [(2017, "Democrat", "John Hickenlooper"), (2019, "Democrat", "Jared Polis")],
    "CT": [(2017, "Democrat", "Dannel Malloy"), (2019, "Democrat", "Ned Lamont")],
    "DE": [(2017, "Democrat", "John Carney"), (2025, "Democrat", "Matt Meyer")],
    "DC": [(2017, "Democrat", "Muriel Bowser (Mayor)")],
    "FL": [(2017, "Republican", "Rick Scott"), (2019, "Republican", "Ron DeSantis")],
    "GA": [(2017, "Republican", "Nathan Deal"), (2019, "Republican", "Brian Kemp")],
    "HI": [(2017, "Democrat", "David Ige"), (2023, "Democrat", "Josh Green")],
    "ID": [(2017, "Republican", "Butch Otter"), (2019, "Republican", "Brad Little")],
    "IL": [(2017, "Republican", "Bruce Rauner"), (2019, "Democrat", "J. B. Pritzker")],
    "IN": [(2017, "Republican", "Eric Holcomb"), (2025, "Republican", "Mike Braun")],
    "IA": [(2017, "Republican", "Kim Reynolds")],
    "KS": [(2017, "Republican", "Sam Brownback"), (2018, "Republican", "Jeff Colyer"),
           (2019, "Democrat", "Laura Kelly")],
    "KY": [(2017, "Republican", "Matt Bevin"), (2020, "Democrat", "Andy Beshear")],
    "LA": [(2017, "Democrat", "John Bel Edwards"), (2024, "Republican", "Jeff Landry")],
    "ME": [(2017, "Republican", "Paul LePage"), (2019, "Democrat", "Janet Mills")],
    "MD": [(2017, "Republican", "Larry Hogan"), (2023, "Democrat", "Wes Moore")],
    "MA": [(2017, "Republican", "Charlie Baker"), (2023, "Democrat", "Maura Healey")],
    "MI": [(2017, "Republican", "Rick Snyder"), (2019, "Democrat", "Gretchen Whitmer")],
    "MN": [(2017, "Democrat", "Mark Dayton"), (2019, "Democrat", "Tim Walz")],  # DFL
    "MS": [(2017, "Republican", "Phil Bryant"), (2020, "Republican", "Tate Reeves")],
    "MO": [(2017, "Republican", "Eric Greitens"), (2018, "Republican", "Mike Parson"),
           (2025, "Republican", "Mike Kehoe")],
    "MT": [(2017, "Democrat", "Steve Bullock"), (2021, "Republican", "Greg Gianforte")],
    "NE": [(2017, "Republican", "Pete Ricketts"), (2023, "Republican", "Jim Pillen")],
    "NV": [(2017, "Republican", "Brian Sandoval"), (2019, "Democrat", "Steve Sisolak"),
           (2023, "Republican", "Joe Lombardo")],
    "NH": [(2017, "Republican", "Chris Sununu"), (2025, "Republican", "Kelly Ayotte")],
    "NJ": [(2017, "Republican", "Chris Christie"), (2018, "Democrat", "Phil Murphy"),
           (2026, "Democrat", "Mikie Sherrill")],
    "NM": [(2017, "Republican", "Susana Martinez"), (2019, "Democrat", "Michelle Lujan Grisham")],
    "NY": [(2017, "Democrat", "Andrew Cuomo"), (2022, "Democrat", "Kathy Hochul")],
    "NC": [(2017, "Democrat", "Roy Cooper"), (2025, "Democrat", "Josh Stein")],
    "ND": [(2017, "Republican", "Doug Burgum"), (2025, "Republican", "Kelly Armstrong")],
    "OH": [(2017, "Republican", "John Kasich"), (2019, "Republican", "Mike DeWine")],
    "OK": [(2017, "Republican", "Mary Fallin"), (2019, "Republican", "Kevin Stitt")],
    "OR": [(2017, "Democrat", "Kate Brown"), (2023, "Democrat", "Tina Kotek")],
    "PA": [(2017, "Democrat", "Tom Wolf"), (2023, "Democrat", "Josh Shapiro")],
    "RI": [(2017, "Democrat", "Gina Raimondo"), (2021, "Democrat", "Dan McKee")],
    "SC": [(2017, "Republican", "Henry McMaster")],
    "SD": [(2017, "Republican", "Dennis Daugaard"), (2019, "Republican", "Kristi Noem"),
           (2025, "Republican", "Larry Rhoden")],
    "TN": [(2017, "Republican", "Bill Haslam"), (2019, "Republican", "Bill Lee")],
    "TX": [(2017, "Republican", "Greg Abbott")],
    "UT": [(2017, "Republican", "Gary Herbert"), (2021, "Republican", "Spencer Cox")],
    "VT": [(2017, "Republican", "Phil Scott")],
    "VA": [(2017, "Democrat", "Terry McAuliffe"), (2018, "Democrat", "Ralph Northam"),
           (2022, "Republican", "Glenn Youngkin"), (2026, "Democrat", "Abigail Spanberger")],
    "WA": [(2017, "Democrat", "Jay Inslee"), (2025, "Democrat", "Bob Ferguson")],
    # Jim Justice was elected as a Democrat and switched to Republican on 3 Aug 2017.
    "WV": [(2017, "Democrat", "Jim Justice"), (2018, "Republican", "Jim Justice"),
           (2025, "Republican", "Patrick Morrisey")],
    "WI": [(2017, "Republican", "Scott Walker"), (2019, "Democrat", "Tony Evers")],
    "WY": [(2017, "Republican", "Matt Mead"), (2019, "Republican", "Mark Gordon")],
}
GOVERNOR_SOURCE = (
    "Governor in office on 1 July of the year. Compiled from Wikipedia: 'List of current United States "
    "governors' and 'United States gubernatorial elections' 2016 to 2025 (results tables), checked "
    "2026-10-12; mid-term successions from the governor pages (AL 2017, IA 2017, KS 2018, MO 2018, "
    "RI 2021, NY 2021, SD 2025). WV: Justice switched D to R on 3 Aug 2017. MN DFL coded Democrat. "
    "DC has no governor: Mayor used.")

FREQ_YEARS = range(2023, 2027)
FREQ_SOURCE = (
    "shared_dataset/inspections.parquet (CMS Health Deficiencies + Inspection Dates), standard health "
    "inspections only (is_standard True, or survey_type 'Health Standard' for inspections without "
    "findings), same home and day counted once. Per home: months between its two most recent "
    "standard inspections (later one mostly 2024 to 2026); state value = mean over homes. CMS keeps "
    "only each home's three most recent standard inspections, so earlier years cannot be measured: "
    "filled for 2023 to 2026 only (the period of analysis_sample).")
STAFFING_SOURCE = (
    "Not collected. Analysis plan: P4 only if a dated source per state is found by 11 Oct 2026; "
    "none was found, so P4 is not tested.")
DAYS_PER_MONTH = 365.25 / 12


def governor_table():
    rows = []
    for state, spells in GOVERNORS.items():
        for year in YEARS:
            current = [s for s in spells if s[0] <= year][-1]
            rows.append({"state": state, "year": year, "governor_party": current[1],
                         "governor_name": current[2]})
    return pd.DataFrame(rows)


def standard_inspections():
    ins = config.load("inspections", columns=["ccn", "state", "inspection_date", "is_standard",
                                              "survey_type", "source", "territory"])
    ins = ins[~ins["territory"] & ~ins["state"].isin(US_TERRITORIES)]
    std = (((ins["source"] == "fsd") & (ins["is_standard"] == "True"))
           | ((ins["source"] == "inspection_dates_only") & (ins["survey_type"] == "Health Standard")))
    return (ins[std.fillna(False)].drop_duplicates(["ccn", "inspection_date"])
            .sort_values(["ccn", "inspection_date"]))


def inspection_frequency(std):
    """Months between each home's two most recent standard inspections; mean and median per state."""
    last_two = std.groupby("ccn").tail(2)
    per_home = (last_two.groupby("ccn")
                .agg(state=("state", "first"), n=("inspection_date", "size"),
                     first=("inspection_date", "min"), last=("inspection_date", "max")))
    per_home = per_home[per_home["n"] == 2].copy()
    per_home["gap_months"] = (per_home["last"] - per_home["first"]).dt.days / DAYS_PER_MONTH
    out = (per_home.groupby("state")["gap_months"]
           .agg(inspection_frequency_months="mean", inspection_frequency_median_months="median",
                inspection_frequency_n_homes="size")
           .reset_index())
    print(f"Homes with two or more standard inspections: {len(per_home):,} of {std.ccn.nunique():,}; "
          f"later inspection in 2024 or after: {(per_home['last'].dt.year >= 2024).mean():.1%}")
    return out, per_home


def check_frequency(std, freq):
    """Check: compare with a count-based measure (standard inspections per home in 2024 and 2025)."""
    in_window = std[std["inspection_date"].dt.year.isin([2024, 2025])]
    homes = std.groupby("state")["ccn"].nunique()
    count = in_window.groupby("state").size()
    months_per_inspection = (24 * homes / count).rename("count_based_months").reset_index()
    both = freq.merge(months_per_inspection, on="state")
    r = np.corrcoef(both["inspection_frequency_months"], both["count_based_months"])[0, 1]
    print(f"Check: correlation with count-based measure (2024-2025) across states: r = {r:.2f}")
    return both


def guidance_share(year):
    start, end = date(year, 1, 1), date(year, 12, 31)
    g = date.fromisoformat(CMS_GUIDANCE_DATE)
    if g <= start:
        return 1.0
    if g > end:
        return 0.0
    return round(((end - g).days + 1) / ((end - start).days + 1), 3)


def main():
    table = governor_table()
    table["governor_party_source"] = GOVERNOR_SOURCE

    std = standard_inspections()
    freq, _ = inspection_frequency(std)
    check = check_frequency(std, freq)
    table = table.merge(freq, on="state", how="left")
    off = ~table["year"].isin(FREQ_YEARS)
    table.loc[off, ["inspection_frequency_months", "inspection_frequency_median_months",
                    "inspection_frequency_n_homes"]] = np.nan
    table["inspection_frequency_months_source"] = FREQ_SOURCE

    table["min_staffing_rule"] = pd.Series(pd.NA, index=table.index, dtype="string")
    table["min_staffing_rule_source"] = STAFFING_SOURCE

    table["after_cms_guidance"] = table["year"].map(guidance_share)
    table["cms_guidance_date"] = pd.Timestamp(CMS_GUIDANCE_DATE)
    table["after_cms_guidance_source"] = (
        "Share of the calendar year on or after 28 Apr 2025 (2025: 248 of 365 days). P1 itself uses "
        "the inspection date of each report. " + CMS_GUIDANCE_SOURCE)

    cols = ["state", "year", "governor_party", "inspection_frequency_months", "min_staffing_rule",
            "after_cms_guidance", "governor_party_source", "inspection_frequency_months_source",
            "min_staffing_rule_source", "after_cms_guidance_source", "governor_name",
            "cms_guidance_date", "inspection_frequency_median_months", "inspection_frequency_n_homes"]
    table = table[cols].sort_values(["state", "year"]).reset_index(drop=True)
    table["year"] = table["year"].astype("int64")
    table["inspection_frequency_months"] = table["inspection_frequency_months"].round(2)
    table["inspection_frequency_median_months"] = table["inspection_frequency_median_months"].round(2)
    table["inspection_frequency_n_homes"] = table["inspection_frequency_n_homes"].astype("Int64")

    # Checks before saving
    assert table["state"].nunique() == 51 and len(table) == 51 * len(YEARS)
    assert not table.duplicated(["state", "year"]).any()
    assert table["governor_party"].notna().all()
    assert table.loc[~off, "inspection_frequency_months"].notna().all()

    print(f"\nState table: {len(table)} rows, {table.state.nunique()} states, years "
          f"{table.year.min()} to {table.year.max()}")
    print("Governor party by year (number of states):")
    print(pd.crosstab(table["year"], table["governor_party"]).to_string())
    f = table[table.year == 2025][["state", "inspection_frequency_months",
                                   "inspection_frequency_median_months", "inspection_frequency_n_homes"]]
    print("\nInspection frequency (months), across states:")
    print(f["inspection_frequency_months"].describe().round(2).to_string())

    config.save_handover(table, "state_table")
    out = results_dir()
    table.to_csv(out / "state_table.csv", index=False)
    check.round(2).to_csv(out / "state_table_frequency_check.csv", index=False)
    print(f"CSV copies in {out}")


if __name__ == "__main__":
    main()
