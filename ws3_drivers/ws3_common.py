"""WS3 Drivers: shared data preparation for all WS3 scripts.

Builds one row per citation (ccn + eventid + tag) with the outcome `lenient` and the drivers
fixed in the analysis plan (section 3 of the WS3 workstream document, frozen 4 Oct 2026).

Scaling (chosen so the odds ratios are easy to read; written in the chat with the team):
  * resident shares (Black, Hispanic, women, dual, dementia): per 10 percentage points
  * average age: per year
  * certified beds: per 100 beds
  * nurse staffing: per hour per resident per day
  * staff turnover: per 10 percentage points
  * year: linear, per year
Owner type groups: for profit / non profit / government (from prov_ownership_type).
Chain: yes if prov_chain_id is filled.
Inspection type: standard only / complaint only / both (is_standard, is_complaint).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

RESULTS_DIR = config.DATA_DIR.parent / "06 Workstreams" / "WS3 results"

ID_COLS = ["ccn", "eventid", "tag", "state", "year", "is_standard", "is_complaint"]
RAW_COLS = {
    "res_bene_race_black_pct": "black_pct",
    "res_bene_race_hspnc_pct": "hispanic_pct",
    "res_bene_feml_pct": "women_pct",
    "res_bene_avg_age": "avg_age",
    "res_bene_dual_pct": "dual_pct",
    "res_bene_cc_bh_alz_nonalzdem_v2_pct": "dementia_pct",
    "prov_ownership_type": "ownership_raw",
    "prov_chain_id": "chain_id",
    "prov_number_of_certified_beds": "beds",
    "prov_reported_total_nurse_staffing_hours_per_resident_per_day": "staffing_hprd",
    "prov_total_nursing_staff_turnover": "turnover_pct",
}

# Model-ready driver columns (numeric) and a readable label for tables and figures.
LABELS = {
    "black_10pp": "Share of Black residents (per 10 pp)",
    "hispanic_10pp": "Share of Hispanic residents (per 10 pp)",
    "women_10pp": "Share of women (per 10 pp)",
    "avg_age": "Average age (per year)",
    "dual_10pp": "Share with Medicare and Medicaid (per 10 pp)",
    "dementia_10pp": "Share with dementia (per 10 pp)",
    "owner_non_profit": "Owner: non profit (vs for profit)",
    "owner_government": "Owner: government (vs for profit)",
    "chain": "Part of a chain",
    "beds_100": "Certified beds (per 100)",
    "staffing_hprd": "Nurse staffing (hours per resident per day)",
    "turnover_10pp": "Staff turnover (per 10 pp)",
    "type_complaint_only": "Inspection: complaint only (vs standard only)",
    "type_both": "Inspection: both (vs standard only)",
    "year": "Inspection year",
    "governor_democrat": "Governor: Democrat",
    "black_top_quarter": "Home in top quarter of Black share within its state",
}


def load_data(which="test"):
    """Citations with outcome and raw driver columns. which = "test" or "full"."""
    cols = ID_COLS + ["lenient"] + list(RAW_COLS)
    if which == "test":
        df = config.load_testset(columns=cols)
    elif which == "full":
        df = config.load_handover("analysis_sample")
        df = df[df["same_harm_group"] == "G1"]          # primary: fracture caused by a care failure
        df = df[cols]
    else:
        raise ValueError("which must be 'test' or 'full'")
    return df.rename(columns=RAW_COLS).reset_index(drop=True)


def build_drivers(df):
    """Add the model-ready driver columns to the output of load_data()."""
    out = df.copy()
    out["lenient"] = out["lenient"].astype(bool).astype(int)
    out["year"] = out["year"].astype(float)
    for c in ["black_pct", "hispanic_pct", "women_pct", "avg_age", "dual_pct", "dementia_pct",
              "beds", "staffing_hprd", "turnover_pct"]:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)

    out["black_10pp"] = out["black_pct"] / 10
    out["hispanic_10pp"] = out["hispanic_pct"] / 10
    out["women_10pp"] = out["women_pct"] / 10
    out["dual_10pp"] = out["dual_pct"] / 10
    out["dementia_10pp"] = out["dementia_pct"] / 10
    out["beds_100"] = out["beds"] / 100
    out["turnover_10pp"] = out["turnover_pct"] / 10

    own = out["ownership_raw"].astype("string").str.lower()
    out["owner_group"] = np.select(
        [own.str.startswith("for profit").fillna(False),
         own.str.startswith("non profit").fillna(False),
         own.str.startswith("government").fillna(False)],
        ["for profit", "non profit", "government"], default="unknown")
    out["owner_non_profit"] = (out["owner_group"] == "non profit").astype(float)
    out["owner_government"] = (out["owner_group"] == "government").astype(float)
    out.loc[out["owner_group"] == "unknown", ["owner_non_profit", "owner_government"]] = np.nan

    out["chain"] = out["chain_id"].notna().astype(float)

    out["is_standard"] = out["is_standard"].astype(bool)
    out["is_complaint"] = out["is_complaint"].astype(bool)
    out["inspection_type"] = np.select(
        [out.is_standard & ~out.is_complaint, ~out.is_standard & out.is_complaint,
         out.is_standard & out.is_complaint],
        ["standard only", "complaint only", "both"], default="other")
    out["type_complaint_only"] = (out["inspection_type"] == "complaint only").astype(float)
    out["type_both"] = (out["inspection_type"] == "both").astype(float)
    return out


def add_black_top_quarter(df):
    """Secondary definition: home is in the top quarter of Black share among the homes of its state.

    Computed on homes (one value per ccn), among homes with race data. Ties at zero: a home with
    0% Black residents is never in the top quarter (in many states most homes show 0%).
    """
    homes = df.dropna(subset=["black_pct"]).drop_duplicates("ccn")[["ccn", "state", "black_pct"]]
    q75 = homes.groupby("state")["black_pct"].quantile(0.75).rename("q75_state")
    out = df.merge(q75, left_on="state", right_index=True, how="left")
    out["black_top_quarter"] = np.where(
        out["black_pct"].isna(), np.nan,
        ((out["black_pct"] >= out["q75_state"]) & (out["black_pct"] > 0)).astype(float))
    return out.drop(columns="q75_state")


def add_governor_party(df):
    """Governor party in the inspection year from WS4's state_table (if it exists yet)."""
    path = config.HANDOVER / "state_table.parquet"
    if not path.exists():
        print("state_table.parquet (WS4) not there yet: governor party left out.")
        return df, False
    st = pd.read_parquet(path, columns=["state", "year", "governor_party"])
    st["year"] = st["year"].astype(float)
    out = df.merge(st, on=["state", "year"], how="left")
    party = out["governor_party"].astype("string").str.lower()
    out["governor_democrat"] = np.where(party.isna(), np.nan, party.str.startswith("d").astype(float))
    return out.drop(columns="governor_party"), True


def results_dir():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR
