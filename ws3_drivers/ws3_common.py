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
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

RESULTS_DIR = config.DATA_DIR.parent / "06 Workstreams" / "WS3_Drivers" / "WS3 results"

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
    "prov_county_parish": "county_raw",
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
    "n_citations": "Citations in the same inspection (count)",
    "inspection_month": "Month of the inspection (1 to 12)",
}


CHECKS = ["none", "no_unclear", "rule_only", "no_staffing"]


def add_run_args(ap):
    """Command line options shared by all WS3 scripts."""
    ap.add_argument("--data", choices=["test", "full"], default="test",
                    help="test = test set, full = analysis_sample.parquet")
    ap.add_argument("--group", choices=["G1", "G2"], default="G1",
                    help="full data only: same-harm group (G1 primary, G2 secondary)")
    ap.add_argument("--check", choices=CHECKS, default="none",
                    help="robustness check of the analysis plan (step 9): no_unclear = only reports "
                         "without 'unclear' in the facts, rule_only = only reports kept by the "
                         "selection rule, no_staffing = without nurse staffing and turnover")
    return ap


def run_tag(args):
    """Suffix for output files: test, full, full_G2, full_rule_only, ..."""
    tag = args.data
    if args.data == "full" and args.group != "G1":
        tag += f"_{args.group}"
    if args.check != "none":
        tag += f"_{args.check}"
    return tag


def is_main_run(args):
    return args.group == "G1" and args.check == "none"


def load_data(which="test", group="G1", check="none", extra=()):
    """Citations with outcome and raw driver columns.

    which = "test" (test set) or "full" (analysis_sample.parquet, rows of the same-harm `group`).
    check = "no_unclear" / "rule_only" keep only the rows of that robustness check (full data only).
    extra = further columns to keep as they are (e.g. n_citations, inspection_date).
    """
    cols = ID_COLS + ["lenient"] + list(RAW_COLS) + list(extra)
    if which == "test":
        if check in ("no_unclear", "rule_only"):
            raise SystemExit(f"--check {check} needs the language model facts: use --data full")
        df = config.load_testset(columns=cols)
    elif which == "full":
        df = config.load_handover("analysis_sample")
        df = df[df["same_harm_group"] == group]
        if check == "no_unclear":
            df = df[~df["fact_any_unclear"].astype(bool)]
        elif check == "rule_only":
            df = df[df["selected_by_rule"].astype(bool)]
        df = df[cols]
    else:
        raise ValueError("which must be 'test' or 'full'")
    return df.rename(columns=RAW_COLS).reset_index(drop=True)


def controls_for(check):
    """Model B controls; the no_staffing check drops nurse staffing and turnover (Aug 2026 snapshots)."""
    if check == "no_staffing":
        return [c for c in CONTROLS if c not in ("staffing_hprd", "turnover_10pp")]
    return CONTROLS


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


# Controls of Model B (analysis plan, section 3). Used by 03_model_b.py and 04_county_census.py.
CONTROLS = ["women_10pp", "avg_age", "dual_10pp", "dementia_10pp", "owner_non_profit",
            "owner_government", "chain", "beds_100", "staffing_hprd", "turnover_10pp",
            "type_complaint_only", "type_both", "year"]


def fit_logit(df, focal, n_race, controls=CONTROLS):
    """Fixed-effects logit with clustered errors. Returns the result, the rows used and notes."""
    d = df.copy()
    # States without variation in the outcome: no within-state information (perfect separation).
    var = d.groupby("state")["lenient"].transform(lambda s: s.nunique() > 1)
    dropped = int((~var).sum())
    d = d[var].reset_index(drop=True)

    X = d[focal + controls].astype(float).copy()
    for c in controls:                                    # median plus missing indicator
        miss = X[c].isna()
        if miss.any():
            X[c] = X[c].fillna(X[c].median())
            # An indicator whose missing rows all have the same outcome cannot be estimated
            # (perfect separation, e.g. one row without beds); then only the median is used.
            if d.loc[miss.to_numpy(), "lenient"].nunique() > 1:
                X[f"{c}_missing"] = miss.astype(float)
            else:
                print(f"  note: {c} missing in {int(miss.sum())} rows, all with the same outcome: "
                      f"median only, no missing indicator")
    X = X.loc[:, X.nunique() > 1]                         # drop constant columns
    states = pd.get_dummies(d["state"], prefix="state", drop_first=True, dtype=float)
    X = sm.add_constant(pd.concat([X, states], axis=1))

    groups = pd.factorize(d["ccn"])[0]
    res = sm.Logit(d["lenient"].astype(float), X).fit(
        method="newton", maxiter=200, disp=False, cov_type="cluster", cov_kwds={"groups": groups})
    if not res.mle_retvals.get("converged", True):
        print("  WARNING: model did not converge")
    notes = (f"rows {len(d):,} of {n_race:,} with race data (left out {dropped} rows in states "
             f"without variation), homes {d.ccn.nunique():,}, states {d.state.nunique()}")
    return res, len(d), notes


def rows_for(model, res, n_used, terms):
    ci = res.conf_int()
    out = []
    for t in terms:
        if t not in res.params:
            continue
        out.append({"model": model, "term": t, "label": LABELS.get(t, t),
                    "odds_ratio": float(np.exp(res.params[t])),
                    "ci_low": float(np.exp(ci.loc[t, 0])), "ci_high": float(np.exp(ci.loc[t, 1])),
                    "p_value": float(res.pvalues[t]), "n_used": int(n_used)})
    return out


def results_dir():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR
