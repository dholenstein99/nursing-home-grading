"""WS3 step 3: Model B, the bias test (the one confirmatory test of WS3).

Analysis plan, section 3 (frozen 4 Oct 2026):
    lenient ~ Black share + women + age + dual + dementia + owner type + chain + size + staffing
              + inspection type + year + state fixed effects
    Logistic regression, standard errors clustered by home (ccn). Missing controls: median plus a
    missing indicator. Only rows with race data; report the share used. Report the odds ratio per
    10 percentage points with 95% interval, whether or not a link shows up.
    Secondary (Holm-corrected): top-quarter definition, and the coefficients of Hispanic share,
    women, age and dual.

Choices the plan leaves open (written in the chat with the team):
  * States in which every citation of the model sample has the same outcome (all lenient or none)
    carry no information within the state and make the fixed-effects logit break down
    (perfect separation). They are left out; the number of rows left out is printed and n_used
    counts only the rows that enter the model.
  * Medians for the missing controls are taken from the model sample.
  * year enters linearly (as in WS2).
  * Hispanic share: added to the main model (so it is compared at the same Black share), on rows
    that also have the Hispanic share.
  * Holm family: the five secondary tests (top quarter, Hispanic, women, age, dual).
    The primary test (Black share per 10 pp) is a single test: p_holm = p_value.

Run from the repository root:
    python ws3_drivers/03_model_b.py              # test set (default)
    python ws3_drivers/03_model_b.py --data full  # analysis_sample.parquet (about 18 Oct)

Output:
    04 Dataset/handover/bias_result_<test|full>.parquet  (model, term, odds_ratio, ci_low, ci_high,
        p_value, p_holm, n_used, plus role and label)
    Teams 06 Workstreams/WS3_Drivers/WS3 results/model_b_<test|full>.csv (the same table, readable in Excel)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from ws3_common import LABELS, add_black_top_quarter, build_drivers, load_data, results_dir

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import save_handover  # noqa: E402

CONTROLS = ["women_10pp", "avg_age", "dual_10pp", "dementia_10pp", "owner_non_profit",
            "owner_government", "chain", "beds_100", "staffing_hprd", "turnover_10pp",
            "type_complaint_only", "type_both", "year"]
SECONDARY = {("B_top_quarter", "black_top_quarter"), ("B_hispanic", "hispanic_10pp"),
             ("B_main", "women_10pp"), ("B_main", "avg_age"), ("B_main", "dual_10pp")}


def fit_logit(df, focal, n_race):
    """Fixed-effects logit with clustered errors. Returns the result, the rows used and notes."""
    d = df.copy()
    # States without variation in the outcome: no within-state information (perfect separation).
    var = d.groupby("state")["lenient"].transform(lambda s: s.nunique() > 1)
    dropped = int((~var).sum())
    d = d[var].reset_index(drop=True)

    X = d[focal + CONTROLS].astype(float).copy()
    for c in CONTROLS:                                    # median plus missing indicator
        miss = X[c].isna()
        if miss.any():
            X[c] = X[c].fillna(X[c].median())
            X[f"{c}_missing"] = miss.astype(float)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["test", "full"], default="test")
    args = ap.parse_args()

    df = add_black_top_quarter(build_drivers(load_data(args.data)))
    n_all = len(df)
    race = df[df["black_10pp"].notna()].reset_index(drop=True)
    print(f"Data: {args.data}. Citations {n_all:,}; with race data {len(race):,} "
          f"({len(race) / n_all:.1%}); lenient in race sample {race.lenient.mean():.1%}")

    results = []
    specs = [
        ("B_main", race, ["black_10pp"], ["black_10pp"] + CONTROLS),
        ("B_top_quarter", race, ["black_top_quarter"], ["black_top_quarter"]),
        ("B_hispanic", race[race["hispanic_10pp"].notna()], ["black_10pp", "hispanic_10pp"],
         ["hispanic_10pp"]),
    ]
    for name, data, focal, report_terms in specs:
        res, n_used, notes = fit_logit(data, focal, len(race))
        print(f"{name}: {notes}")
        results += rows_for(name, res, n_used, report_terms)

    tab = pd.DataFrame(results)
    tab["role"] = "control"
    tab.loc[(tab.model == "B_main") & (tab.term == "black_10pp"), "role"] = "primary"
    sec = tab.apply(lambda r: (r.model, r.term) in SECONDARY, axis=1)
    tab.loc[sec, "role"] = "secondary"
    tab["p_holm"] = np.nan
    tab.loc[tab.role == "primary", "p_holm"] = tab.loc[tab.role == "primary", "p_value"]
    tab.loc[sec, "p_holm"] = multipletests(tab.loc[sec, "p_value"], method="holm")[1]
    tab["share_of_all_rows"] = tab["n_used"] / n_all
    tab = tab[["model", "term", "odds_ratio", "ci_low", "ci_high", "p_value", "p_holm", "n_used",
               "role", "label", "share_of_all_rows"]]

    show = tab[tab.role != "control"].copy()
    print("\nPrimary and secondary tests (odds ratio, 95% interval):")
    print(show[["model", "label", "odds_ratio", "ci_low", "ci_high", "p_value", "p_holm", "n_used"]]
          .round(3).to_string(index=False))

    save_handover(tab, f"bias_result_{args.data}")
    out = results_dir() / f"model_b_{args.data}.csv"
    tab.to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
