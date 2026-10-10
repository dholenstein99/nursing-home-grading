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
  * Medians for the missing controls are taken from the model sample. A missing indicator whose
    missing rows all have the same outcome cannot be estimated (perfect separation); then only the
    median is used and a note is printed (does not occur in the test-set run of B_main).
  * year enters linearly (as in WS2).
  * Hispanic share: added to the main model (so it is compared at the same Black share), on rows
    that also have the Hispanic share.
  * Holm family: the five secondary tests (top quarter, Hispanic, women, age, dual).
    The primary test (Black share per 10 pp) is a single test: p_holm = p_value.

Run from the repository root:
    python ws3_drivers/03_model_b.py              # test set (default)
    python ws3_drivers/03_model_b.py --data full  # analysis_sample.parquet, group G1
    Checks (step 9; only a results table, no hand-over file):
    python ws3_drivers/03_model_b.py --data full --check no_unclear | rule_only | no_staffing
    python ws3_drivers/03_model_b.py --data full --group G2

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
from statsmodels.stats.multitest import multipletests

from ws3_common import (add_black_top_quarter, add_run_args, build_drivers, controls_for,
                        fit_logit, is_main_run, load_data, results_dir, rows_for, run_tag)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import save_handover  # noqa: E402

SECONDARY = {("B_top_quarter", "black_top_quarter"), ("B_hispanic", "hispanic_10pp"),
             ("B_main", "women_10pp"), ("B_main", "avg_age"), ("B_main", "dual_10pp")}


def main():
    args = add_run_args(argparse.ArgumentParser()).parse_args()
    tag = run_tag(args)
    controls = controls_for(args.check)

    df = add_black_top_quarter(build_drivers(load_data(args.data, args.group, args.check)))
    n_all = len(df)
    race = df[df["black_10pp"].notna()].reset_index(drop=True)
    print(f"Data: {tag}. Citations {n_all:,}; with race data {len(race):,} "
          f"({len(race) / n_all:.1%}); lenient in race sample {race.lenient.mean():.1%}")

    results = []
    specs = [
        ("B_main", race, ["black_10pp"], ["black_10pp"] + controls),
        ("B_top_quarter", race, ["black_top_quarter"], ["black_top_quarter"]),
        ("B_hispanic", race[race["hispanic_10pp"].notna()], ["black_10pp", "hispanic_10pp"],
         ["hispanic_10pp"]),
    ]
    for name, data, focal, report_terms in specs:
        res, n_used, notes = fit_logit(data, focal, len(race), controls)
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

    if is_main_run(args):                                 # only the main run is a hand-over file
        save_handover(tab, f"bias_result_{args.data}")
    out = results_dir() / f"model_b_{tag}.csv"
    tab.to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
