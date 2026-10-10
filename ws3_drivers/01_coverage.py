"""WS3 step 1: how complete are the drivers? (No outcome comparisons here.)

For every driver: share of citations with a value, overall and in the race subsample used by
Model B. Also the number of citations, homes and states.

Run from the repository root:
    python ws3_drivers/01_coverage.py              # test set (default)
    python ws3_drivers/01_coverage.py --data full  # analysis_sample.parquet (about 18 Oct)

Output: Teams 06 Workstreams/WS3_Drivers/WS3 results/coverage_<test|full>.csv
"""
import argparse

import pandas as pd

from ws3_common import LABELS, build_drivers, load_data, results_dir

DRIVERS = ["black_10pp", "hispanic_10pp", "women_10pp", "avg_age", "dual_10pp", "dementia_10pp",
           "owner_non_profit", "chain", "beds_100", "staffing_hprd", "turnover_10pp",
           "type_complaint_only", "year"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["test", "full"], default="test")
    args = ap.parse_args()

    df = build_drivers(load_data(args.data))
    race = df[df["black_10pp"].notna()]

    rows = []
    for c in DRIVERS:
        rows.append({"driver": LABELS[c], "column": c,
                     "filled_all": round(df[c].notna().mean(), 3),
                     "filled_race_subsample": round(race[c].notna().mean(), 3)})
    cov = pd.DataFrame(rows)

    print(f"Data: {args.data}")
    print(f"Citations {len(df):,}, homes {df.ccn.nunique():,}, states {df.state.nunique()}")
    print(f"With race data (Model B): {len(race):,} citations ({len(race) / len(df):.1%}), "
          f"{race.ccn.nunique():,} homes")
    print(f"Owner type groups: {df.owner_group.value_counts().to_dict()}")
    print(f"Inspection types: {df.inspection_type.value_counts().to_dict()}")
    print(cov.to_string(index=False))

    out = results_dir() / f"coverage_{args.data}.csv"
    cov.to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
