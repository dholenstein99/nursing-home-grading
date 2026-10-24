"""WS4: one table with every policy run (main run and checks), for the write-up.

Collects WS4 results/policy_results_<tag>.csv and policy_verdicts_<tag>.csv into
policy_summary_<data>.csv and policy_verdicts_summary_<data>.csv. Nothing is re-estimated.

    python ws4_policies/04_policy_summary.py --data full
"""
import argparse

import pandas as pd

from ws4_common import results_dir


def run_label(tag, data):
    rest = tag[len(data):].lstrip("_")
    for parts in ("_abc_", "_bc_", "_a_", "_b_", "_c_"):
        rest = rest.split(parts)[0] if parts in f"_{rest}_" else rest
    for p in ("abc_", "bc_", "a_", "b_", "c_"):
        if rest.startswith(p):
            rest = ""
    return rest or "main"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["test", "full"], default="full")
    args = ap.parse_args()
    out = results_dir()
    frames, verdicts = [], []
    for f in sorted(out.glob(f"policy_results_{args.data}*.csv")):
        tag = f.stem.replace("policy_results_", "")
        d = pd.read_csv(f)
        d.insert(0, "run", run_label(tag, args.data))
        d.insert(1, "file", f.name)
        frames.append(d)
    for f in sorted(out.glob(f"policy_verdicts_{args.data}*.csv")):
        tag = f.stem.replace("policy_verdicts_", "")
        d = pd.read_csv(f)
        d.insert(0, "run", run_label(tag, args.data))
        verdicts.append(d)
    tab = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["run", "policy", "part", "contrast"], keep="last")
    order = {"main": 0, "G2": 1, "rule_only": 2, "window1y": 3, "placebo": 4, "allgaps": 5, "region": 6}
    tab["_o"] = tab["run"].map(order).fillna(9)
    tab = tab.sort_values(["policy", "part", "_o", "contrast"]).drop(columns="_o")
    tab.to_csv(out / f"policy_summary_{args.data}.csv", index=False)
    v = pd.concat(verdicts, ignore_index=True).drop_duplicates(subset=["run", "policy"], keep="last")
    v.to_csv(out / f"policy_verdicts_summary_{args.data}.csv", index=False)
    pd.set_option("display.width", 220)
    print(tab[["run", "policy", "part", "contrast", "estimate", "ci_low", "ci_high", "p_value", "p_holm"]]
          .round(3).to_string(index=False))
    print(v[["run", "policy", "contrast", "odds_ratio", "ci_low", "ci_high", "p_used", "p_used_is", "verdict"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
