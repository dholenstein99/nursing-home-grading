"""WS4: one table with every policy run (main run and checks), for the write-up.

Collects WS4 results/policy_results_<tag>.csv and policy_verdicts_<tag>.csv into
policy_summary_<data>.csv and policy_verdicts_summary_<data>.csv. Nothing is re-estimated.

Also (added 2 Nov 2026, for the report table): the raw share of lenient grades in each policy group,
descriptive and without controls, so that the odds ratios can be read against the shares. Same rows and
group definitions as 03_policies.py (load_reports, add_policy_columns, the inspection-frequency thirds in
freq_thirds_latest.csv): P1 before / after 28 Apr 2025, P2 often / middle / rarely inspected, P3 Democrat /
other governor in the inspection year. G1 (main) and G2 on the full data; 95% Wilson intervals.
Output: policy_shares_<data>.csv.

    python ws4_policies/04_policy_summary.py --data full
"""
import argparse
import importlib.util
from pathlib import Path

import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from ws4_common import results_dir

HERE = Path(__file__).resolve().parent


def _policies_module():
    spec = importlib.util.spec_from_file_location("ws4_policies", HERE / "03_policies.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def shares(data):
    """Raw share of lenient grades per policy group (descriptive, no controls)."""
    pol = _policies_module()
    freq = pd.read_csv(results_dir() / "freq_thirds_latest.csv").rename(columns={"third": "freq_third"})
    groups = ["G1", "G2"] if data == "full" else ["G1"]
    rows = []
    for g in groups:
        d = pol.add_policy_columns(pol.load_reports(data, g, "none"), freq)
        d["p1_group"] = d["after"].map({0: "before 28 Apr 2025", 1: "after 28 Apr 2025"})
        d["p3_group"] = d["democrat"].map({1.0: "Democrat governor", 0.0: "other governor"})
        for policy, col, order in [("P1", "p1_group", ["before 28 Apr 2025", "after 28 Apr 2025"]),
                                   ("P2", "freq_third", pol.THIRDS),
                                   ("P3", "p3_group", ["Democrat governor", "other governor"])]:
            for level in order:
                s = d[d[col] == level]
                k, n = int(s["lenient"].sum()), len(s)
                lo, hi = proportion_confint(k, n, method="wilson") if n else (float("nan"), float("nan"))
                rows.append({"group": g, "policy": policy, "policy_group": level, "n_citations": n,
                             "n_homes": s["ccn"].nunique(), "n_states": s["state"].nunique(), "n_lenient": k,
                             "share_lenient": k / n if n else float("nan"), "ci_low": lo, "ci_high": hi})
            missing = int(d[col].isna().sum())
            if missing:
                print(f"Note: {g} {policy}: {missing} citations without a group (left out)")
        print(f"{g}: {len(d):,} citations, lenient {d['lenient'].mean():.1%}")
    out = pd.DataFrame(rows)
    out.to_csv(results_dir() / f"policy_shares_{data}.csv", index=False)
    return out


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
    sh = shares(args.data)
    print(sh.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
