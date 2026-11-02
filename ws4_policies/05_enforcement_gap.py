"""WS4 package 5 (next steps after the professor meeting, exploratory): enforcement gap in dollars.

Fines that never happen because the same harm got a mild grade.

Same harm: G1 (fracture caused by a care failure; check G2), inspections inside the fines window
(in_penalty_window, 19 Aug 2023 to 29 Jul 2026, about 2.95 years).
  Reference, per state: G1 citations graded G or higher whose inspection had no other harm citation
      (n_harm = 1): fine rate and average fine_total among the fined.
      States with fewer than 10 reference citations use the national rate and average (rate_source).
  Lenient citations with no harm citation in their inspection (n_harm = 0), so no fine can come from
      another harm citation: expected fines if graded G = n x state fine rate; expected dollars =
      n x rate x average fine.
  Net gap = expected dollars minus the fines these citations actually got (3.5% were fined for other
      problems): the fines that never happen. The gross value (the plan's formula) is reported too.
Totals for all states and for the 27 states with 30+ cases (leniency_third_30plus of WS2).
Intervals: percentile bootstrap over homes (2,000 draws; the state rates are recomputed in each draw).
This is a lower bound: only G1 citations read by the language model, and lenient citations whose
inspection had other harm citations are left out.

Run from the repository root:
    python ws4_policies/05_enforcement_gap.py                    # G1, main
    python ws4_policies/05_enforcement_gap.py --group G2
    python ws4_policies/05_enforcement_gap.py --check rule_only  # or no_unclear

Output: WS4 results/enforcement_gap_full[_<check>].csv (one row per state plus two total rows).
Package 6 (06_fines_scenarios.py) reuses reference_rates() and expected_for().
"""
import argparse

import numpy as np
import pandas as pd

from ws4_common import config, results_dir

WINDOW = (pd.Timestamp("2023-08-19"), pd.Timestamp("2026-07-29"))
YEARS = ((WINDOW[1] - WINDOW[0]).days + 1) / 365.25
MIN_REF = 10
B, SEED = 2000, 2026
COLS = ["ccn", "eventid", "tag", "state", "inspection_date", "same_harm_group", "harm", "lenient",
        "in_penalty_window", "has_fine", "fine_total", "n_harm", "selected_by_rule", "fact_any_unclear"]


def load_window(group="G1", check="none"):
    df = config.load_handover("analysis_sample", columns=COLS)
    df = df[(df["same_harm_group"] == group) & df["in_penalty_window"].astype(bool)].copy()
    if check == "rule_only":
        df = df[df["selected_by_rule"].astype(bool)]
    elif check == "no_unclear":
        df = df[~df["fact_any_unclear"].astype(bool)]
    for c in ["harm", "lenient", "has_fine"]:
        df[c] = df[c].astype(bool)
    df["fine_total"] = df["fine_total"].fillna(0.0)
    df["reference"] = df["harm"] & (df["n_harm"] == 1)
    df["gap_case"] = df["lenient"] & (df["n_harm"] == 0)
    return df.reset_index(drop=True)


def states_30plus():
    lev = config.load_handover("leniency_state_full", columns=["state", "leniency_third_30plus"])
    return set(lev.loc[lev["leniency_third_30plus"].notna(), "state"])


def reference_rates(df, states):
    """Fine rate and average fine per state from the reference citations; national fallback."""
    ref = df[df["reference"]]
    nat_rate = ref["has_fine"].mean()
    nat_avg = ref.loc[ref["has_fine"], "fine_total"].mean()
    g = ref.groupby("state")
    out = pd.DataFrame({"n_reference": g.size(), "n_reference_fined": g["has_fine"].sum(),
                        "state_rate": g["has_fine"].mean(),
                        "state_avg": ref[ref["has_fine"]].groupby("state")["fine_total"].mean()}
                       ).reindex(sorted(states))
    out["n_reference"] = out["n_reference"].fillna(0).astype(int)
    own = out["n_reference"] >= MIN_REF
    out["rate_source"] = np.where(own, "state", "national")
    out["fine_rate"] = np.where(own, out["state_rate"], nat_rate)
    out["avg_fine"] = np.where(own & out["state_avg"].notna(), out["state_avg"], nat_avg)
    return out[["n_reference", "rate_source", "fine_rate", "avg_fine"]], nat_rate, nat_avg


def expected_for(cases, rates):
    """Expected fines and dollars if these citations had been graded G, per state."""
    g = cases.groupby("state")
    t = pd.DataFrame({"n_lenient": g.size(), "actual_fines": g["has_fine"].sum(),
                      "actual_dollars": g["fine_total"].sum()}).reindex(rates.index).fillna(0)
    t = rates.join(t)
    t["expected_fines"] = t["n_lenient"] * t["fine_rate"]
    t["expected_dollars"] = t["expected_fines"] * t["avg_fine"]
    t["net_dollars"] = t["expected_dollars"] - t["actual_dollars"]
    return t


def bootstrap(df, states, big):
    """Bootstrap over homes: national net gap per year (all states, 30+ states), gross per year."""
    states = sorted(states)
    s_idx = {s: i for i, s in enumerate(states)}
    homes = df.groupby("ccn").agg(state=("state", "first"))
    h_idx = pd.Series(np.arange(len(homes)), index=homes.index)
    H, S = len(homes), len(states)
    onehot = np.zeros((H, S))
    onehot[np.arange(H), homes["state"].map(s_idx).to_numpy()] = 1

    def per_home(mask, values):
        v = np.zeros(H)
        np.add.at(v, h_idx[df.loc[mask, "ccn"]].to_numpy(), values[mask])
        return onehot * v[:, None]

    ref, gap = df["reference"].to_numpy(), df["gap_case"].to_numpy()
    fined = df["has_fine"].to_numpy(float)
    fine = df["fine_total"].to_numpy(float)
    M = {"rn": per_home(ref, np.ones(len(df))), "rf": per_home(ref, fined), "rd": per_home(ref, fine * fined),
         "ln": per_home(gap, np.ones(len(df))), "ld": per_home(gap, fine)}
    big_mask = np.array([s in big for s in states])
    rng = np.random.default_rng(SEED)
    out = {"net_all": [], "net_30": [], "gross_all": []}
    for chunk in np.array_split(np.arange(B), 10):
        W = rng.multinomial(H, np.full(H, 1 / H), size=len(chunk)).astype(float)
        R = {k: W @ m for k, m in M.items()}                       # (draws, states)
        nat_rate = R["rf"].sum(1, keepdims=True) / R["rn"].sum(1, keepdims=True)
        nat_avg = R["rd"].sum(1, keepdims=True) / R["rf"].sum(1, keepdims=True)
        own = R["rn"] >= MIN_REF
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = np.where(own, R["rf"] / R["rn"], nat_rate)
            avg = np.where(own & (R["rf"] > 0), R["rd"] / R["rf"], nat_avg)
        gross = R["ln"] * rate * avg
        net = gross - R["ld"]
        out["net_all"] += list(net.sum(1) / YEARS)
        out["net_30"] += list(net[:, big_mask].sum(1) / YEARS)
        out["gross_all"] += list(gross.sum(1) / YEARS)
    return {k: np.percentile(v, [2.5, 97.5]) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["G1", "G2"], default="G1")
    ap.add_argument("--check", choices=["none", "rule_only", "no_unclear"], default="none")
    args = ap.parse_args()
    tag = "full" + (f"_{args.group}" if args.group != "G1" else "") + (f"_{args.check}" if args.check != "none" else "")

    df = load_window(args.group, args.check)
    states = set(df["state"])
    big = states_30plus()
    rates, nat_rate, nat_avg = reference_rates(df, states)
    t = expected_for(df[df["gap_case"]], rates)
    t["per_year"] = t["net_dollars"] / YEARS
    t["expected_per_year"] = t["expected_dollars"] / YEARS
    t["in_30plus"] = t.index.isin(big)
    ci = bootstrap(df, states, big)

    totals = []
    for label, mask, key in [("US total", np.ones(len(t), bool), "net_all"),
                             ("US total, 30+ states", t["in_30plus"].to_numpy(), "net_30")]:
        s = t[mask]
        totals.append({"state": label, "n_reference": int(s["n_reference"].sum()), "rate_source": "",
                       "fine_rate": nat_rate, "avg_fine": nat_avg, "n_lenient": s["n_lenient"].sum(),
                       "actual_fines": s["actual_fines"].sum(), "actual_dollars": s["actual_dollars"].sum(),
                       "expected_fines": s["expected_fines"].sum(), "expected_dollars": s["expected_dollars"].sum(),
                       "net_dollars": s["net_dollars"].sum(), "per_year": s["net_dollars"].sum() / YEARS,
                       "expected_per_year": s["expected_dollars"].sum() / YEARS, "in_30plus": None,
                       "ci_low": ci[key][0], "ci_high": ci[key][1]})
    out = pd.concat([t.reset_index(names="state"), pd.DataFrame(totals)], ignore_index=True)
    cols = ["state", "n_lenient", "expected_fines", "expected_dollars", "per_year", "ci_low", "ci_high",
            "actual_fines", "actual_dollars", "net_dollars", "expected_per_year", "n_reference",
            "rate_source", "fine_rate", "avg_fine", "in_30plus"]
    out = out[cols]
    path = results_dir() / f"enforcement_gap_{tag}.csv"
    out.round(4).to_csv(path, index=False)

    n_cases = int(t["n_lenient"].sum())
    print(f"Data: {tag}. Same-harm citations in the fines window: {len(df):,}; reference (harm grade, no other "
          f"harm citation): {int(df.reference.sum()):,}, fined {nat_rate:.1%}, average fine ${nat_avg:,.0f}; "
          f"lenient with no harm citation in the inspection: {n_cases:,} (of {int(df.lenient.sum()):,} lenient)")
    print(f"States with their own rate: {(rates.rate_source == 'state').sum()}, national fallback: "
          f"{(rates.rate_source == 'national').sum()}; window {YEARS:.2f} years")
    for r in totals:
        print(f"{r['state']}: {r['n_lenient']:,.0f} cases, expected fines {r['expected_fines']:.0f} "
              f"(actual {r['actual_fines']:.0f}); gross ${r['expected_dollars'] / 1e6:.2f}M, net "
              f"${r['net_dollars'] / 1e6:.2f}M; per year net ${r['per_year'] / 1e6:.2f}M "
              f"(95% CI {r['ci_low'] / 1e6:.2f} to {r['ci_high'] / 1e6:.2f})")
    print(f"Gross per year, all states: ${totals[0]['expected_per_year'] / 1e6:.2f}M "
          f"(95% CI {ci['gross_all'][0] / 1e6:.2f} to {ci['gross_all'][1] / 1e6:.2f})")
    top = t.sort_values("per_year", ascending=False).head(6)
    print("Largest per year (net):", ", ".join(f"{s} ${v / 1e3:,.0f}k ({n:.0f} cases, {src})" for s, v, n, src in
                                               zip(top.index, top.per_year, top.n_lenient, top.rate_source)))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
