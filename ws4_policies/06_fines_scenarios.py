"""WS4 package 6 (next steps after the professor meeting, exploratory): effect of the two policy scenarios
on fines, next to the enforcement gap of package 5.

Scenarios (audit_flags.parquet from WS1, packages 1 and 2):
  audit          the language model flags lenient G1 citations, a person reviews them; in each of 200 draws a
                 flagged citation is upgraded to G with the hit rate p (hand check, 11 of 30)
  minimum grade  every flagged citation is set to G (up_min), no review; 1 - p of these upgrades are wrong
Calculation of package 5 applied only to the upgraded citations: lenient G1 citations inside the fines window
whose inspection had no harm citation (the package 5 gap cases), expected fine = state fine rate x average fine
(same reference rates, national fallback below 10), net of the fines they actually got.
Interval for the audit: 2.5th to 97.5th percentile across the 200 draws (uncertainty of which cases are upgraded).
Sensitivity: the audit and the wrong upgrades of the minimum grade at hit rates 0.25 and 0.50, the limits of the
combined interval of both hand checks (20 of 54, Wilson 0.254 to 0.504), as agreed on 30 Oct (change log). The
draws stay at p = 0.367 (audit_flags); the expected value scales with p. Until 2 Nov the sensitivity rows used the
Wilson interval of the first hand check alone (11 of 30, 0.219 to 0.545).

Run from the repository root:
    python ws4_policies/06_fines_scenarios.py                     # G1 (the flags are G1 only)
    python ws4_policies/06_fines_scenarios.py --check rule_only   # or no_unclear

Output: WS4 results/fines_scenarios_full[_<check>].csv
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from ws4_common import config, results_dir

HERE = Path(__file__).resolve().parent
N_HANDCHECK = 30                                   # flagged cases read by hand (WS1, 13_audit_simulation.py)
P_RANGE = (0.25, 0.50)                             # combined interval of both hand checks, 20 of 54 (30 Oct)


def _gap_module():
    spec = importlib.util.spec_from_file_location("ws4_gap", HERE / "05_enforcement_gap.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def wilson(k, n, z=1.959964):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", choices=["none", "rule_only", "no_unclear"], default="none")
    args = ap.parse_args()
    tag = "full" + (f"_{args.check}" if args.check != "none" else "")
    gap = _gap_module()

    df = gap.load_window("G1", args.check)
    rates, _, _ = gap.reference_rates(df, set(df["state"]))
    cases = df[df["gap_case"]].merge(rates[["fine_rate", "avg_fine"]], left_on="state", right_index=True)
    cases["exp_fines"] = cases["fine_rate"]
    cases["net_dollars"] = cases["fine_rate"] * cases["avg_fine"] - cases["fine_total"]

    flags = config.load_handover("audit_flags")
    draws = [f"up_{i:03d}" for i in range(1, 201)]
    keys = ["ccn", "eventid", "tag"]
    m = cases.merge(flags[keys + draws + ["up_min", "p"]], on=keys, how="left", validate="one_to_one")
    not_flagged = int(m["up_min"].isna().sum())
    if not_flagged:
        print(f"Note: {not_flagged} gap cases are not in audit_flags (treated as not upgraded)")
    up = m[draws].fillna(False).astype(bool).to_numpy()
    upmin = m["up_min"].fillna(False).astype(bool).to_numpy()
    p = float(flags["p"].iloc[0])
    k = round(p * N_HANDCHECK)
    p_lo, p_hi = P_RANGE

    Y = gap.YEARS
    total_fines, total_dollars = cases["exp_fines"].sum(), cases["net_dollars"].sum()
    f_draw = up.T.astype(float) @ m["exp_fines"].to_numpy()          # (200,)
    d_draw = up.T.astype(float) @ m["net_dollars"].to_numpy()
    f_min, d_min = m.loc[upmin, "exp_fines"].sum(), m.loc[upmin, "net_dollars"].sum()

    def row(scenario, n_up, fines, dollars, lo=np.nan, hi=np.nan, note=""):
        return {"scenario": scenario, "upgraded_cases": n_up, "extra_fines": fines, "extra_dollars": dollars,
                "per_year": dollars / Y, "ci_low": lo, "ci_high": hi, "share_of_gap": dollars / total_dollars,
                "note": note}

    rows = [
        row("gap (package 5)", len(cases), total_fines, total_dollars, note="all lenient gap cases graded G"),
        row("audit (LM flag + human review)", up.sum(0).mean(), f_draw.mean(), d_draw.mean(),
            np.percentile(d_draw, 2.5) / Y, np.percentile(d_draw, 97.5) / Y,
            f"mean over 200 draws, p = {p:.3f} ({k} of {N_HANDCHECK}); CI across draws"),
        row(f"audit, hit rate {p_lo:.2f}", up.sum(0).mean() * p_lo / p, f_draw.mean() * p_lo / p,
            d_draw.mean() * p_lo / p, note="lower limit of the combined hand-check interval (20 of 54)"),
        row(f"audit, hit rate {p_hi:.2f}", up.sum(0).mean() * p_hi / p, f_draw.mean() * p_hi / p,
            d_draw.mean() * p_hi / p, note="upper limit of the combined hand-check interval (20 of 54)"),
        row("minimum grade (all flagged set to G)", int(upmin.sum()), f_min, d_min,
            note=f"about {1 - p:.0%} of these upgrades wrong by the hand check "
                 f"({1 - p_hi:.0%} to {1 - p_lo:.0%} across the combined interval)"),
        row("minimum grade, fines on wrong upgrades", int(upmin.sum()) * (1 - p), f_min * (1 - p),
            d_min * (1 - p), note="share 1 - p of the minimum-grade fines"),
        row(f"minimum grade, fines on wrong upgrades, hit rate {p_lo:.2f}", int(upmin.sum()) * (1 - p_lo),
            f_min * (1 - p_lo), d_min * (1 - p_lo), note=f"share {1 - p_lo:.2f} of the minimum-grade fines"),
        row(f"minimum grade, fines on wrong upgrades, hit rate {p_hi:.2f}", int(upmin.sum()) * (1 - p_hi),
            f_min * (1 - p_hi), d_min * (1 - p_hi), note=f"share {1 - p_hi:.2f} of the minimum-grade fines"),
    ]
    out = pd.DataFrame(rows)
    path = results_dir() / f"fines_scenarios_{tag}.csv"
    out.round(4).to_csv(path, index=False)

    print(f"Data: {tag}. Gap cases {len(cases):,}; gap ${total_dollars / 1e6:.2f}M (${total_dollars / Y / 1e6:.2f}M a year)")
    for r in rows:
        ci = f" (95% CI across draws {r['ci_low'] / 1e6:.2f} to {r['ci_high'] / 1e6:.2f})" if not np.isnan(r["ci_low"]) else ""
        print(f"  {r['scenario']}: {r['upgraded_cases']:.0f} cases, {r['extra_fines']:.0f} extra fines, "
              f"${r['per_year'] / 1e6:.2f}M a year{ci}, {r['share_of_gap']:.0%} of the gap")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
