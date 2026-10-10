"""WS2 step 1: share of harm grades per state for the same harm (test set).

Same harm = a report that describes a fall with a fracture (the test set).
For every state: number of reports, number graded G or higher ("harm"), the share
and a Wilson 95% interval. The headline range uses states with at least 30 cases.

Run from the repository root:  python ws2_differences/01_descriptive.py
Output: WORK_DIR/ws2_results/descriptive_by_state.csv (move it to Teams,
06 Workstreams/WS2 results). Only counts and shares; no other variable is compared.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load_testset, WORK_DIR  # noqa: E402

MIN_CASES = 30          # headline range uses states with at least this many cases
OUT_DIR = WORK_DIR / "ws2_results"


def wilson(k, n, level=0.95):
    """Wilson score interval for a share k / n."""
    z = norm.ppf(0.5 + level / 2)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def share_table(df, by):
    g = df.groupby(by).agg(n=("harm", "size"), k=("harm", "sum")).reset_index()
    g["harm_share"] = g.k / g.n
    ci = [wilson(k, n) for k, n in zip(g.k, g.n)]
    g["ci_low"] = [c[0] for c in ci]
    g["ci_high"] = [c[1] for c in ci]
    return g


def main():
    ts = load_testset(columns=["ccn", "eventid", "tag", "state", "harm", "is_standard", "is_complaint", "year"])
    ts["harm"] = ts["harm"].astype(bool)
    print(f"Test set: {len(ts):,} reports, {ts.state.nunique()} states, "
          f"overall harm share {ts.harm.mean():.1%}")

    by_state = share_table(ts, "state").sort_values("harm_share").reset_index(drop=True)
    by_state["in_headline"] = by_state.n >= MIN_CASES
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "descriptive_by_state.csv"
    by_state.to_csv(path, index=False)

    head = by_state[by_state.in_headline]
    lo, hi = head.iloc[0], head.iloc[-1]
    print(f"\nHeadline: {len(head)} states with at least {MIN_CASES} cases.")
    print(f"Lowest  {lo.state}: {lo.harm_share:.0%} (95% CI {lo.ci_low:.0%} to {lo.ci_high:.0%}, n = {lo.n})")
    print(f"Highest {hi.state}: {hi.harm_share:.0%} (95% CI {hi.ci_low:.0%} to {hi.ci_high:.0%}, n = {hi.n})")
    print(f"Range of raw shares: {lo.harm_share:.0%} to {hi.harm_share:.0%}")

    show = by_state.assign(share=lambda d: (d.harm_share * 100).round(1),
                           low=lambda d: (d.ci_low * 100).round(1),
                           high=lambda d: (d.ci_high * 100).round(1))
    print("\nStates with at least 30 cases (share = % graded G or higher):")
    print(show[show.in_headline][["state", "n", "share", "low", "high"]].to_string(index=False))
    small = by_state[~by_state.in_headline]
    print(f"\n{len(small)} states have fewer than {MIN_CASES} cases (wide intervals, see the CSV): "
          f"{int(small.n.min())} to {int(small.n.max())} cases each.")

    ts["inspection_type"] = np.select(
        [ts.is_standard & ~ts.is_complaint, ~ts.is_standard & ts.is_complaint, ts.is_standard & ts.is_complaint],
        ["standard only", "complaint only", "both"], default="other")
    print("\nBy inspection type:")
    print(share_table(ts, "inspection_type").round(3).to_string(index=False))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
