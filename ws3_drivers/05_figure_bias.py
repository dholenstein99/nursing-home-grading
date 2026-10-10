"""WS3 step 8: one figure for the meeting: the bias test and all its checks in one picture.

Reads the result tables written by 03_model_b.py (main run and checks) and 04_county_census.py,
and draws the odds ratio of a lenient grade per 10 percentage points more Black residents, with
95% intervals, on a log scale. The line at 1 means "no link".

Run from the repository root (after run_all.py):
    python ws3_drivers/05_figure_bias.py --data full

Output: Teams 06 Workstreams/WS3_Drivers/WS3 results/bias_checks_<data>.png and .csv
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ws3_common import results_dir

BLUE = "#2a78d6"
GREY = "#8a8984"
INK = "#0b0b0b"
INK2 = "#52514e"
RULE = "#c3c2b7"


def rows(data):
    """(label, file, model, term, kind) for every estimate in the figure, top to bottom."""
    return [
        ("Main test: home's own share (G1)", f"model_b_{data}.csv", "B_main", "black_10pp", "main"),
        ("County share (Census), all reports", f"model_b_county_{data}.csv", "B_county_all", "county_black_10pp", "check"),
        ("County share, same reports as main test", f"model_b_county_{data}.csv", "B_county_race", "county_black_10pp", "check"),
        ("Only reports without 'unclear' facts", f"model_b_{data}_no_unclear.csv", "B_main", "black_10pp", "check"),
        ("Only reports kept by the selection rule", f"model_b_{data}_rule_only.csv", "B_main", "black_10pp", "check"),
        ("Without staffing and turnover", f"model_b_{data}_no_staffing.csv", "B_main", "black_10pp", "check"),
        ("Secondary sample G2 (hospital stay, no fracture)", f"model_b_{data}_G2.csv", "B_main", "black_10pp", "secondary"),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["test", "full"], default="full")
    args = ap.parse_args()
    out = results_dir()

    found = []
    for label, file, model, term, kind in rows(args.data):
        path = out / file
        if not path.exists():
            print(f"Skipped (not there yet, run run_all.py --data {args.data}): {file}")
            continue
        t = pd.read_csv(path)
        r = t[(t.model == model) & (t.term == term)].iloc[0]
        found.append({"label": label, "kind": kind, "odds_ratio": r.odds_ratio, "ci_low": r.ci_low,
                      "ci_high": r.ci_high, "p_value": r.p_value, "n_used": int(r.n_used), "source": file})
    tab = pd.DataFrame(found)
    if tab.empty:
        raise SystemExit("No result tables found. Run run_all.py first.")

    n = len(tab)
    height = 0.5 * n + 1.9
    fig = plt.figure(figsize=(10, height))
    # fixed layout: labels left, plot in the middle, numbers right
    ax = fig.add_axes([0.36, 1.05 / height, 0.38, 1 - 1.75 / height])
    y = np.arange(n)[::-1].astype(float)
    if "secondary" in set(tab.kind):                       # small gap before the secondary sample
        y[tab.kind.to_numpy() == "secondary"] -= 0.5

    ax.axvline(1, color=INK2, linewidth=1, zorder=1)
    for yi, r in zip(y, tab.itertuples()):
        color = GREY if r.kind == "secondary" else BLUE
        size = 9 if r.kind == "main" else 7
        ax.plot([r.ci_low, r.ci_high], [yi, yi], color=color, linewidth=2, solid_capstyle="round", zorder=2)
        ax.plot(r.odds_ratio, yi, "o", color=color, markersize=size,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        ax.text(1.02, yi, f"{r.odds_ratio:.2f}  ({r.ci_low:.2f} to {r.ci_high:.2f})   n = {r.n_used:,}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=INK2)

    ax.set_xscale("log")
    lo = min(0.8, tab.ci_low.min() * 0.97)
    hi = max(1.25, tab.ci_high.max() * 1.03)
    ax.set_xlim(lo, hi)
    ticks = [t for t in [0.8, 0.9, 1.0, 1.1, 1.2, 1.3] if lo <= t <= hi]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.1f}" for t in ticks])
    ax.minorticks_off()
    ax.set_yticks(y)
    ax.set_yticklabels(tab.label)
    for lab, kind in zip(ax.get_yticklabels(), tab.kind):
        lab.set_color(INK if kind == "main" else INK2)
        lab.set_fontweight("bold" if kind == "main" else "normal")
    ax.tick_params(axis="y", length=0, labelsize=9)
    ax.tick_params(axis="x", colors=INK2, labelsize=8.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.grid(axis="x", color="#e8e7e3", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(y.min() - 0.7, y.max() + 0.7)
    ax.set_xlabel("Odds ratio of a lenient grade per 10 percentage points more Black residents (log scale)",
                  color=INK2, fontsize=9)
    ax.text(0.0, 1.01, "← less often lenient", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8, color=INK2)
    ax.text(1.0, 1.01, "more often lenient →", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, color=INK2)
    fig.text(0.01, 1 - 0.3 / height, "Same harm, same state: is the share of Black residents linked to lenient grading?",
             ha="left", va="center", fontsize=11.5, color=INK)
    fig.text(0.01, 0.15 / height,
             f"{args.data} data. Logistic regression with state fixed effects and controls, errors clustered by home; "
             "points = odds ratio, lines = 95% interval. 1 = no link.",
             fontsize=7.5, color=INK2)

    png = out / f"bias_checks_{args.data}.png"
    fig.savefig(png, dpi=200)
    plt.close(fig)
    tab.to_csv(out / f"bias_checks_{args.data}.csv", index=False)
    print(tab[["label", "odds_ratio", "ci_low", "ci_high", "p_value", "n_used"]].round(3).to_string(index=False))
    print(f"Saved {png}")


if __name__ == "__main__":
    main()
