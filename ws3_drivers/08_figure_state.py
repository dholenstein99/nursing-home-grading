"""WS3 package 4 (exploratory): one slide figure: state leniency grouped by CMS region.

Draws the WS2 state leniency scores (G1, handover/leniency_state_full.parquet, with 95% intervals),
grouped by CMS region, regions ordered from most lenient to strictest (weighted mean of the state
scores, weights 1/SE^2 with SE from the 95% interval, as in the region placebo). A thin line per
region marks that mean. Regions are told apart by position, band and name; colour alternates
blue / grey between neighbouring regions (ten distinct hues cannot be told apart reliably).
The text box takes its numbers from the result tables of 06_state_traits.py and 07_variance_levels.py.

Run from the repository root (after 06 and 07, including the region checks):
    python ws3_drivers/08_figure_state.py --data full

Output: Teams 06 Workstreams/WS3_Drivers/WS3 results/drivers_state_full.png
"""
import argparse
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ws3_common import config, results_dir

_spec = importlib.util.spec_from_file_location("state_traits", Path(__file__).resolve().parent / "06_state_traits.py")
traits = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(traits)

BLUE = "#2a78d6"
GREY = "#8a8984"
INK = "#0b0b0b"
INK2 = "#52514e"
RULE = "#c3c2b7"
BAND = "#f4f3ef"


def summary_text(out):
    """Key numbers of package 4 from the saved result tables."""
    expl = []
    for f in ["drivers_state_full.csv", "drivers_state_full_rule_only.csv", "drivers_state_full_no_unclear.csv"]:
        t = pd.read_csv(out / f)
        expl.append(t[(t.data == f.replace("drivers_state_", "").replace(".csv", ""))
                      & (t.model == "three_traits")]["variance_explained"].iloc[0])
    d = pd.read_csv(out / "drivers_state_full.csv")
    region = d[(d.model == "region") & d.data.isin(["full", "full_without_CA", "full_without_NJ_NY"])]
    reg = region.groupby("data")["variance_explained"].first()
    placebo = d[d.model == "region_placebo"]["placebo_share_ge_real"].iloc[0]
    v = pd.read_csv(out / "variance_levels_full.csv").set_index("model").loc["state_home"]
    return (f"State traits (complaint share, inspection frequency, governor): explain {min(expl):.0%} to {max(expl):.0%}\n"
            f"CMS region: explains {reg.min():.0%} to {reg.max():.0%} (also without CA or NJ+NY); "
            f"placebo p = {placebo:.3f}\n"
            f"Variance shares (latent scale): state {v.share_state:.0%}, home {v.share_home:.0%}, "
            f"single report {v.share_residual:.0%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["full"], default="full")
    ap.parse_args()
    out = results_dir()

    s = config.load_handover("leniency_state_full",
                             columns=["state", "n", "leniency_score", "leniency_ci_low", "leniency_ci_high"])
    region = {st: r for r, states in traits.CMS_REGION.items() for st in states}
    s["region"] = s["state"].map(region)
    s["w"] = 1 / ((s.leniency_ci_high - s.leniency_ci_low) / (2 * 1.96)) ** 2
    means = s.groupby("region").apply(lambda g: np.average(g.leniency_score, weights=g.w), include_groups=False)
    order = means.sort_values(ascending=False).index.tolist()          # most lenient first
    s["region_rank"] = s["region"].map({r: i for i, r in enumerate(order)})
    s = s.sort_values(["region_rank", "leniency_score"], ascending=[True, False]).reset_index(drop=True)

    gap = 1.2
    s["x"] = s.index + s["region_rank"] * gap
    fig = plt.figure(figsize=(13.33, 7.5))
    ax = fig.add_axes([0.06, 0.24, 0.92, 0.58])
    ax.axhline(0, color=INK2, linewidth=1, zorder=1)
    for i, r in enumerate(order):
        g = s[s.region == r]
        color = BLUE if i % 2 == 0 else GREY
        x0, x1 = g.x.min() - 0.5, g.x.max() + 0.5
        if i % 2 == 0:
            ax.axvspan(x0 - 0.1, x1 + 0.1, color=BAND, zorder=0, linewidth=0)
        ax.plot([x0, x1], [means[r]] * 2, color=color, linewidth=1.2, linestyle=(0, (3, 2)), zorder=2)
        ax.vlines(g.x, g.leniency_ci_low, g.leniency_ci_high, color=color, linewidth=2,
                  capstyle="round", zorder=3)
        ax.plot(g.x, g.leniency_score, "o", color=color, markersize=6,
                markeredgecolor="white", markeredgewidth=1.2, zorder=4)
        name = traits.REGION_NAMES[r].replace(" ", "\n") if len(g) <= 4 else traits.REGION_NAMES[r]
        ax.text((x0 + x1) / 2, -0.11, name, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8.5, color=INK, fontweight="bold", linespacing=1.1)
        ax.text((x0 + x1) / 2, -0.19, f"region {r}\nmean {means[r]:+.1f}", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7.5, color=INK2, linespacing=1.3)

    ax.set_xticks(s.x)
    ax.set_xticklabels(s.state, fontsize=7.5, color=INK2, rotation=90)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.tick_params(axis="y", colors=INK2, labelsize=8.5)
    ax.set_xlim(s.x.min() - 1, s.x.max() + 1)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color(RULE)
    ax.grid(axis="y", color="#e8e7e3", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_ylabel("Leniency score (percentage points vs the average state)", color=INK2, fontsize=9)
    ax.text(0.0, 1.01, "↑ more lenient (fewer harm grades)", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8, color=INK2)

    fig.text(0.01, 0.965, "Same harm, different grade: state leniency clusters by CMS region",
             ha="left", va="center", fontsize=13, color=INK)
    fig.text(0.01, 0.925, "Fracture caused by a care failure (G1). Regions ordered from most lenient to strictest. "
             "Exploratory analysis (package 4).", ha="left", va="center", fontsize=9, color=INK2)
    fig.text(0.985, 0.955, summary_text(out), ha="right", va="top", fontsize=8.5, color=INK, linespacing=1.6,
             bbox=dict(boxstyle="round,pad=0.6", fc="white", ec=RULE, lw=0.8))
    fig.text(0.01, 0.015,
             "Points = WS2 state leniency score (multilevel model, G1), lines = 95% interval; dashed line = region "
             "mean, weighted by 1/SE^2 (SE from the 95% interval). 0 = average state.",
             fontsize=7.5, color=INK2)

    png = out / "drivers_state_full.png"
    fig.savefig(png, dpi=200)
    plt.close(fig)
    print(means.loc[order].round(2).to_string())
    print(f"Saved {png}")


if __name__ == "__main__":
    main()
