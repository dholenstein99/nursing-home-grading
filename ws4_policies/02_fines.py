"""WS4 step 2: fines for the same harm (analysis plan, WS4 fines; section 3 of the WS4 document).

Only inspections inside the fines window (in_penalty_window, 19 Aug 2023 to 29 Jul 2026).
  Part 1: share of same-harm citations whose inspection got a fine (logistic regression).
  Part 2: fine amount among fined inspections (regression on log of fine_total).
Two comparisons:
  grade:  harm grade (G to L) vs below harm (A to F, "lenient"); reference = harm grade
  third:  states in thirds of the WS2 leniency score (strict, middle, lenient); reference = strict
Intervals: percentile bootstrap over homes (2,000 draws). With one group variable the logistic
and log-amount regressions equal the group shares and group means of log(fine), so the bootstrap
recomputes those directly; the regressions are fitted once as a check.

Also reported (descriptive): average fine per same-harm citation including zeros, in dollars.
Exploratory: below-harm citations whose inspection had no other harm citation.

Run from the repository root:
    python ws4_policies/02_fines.py                      # test set (default)
    python ws4_policies/02_fines.py --window 30          # check: fines linked within 30 days
    python ws4_policies/02_fines.py --data full          # analysis_sample, G1 (from about 20 Oct)
    python ws4_policies/02_fines.py --data full --group G2
    python ws4_policies/02_fines.py --data full --thirds 30plus   # check: thirds among 30+ states
    python ws4_policies/02_fines.py --data full --window 30
State thirds always come from WS2's main file (leniency_state_<test|full>; on the full data G1).

Output: Teams 06 Workstreams/WS4_Consequences_and_Policies/WS4 results/
    fines_groups_<tag>.csv, fines_effects_<tag>.csv, fines_<tag>.png
"""
import argparse

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from ws4_common import config, results_dir

B = 2000
SEED = 2026
COLS = ["ccn", "eventid", "tag", "state", "inspection_date", "harm", "lenient",
        "in_penalty_window", "has_fine", "fine_total", "n_harm"]
GRADE_LABELS = {True: "Harm grade (G-L)", False: "Below harm (A-F)"}
THIRD_ORDER = ["strict", "middle", "lenient"]


def load_citations(data, group, thirds="plan"):
    if data == "test":
        df = config.load_testset(columns=COLS)
    else:
        df = config.load_handover("analysis_sample")
        df = df[df["same_harm_group"] == group][COLS]
    # State thirds always come from WS2's main run (G1 on the full data), also for the G2 run.
    col = "leniency_third" if thirds == "plan" else "leniency_third_30plus"
    if thirds == "30plus" and data == "test":
        raise SystemExit("--thirds 30plus needs leniency_state_full: use --data full")
    lev = config.load_handover(f"leniency_state_{data}", columns=["state", col])
    lev = lev.rename(columns={col: "leniency_third"})
    df = df.merge(lev, on="state", how="left", validate="many_to_one")
    if thirds == "30plus":
        n0 = len(df)
        df = df[df["leniency_third"].notna()]
        print(f"Check with thirds among states with 30+ cases: {df.state.nunique()} states, "
              f"{len(df):,} of {n0:,} citations kept")
    if df["leniency_third"].isna().any():
        raise SystemExit("States without a leniency third: "
                         f"{sorted(df.loc[df.leniency_third.isna(), 'state'].unique())}")
    return df


def link_fines(window_days):
    """Fines per inspection when each fine goes to the latest inspection of the same home
    0 to window_days days before it (ties on the day: most harm citations, as WS1 does)."""
    pen = config.load("penalties_linked", columns=["ccn", "penalty_date", "penalty_type", "fine_amount"])
    pen = pen[pen["penalty_type"] == "Fine"].sort_values("penalty_date")
    ins = config.load("inspections", columns=["ccn", "eventid", "inspection_date", "n_harm", "source"])
    ins = ins.assign(fsd=(ins["source"] == "fsd").astype(int))
    ins = ins.sort_values(["inspection_date", "fsd", "n_harm"])  # preferred row last on each day
    m = pd.merge_asof(pen, ins[["ccn", "eventid", "inspection_date"]], left_on="penalty_date",
                      right_on="inspection_date", by="ccn", direction="backward",
                      tolerance=pd.Timedelta(days=window_days))
    print(f"Fines linked to an inspection within {window_days} days: "
          f"{m['inspection_date'].notna().mean():.1%} of {len(m):,}")
    return (m.dropna(subset=["eventid"]).groupby(["ccn", "eventid"])["fine_amount"]
            .agg(n_fines="size", fine_total_linked="sum").reset_index())


def apply_window(df, window_days):
    linked = link_fines(window_days)
    out = df.merge(linked, on=["ccn", "eventid"], how="left")
    out["has_fine"] = out["n_fines"].notna()
    out["fine_total"] = out["fine_total_linked"].fillna(0.0)
    return out.drop(columns=["n_fines", "fine_total_linked"])


def check_same_day(df):
    """The same-day linking here must reproduce WS1's has_fine and fine_total."""
    re = apply_window(df, 0)
    same = (re["has_fine"].to_numpy() == df["has_fine"].astype(bool).to_numpy()).mean()
    amount = np.isclose(re["fine_total"].to_numpy(), df["fine_total"].fillna(0).to_numpy()).mean()
    print(f"Check: same-day linking reproduces WS1 fine columns: has_fine {same:.1%}, "
          f"fine_total {amount:.1%}")


def group_stats(df, key):
    """Share fined, mean log fine among fined, mean fine incl. zeros, per group."""
    g = df.groupby(key)
    fined = df[df["has_fine"]]
    return pd.DataFrame({
        "n": g.size(),
        "n_homes": g["ccn"].nunique(),
        "n_fined": g["has_fine"].sum(),
        "share_fined": g["has_fine"].mean(),
        "mean_log_fine": fined.groupby(key)["log_fine"].mean(),
        "mean_fine_per_citation": g["fine_total"].mean(),
    })


def bootstrap(df, key, groups):
    """Percentile bootstrap over homes: B x group arrays for the three statistics."""
    df = df.assign(_g=pd.Categorical(df[key], categories=groups).codes)
    homes = df["ccn"].astype("category")
    h, k = homes.cat.codes.to_numpy(), df["_g"].to_numpy()
    H, G = homes.cat.categories.size, len(groups)

    def per_home(values):
        m = np.zeros((H, G))
        np.add.at(m, (h, k), values)
        return m

    n = per_home(np.ones(len(df)))
    nf = per_home(df["has_fine"].to_numpy(float))
    lf = per_home(df["log_fine"].fillna(0).to_numpy())
    ft = per_home(df["fine_total"].to_numpy())
    w = np.random.default_rng(SEED).multinomial(H, np.full(H, 1 / H), size=B)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = (w @ nf) / (w @ n)
        mlog = (w @ lf) / (w @ nf)
        mean_fine = (w @ ft) / (w @ n)
    return {"share_fined": share, "mean_log_fine": mlog, "mean_fine_per_citation": mean_fine}


def ci(a):
    a = a[np.isfinite(a)]
    return np.percentile(a, [2.5, 97.5]) if a.size else (np.nan, np.nan)


def compare(df, key, groups, comparison):
    stats = group_stats(df, key).reindex(groups)
    boot = bootstrap(df, key, groups)
    rows, effects = [], []
    for j, grp in enumerate(groups):
        s = stats.loc[grp]
        lo_s, hi_s = ci(boot["share_fined"][:, j])
        lo_l, hi_l = ci(boot["mean_log_fine"][:, j])
        lo_m, hi_m = ci(boot["mean_fine_per_citation"][:, j])
        rows.append({"comparison": comparison, "group": grp, "n": int(s.n), "n_homes": int(s.n_homes),
                     "n_fined": int(s.n_fined),
                     "share_fined": s.share_fined, "share_ci_low": lo_s, "share_ci_high": hi_s,
                     "typical_fine_usd": np.exp(s.mean_log_fine),
                     "typical_fine_ci_low": np.exp(lo_l), "typical_fine_ci_high": np.exp(hi_l),
                     "mean_fine_per_citation_usd": s.mean_fine_per_citation,
                     "mean_fine_ci_low": lo_m, "mean_fine_ci_high": hi_m})
    ref = 0
    logit = lambda p: np.log(p / (1 - p))  # noqa: E731
    for j in range(1, len(groups)):
        odds = np.exp(logit(boot["share_fined"][:, j]) - logit(boot["share_fined"][:, ref]))
        ratio = np.exp(boot["mean_log_fine"][:, j] - boot["mean_log_fine"][:, ref])
        p1, p0 = stats.iloc[j].share_fined, stats.iloc[ref].share_fined
        effects.append({"comparison": comparison, "group": groups[j], "reference": groups[ref],
                        "odds_ratio_fined": np.exp(logit(p1) - logit(p0)),
                        "or_ci_low": ci(odds)[0], "or_ci_high": ci(odds)[1],
                        "amount_ratio_when_fined": np.exp(stats.iloc[j].mean_log_fine
                                                          - stats.iloc[ref].mean_log_fine),
                        "amount_ratio_ci_low": ci(ratio)[0], "amount_ratio_ci_high": ci(ratio)[1]})
    return pd.DataFrame(rows), pd.DataFrame(effects)


def check_regressions(df, key, groups, effects):
    """The planned regressions give the same point estimates as the group shares and means."""
    d = df.assign(grp=pd.Categorical(df[key], categories=groups), fined=df["has_fine"].astype(int))
    lo = smf.logit("fined ~ C(grp)", d).fit(disp=0)
    ols = smf.ols("log_fine ~ C(grp)", d[d["has_fine"]]).fit()
    for _, e in effects.iterrows():
        name = f"C(grp)[T.{e.group}]"
        assert np.isclose(np.exp(lo.params[name]), e.odds_ratio_fined, rtol=1e-4), name
        assert np.isclose(np.exp(ols.params[name]), e.amount_ratio_when_fined, rtol=1e-4), name


def figure(groups_df, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401

    d = groups_df[groups_df["comparison"] != "exploratory"].reset_index(drop=True)
    labels = [g if c == "grade" else f"{g.capitalize()} states" for c, g in zip(d.comparison, d.group)]
    y = np.arange(len(d))[::-1].astype(float)
    y[d.comparison.eq("third").to_numpy()] -= 0.6  # gap between the two comparisons
    ink, mark, grid = "#2b2b2b", "#2f5d8a", "#e6e6e6"
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    panels = [("share_fined", "share_ci_low", "share_ci_high", "Share with a fine", 100, "{:.0f}%"),
              ("typical_fine_usd", "typical_fine_ci_low", "typical_fine_ci_high",
               "Typical fine when fined (geometric mean, USD)", 1, "${:,.0f}")]
    for ax, (col, lo, hi, xlabel, scale, fmt) in zip(axes, panels):
        ax.hlines(y, d[lo] * scale, d[hi] * scale, color=mark, lw=2)
        ax.plot(d[col] * scale, y, "o", color=mark, ms=7, mec="white", mew=1.5)
        for yi, v in zip(y, d[col] * scale):
            ax.annotate(fmt.format(v), (v, yi), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=8, color=ink)
        ax.set_xlabel(xlabel, fontsize=9, color=ink)
        ax.grid(axis="x", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=ink, labelsize=8, length=0)
        ax.set_xlim(left=0)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _, sc=scale: f"{v:.0f}%" if sc == 100 else f"${v / 1000:.0f}k"))
    axes[0].set_yticks(y, [f"{lab}  (n={n:,})" for lab, n in zip(labels, d.n)])
    fig.suptitle(title, fontsize=10, color=ink, x=0.01, ha="left")
    fig.text(0.01, 0.01, "Same harm only, inspections in the fines window (Aug 2023 to Jul 2026). "
             "Lines: 95% bootstrap intervals over homes.", fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["test", "full"], default="test")
    ap.add_argument("--group", choices=["G1", "G2"], default="G1",
                    help="full data only: same-harm group (G1 primary, G2 secondary)")
    ap.add_argument("--thirds", choices=["plan", "30plus"], default="plan",
                    help="plan = leniency_third (all states); 30plus = check with leniency_third_30plus")
    ap.add_argument("--window", type=int, default=0,
                    help="days between inspection and fine (0 = same day as in WS1; check: 30)")
    args = ap.parse_args()
    tag = args.data + (f"_{args.group}" if args.data == "full" and args.group != "G1" else "")
    tag += f"_window{args.window}" if args.window else ""
    tag += "_30plus" if args.thirds == "30plus" else ""

    df = load_citations(args.data, args.group, args.thirds)
    df = df[df["in_penalty_window"].astype(bool)].reset_index(drop=True)
    df["has_fine"] = df["has_fine"].astype(bool)
    if args.window:
        check_same_day(df)
        df = apply_window(df, args.window)
    df["log_fine"] = np.where(df["has_fine"], np.log(df["fine_total"].where(df["fine_total"] > 0)), np.nan)
    assert df.loc[df.has_fine, "log_fine"].notna().all()
    df["grade"] = df["harm"].astype(bool).map(GRADE_LABELS)

    print(f"Data: {tag}. Citations in the fines window: {len(df):,}, homes {df.ccn.nunique():,}, "
          f"states {df.state.nunique()}")
    g1, e1 = compare(df, "grade", list(GRADE_LABELS.values()), "grade")
    g2, e2 = compare(df, "leniency_third", THIRD_ORDER, "third")
    check_regressions(df, "grade", list(GRADE_LABELS.values()), e1)
    check_regressions(df, "leniency_third", THIRD_ORDER, e2)

    # Exploratory: below-harm citations whose inspection had no other harm citation
    alone = df[~df["harm"].astype(bool) & (df["n_harm"] == 0)].assign(grp="Below harm, no other harm citation")
    g3, _ = compare(alone, "grp", ["Below harm, no other harm citation"], "exploratory")

    groups = pd.concat([g1, g2, g3], ignore_index=True)
    effects = pd.concat([e1, e2], ignore_index=True)
    out = results_dir()
    groups.round(4).to_csv(out / f"fines_groups_{tag}.csv", index=False)
    effects.round(4).to_csv(out / f"fines_effects_{tag}.csv", index=False)
    figure(groups, out / f"fines_{tag}.png", f"Fines for the same harm, by grade and by state leniency ({tag})")

    pd.set_option("display.width", 200)
    show = groups[["comparison", "group", "n", "n_fined", "share_fined", "share_ci_low", "share_ci_high",
                   "typical_fine_usd", "typical_fine_ci_low", "typical_fine_ci_high",
                   "mean_fine_per_citation_usd"]]
    print(show.round(3).to_string(index=False))
    print(effects.round(3).to_string(index=False))
    print(f"Saved fines_groups_{tag}.csv, fines_effects_{tag}.csv, fines_{tag}.png in {out}")


if __name__ == "__main__":
    main()
