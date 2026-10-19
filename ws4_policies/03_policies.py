"""WS4 step 5: policy tests P1 to P3 (SQ3: is the variation or the bias smaller where or when a
policy applies?). Method: section 3 of the WS4 document (proposal of 17 Oct 2026, agreed by the
team on 19 Oct 2026 with three additions: Holm across the two main outcomes, a placebo cutoff for
P1, and P2 framed as an association with CMS region as a check).

P1  CMS guidance for inspectors, 28 Apr 2025: before vs after the inspection date.
P2  Inspection frequency: thirds of states (often / middle / rarely) by the months between
    standard inspections (state_table; check: average of all stored gaps).
P3  Governor party in the year of inspection (mainly descriptive).
P4  Not tested (no dated per-state source by 11 Oct 2026).

Three outcomes per policy:
  (a) spread between states: the WS2 model (harm ~ F-tag + inspection type + log(report length)
      + year + (1 | state)) fitted on each subset with Catarina's code; spread = state SD (logit)
      and median odds ratio, 95% CI from the model's standard error of log(SD).
  (b) share of lenient grades (main outcome for the one-sentence verdict):
      P1: logistic lenient ~ after + F-tag + inspection type + log(length) + state fixed effects,
          errors clustered by home.
      P2: logistic lenient ~ frequency third + F-tag + inspection type + log(length) + year,
          errors clustered by state (frequency is a state value).
      P3: as P2 with Democrat governor instead of the third (descriptive).
  (c) Black-share link: WS3 Model B (Miklos's code) plus Black share x policy.
Verdict: from (b), the two main outcomes (P1 after vs before, P2 often vs rarely) are Holm-corrected
together. "helps" (P2: "linked to fewer lenient grades", an association, since frequency is a state
trait) only if the Holm-adjusted p < 0.05 and the odds ratio < 1; otherwise "no evidence".
The P3 interaction (Black share x Democrat governor) is exploratory.
Note for the text: before and after share states and homes, so the test of the SD difference
(subsets treated as independent) is conservative.

Run from the repository root (test set until the method is agreed and written into the WS4 doc):
    python ws4_policies/03_policies.py                        # test set, all policies and parts
    python ws4_policies/03_policies.py --parts bc             # skip the slower spread fits
    python ws4_policies/03_policies.py --check window1y       # P1: one year before and after
    python ws4_policies/03_policies.py --check allgaps        # P2: all-gaps frequency measure
    python ws4_policies/03_policies.py --check placebo        # P1: fake cutoff 28 Apr 2024, data before 28 Apr 2025
    python ws4_policies/03_policies.py --check region         # P2: CMS region as a control in (b)
    python ws4_policies/03_policies.py --data full [--group G2] [--check rule_only]

Output: Teams 06 Workstreams/WS4_Consequences_and_Policies/WS4 results/
    policy_results_<tag>.csv, policy_spread_<tag>.csv, policy_verdicts_<tag>.csv,
    freq_thirds_<latest|all_gaps>.csv (state, months, third; usable with WS2's --states-file --third)
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from statsmodels.stats.multitest import multipletests

from ws4_common import CMS_GUIDANCE_DATE, STATE_TO_REGION, config, results_dir

# True only once the team has agreed the method and it is written into the WS4 document.
METHOD_AGREED = True   # agreed 19 Oct 2026, written into the WS4 document (section 3) and the change log

REPO = Path(__file__).resolve().parents[1]
GUIDANCE = pd.Timestamp(CMS_GUIDANCE_DATE)
PLACEBO = pd.Timestamp("2024-04-28")                   # fake cutoff, one year before the guidance
Z = stats.norm.ppf(0.975)
THIRDS = ["often", "middle", "rarely"]                 # reference for P2 = rarely
CHECKS = ["none", "rule_only", "window1y", "placebo", "allgaps", "region"]
CHECK_POLICIES = {"window1y": {"P1"}, "placebo": {"P1"}, "allgaps": {"P2"}, "region": {"P2"}}


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ws2_model():
    """Catarina's WS2 model code (read only, nothing in her folder is changed)."""
    return _load_module("ws2_model", REPO / "ws2_differences" / "02_model.py")


def ws3_common():
    """Miklos's WS3 Model B setup (read only)."""
    sys.path.insert(0, str(REPO / "ws3_drivers"))
    import ws3_common as w  # noqa: E402
    return w


# ----------------------------------------------------------------------------- data
def load_reports(data, group, check):
    cols = ["ccn", "eventid", "tag", "state", "inspection_date", "year", "harm", "lenient",
            "is_standard", "is_complaint", "len"]
    if data == "test":
        if check == "rule_only":
            raise SystemExit("--check rule_only needs the language model facts: use --data full")
        df = config.load_testset(columns=cols)
    else:
        df = config.load_handover("analysis_sample", columns=cols + ["same_harm_group", "selected_by_rule"])
        df = df[df["same_harm_group"] == group]
        if check == "rule_only":
            df = df[df["selected_by_rule"].astype(bool)]
        df = df[cols]
    df = df.dropna(subset=["state", "len", "year", "inspection_date"]).copy()
    df["harm"] = df["harm"].astype(bool).astype(int)
    df["lenient"] = df["lenient"].astype(bool).astype(int)
    df["is_standard"] = df["is_standard"].astype(bool)
    df["is_complaint"] = df["is_complaint"].astype(bool)
    df["inspection_type"] = np.select(
        [df.is_standard & ~df.is_complaint, ~df.is_standard & df.is_complaint, df.is_standard & df.is_complaint],
        ["standard only", "complaint only", "both"], default="other")
    df["after"] = (df["inspection_date"] >= GUIDANCE).astype(int)
    if check == "window1y":
        lo, hi = GUIDANCE - pd.DateOffset(years=1), GUIDANCE + pd.DateOffset(years=1)
        df = df[(df["inspection_date"] >= lo) & (df["inspection_date"] < hi)]
    if check == "placebo":                             # only data before the real guidance, fake cutoff
        df = df[df["inspection_date"] < GUIDANCE].copy()
        df["after"] = (df["inspection_date"] >= PLACEBO).astype(int)
    return df.reset_index(drop=True)


def frequency_by_state(measure):
    """One value per state (months between standard inspections) and its third."""
    if measure == "latest":
        st = config.load_handover("state_table", columns=["state", "year", "inspection_frequency_months"])
        f = st.dropna().groupby("state")["inspection_frequency_months"].first().rename("months")
    else:                                              # check: average of all stored gaps per home
        s1 = _load_module("ws4_state_table", REPO / "ws4_policies" / "01_state_table.py")
        std = s1.standard_inspections()
        gap = std.groupby("ccn")["inspection_date"].diff().dt.days / s1.DAYS_PER_MONTH
        home = std.assign(gap=gap).dropna(subset=["gap"]).groupby("ccn").agg(state=("state", "first"),
                                                                             gap=("gap", "mean"))
        f = home.groupby("state")["gap"].mean().rename("months")
    f = f.reset_index()
    f["freq_third"] = pd.qcut(f["months"].rank(method="first"), 3, labels=THIRDS).astype(str)
    f.rename(columns={"freq_third": "third"}).round({"months": 2}).to_csv(
        results_dir() / f"freq_thirds_{measure}.csv", index=False)
    return f


def add_policy_columns(df, freq):
    df = df.merge(freq[["state", "freq_third"]], on="state", how="left", validate="many_to_one")
    st = config.load_handover("state_table", columns=["state", "year", "governor_party"])
    st["year"] = st["year"].astype(int)
    df = df.merge(st, on=["state", "year"], how="left", validate="many_to_one")
    df["democrat"] = df["governor_party"].str.lower().str.startswith("d").astype(float)
    for t in THIRDS:
        df[f"freq_{t}"] = (df["freq_third"] == t).astype(float)
    df["cms_region"] = df["state"].map(STATE_TO_REGION)
    return df


# ----------------------------------------------------------------------------- (a) spread
def spread(d, label):
    m = ws2_model()
    d = d.reset_index(drop=True)
    X, _ = m.design(d)
    y = d["harm"].to_numpy(float)
    states, idx = m._state_index(d)
    params, se, _, _, ok = m.fit(X, y, idx, len(states))
    ls, ses = params[-1], se[-1]
    to_mor = lambda s: float(np.exp(np.sqrt(2) * s * stats.norm.ppf(0.75)))  # noqa: E731
    sig, lo, hi = np.exp(ls), np.exp(ls - Z * ses), np.exp(ls + Z * ses)
    return {"subset": label, "n": len(d), "n_states": len(states), "converged": ok,
            "log_sd": ls, "se_log_sd": ses, "state_sd": sig, "sd_ci_low": lo, "sd_ci_high": hi,
            "median_or": to_mor(sig), "mor_ci_low": to_mor(lo), "mor_ci_high": to_mor(hi)}


def spread_contrast(policy, a, b):
    """Ratio of state SDs, subset b vs reference a, on the log scale (subsets treated as independent)."""
    diff = b["log_sd"] - a["log_sd"]
    se = np.hypot(a["se_log_sd"], b["se_log_sd"])
    return {"policy": policy, "part": "a", "outcome": "spread between states (state SD)",
            "contrast": f"{b['subset']} vs {a['subset']}", "estimate_type": "SD ratio",
            "estimate": np.exp(diff), "ci_low": np.exp(diff - Z * se), "ci_high": np.exp(diff + Z * se),
            "p_value": 2 * stats.norm.sf(abs(diff / se)), "n_used": a["n"] + b["n"]}


# ----------------------------------------------------------------------------- (b) lenient share
def logit(d, focal, state_fe, cluster, with_year, region=False):
    d = d.reset_index(drop=True)
    if state_fe:                                       # states without variation carry no information
        d = d[d.groupby("state")["lenient"].transform("nunique") > 1].reset_index(drop=True)
    parts = [d[focal].astype(float)]
    tags = pd.get_dummies(d["tag"].astype(str), prefix="tag", drop_first=True, dtype=float)
    parts += [tags,
              (d["inspection_type"] == "complaint only").astype(float).rename("type_complaint_only"),
              (d["inspection_type"] == "both").astype(float).rename("type_both")]
    ll = np.log(d["len"].astype(float))
    parts.append(((ll - ll.mean()) / ll.std()).rename("log_length_z"))
    if with_year:
        parts.append((d["year"] - d["year"].mean()).astype(float).rename("year_centred"))
    if state_fe:
        parts.append(pd.get_dummies(d["state"], prefix="state", drop_first=True, dtype=float))
    if region:
        parts.append(pd.get_dummies(d["cms_region"], prefix="region", drop_first=True, dtype=float))
    X = pd.concat(parts, axis=1)
    X = sm.add_constant(X.loc[:, X.nunique() > 1])
    groups = pd.factorize(d[cluster])[0]
    res = sm.Logit(d["lenient"].astype(float), X).fit(
        method="newton", maxiter=200, disp=False, cov_type="cluster", cov_kwds={"groups": groups})
    return res, d


def or_rows(policy, part, outcome, res, terms, labels, n_used, note=""):
    ci = res.conf_int()
    return [{"policy": policy, "part": part, "outcome": outcome, "contrast": labels[t],
             "estimate_type": "odds ratio", "estimate": float(np.exp(res.params[t])),
             "ci_low": float(np.exp(ci.loc[t, 0])), "ci_high": float(np.exp(ci.loc[t, 1])),
             "p_value": float(res.pvalues[t]), "n_used": int(n_used), "note": note}
            for t in terms if t in res.params]


# ----------------------------------------------------------------------------- (c) Black-share link
def model_b_data(data, group, check, reports):
    w = ws3_common()
    ws3_check = "rule_only" if check == "rule_only" else "none"
    df = w.build_drivers(w.load_data(data, group, ws3_check))
    keys = ["ccn", "eventid", "tag"]
    extra = reports[keys + ["after", "freq_third", "democrat"] + [f"freq_{t}" for t in THIRDS]]
    df = df.merge(extra, on=keys, how="inner", validate="one_to_one")  # inner: window1y keeps its rows
    race = df[df["black_10pp"].notna()].reset_index(drop=True)
    return w, race


def interaction(policy, w, race, policy_cols, labels, main_effects=True):
    """main_effects=False for state-level policy columns: with state fixed effects their main
    effect is absorbed (collinear), only the interaction with Black share is identified."""
    d = race.copy()
    # Centre year in our copy (Model B enters it linearly): only the intercept changes, and the
    # Newton steps converge reliably (raw years near 2024 make the intercept about 175).
    d["year"] = d["year"] - d["year"].mean()
    focal = ["black_10pp"] + (policy_cols if main_effects else [])
    for c in policy_cols:
        d[f"black_x_{c}"] = d["black_10pp"] * d[c]
        focal.append(f"black_x_{c}")
    res, n_used, notes = w.fit_logit(d, focal, len(race), w.CONTROLS)
    if not res.mle_retvals.get("converged", True):
        notes += " | NOT CONVERGED"
    terms = [f"black_x_{c}" for c in policy_cols]
    rows = or_rows(policy, "c", "Black-share link (interaction, per 10 pp)", res, terms,
                   {f"black_x_{c}": labels[c] for c in policy_cols}, n_used, notes)
    return rows


# ----------------------------------------------------------------------------- verdicts
def verdict(policy, row, p):
    if row is None:
        return "not run"
    good = "helps" if policy == "P1" else "linked to fewer lenient grades (association)"
    if p < 0.05 and row["estimate"] < 1:
        return good
    if p < 0.05 and row["estimate"] > 1:
        return "no evidence (the estimate points the other way)"
    return "no evidence"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["test", "full"], default="test")
    ap.add_argument("--group", choices=["G1", "G2"], default="G1")
    ap.add_argument("--check", choices=CHECKS, default="none")
    ap.add_argument("--parts", default="abc", help="any of a (spread), b (lenient share), c (Black-share link)")
    ap.add_argument("--policies", default="P1,P2,P3")
    args = ap.parse_args()
    if args.data == "full" and not METHOD_AGREED:
        raise SystemExit("The P1-P3 method is not yet agreed and written into the WS4 document: "
                         "run on the test set only (METHOD_AGREED = False).")
    policies = set(args.policies.split(","))
    if args.check in CHECK_POLICIES:
        policies &= CHECK_POLICIES[args.check]
    if args.check == "region":                          # the region control only enters (b)
        args.parts = "b"
    if args.group != "G1" and "a" in args.parts:
        print("Spread (a) is fitted on G1 only (as in WS2): skipped for", args.group)
        args.parts = args.parts.replace("a", "")
    tag = args.data + (f"_{args.group}" if args.data == "full" and args.group != "G1" else "")
    tag += f"_{args.check}" if args.check != "none" else ""
    if args.parts != "abc" or policies != {"P1", "P2", "P3"}:   # partial runs never overwrite each other
        tag += f"_{''.join(sorted(args.parts))}_{'-'.join(sorted(policies))}"

    reports = load_reports(args.data, args.group, args.check)
    freq = frequency_by_state("all_gaps" if args.check == "allgaps" else "latest")
    reports = add_policy_columns(reports, freq)
    print(f"Data: {tag}. Same-harm citations {len(reports):,}, homes {reports.ccn.nunique():,}, "
          f"states {reports.state.nunique()}; after the cutoff: {reports.after.sum():,}; "
          f"lenient {reports.lenient.mean():.1%}")
    print("Citations per frequency third:", reports.freq_third.value_counts().to_dict())

    p1_label = ("after vs before 28 Apr 2024 (placebo)" if args.check == "placebo"
                else "after vs before 28 Apr 2025")
    rows, spreads = [], []
    if "b" in args.parts:
        if "P1" in policies:
            res, d = logit(reports, ["after"], state_fe=True, cluster="ccn", with_year=False)
            rows += or_rows("P1", "b", "share of lenient grades", res, ["after"], {"after": p1_label}, len(d))
        if "P2" in policies:
            res, d = logit(reports, ["freq_often", "freq_middle"], state_fe=False, cluster="state", with_year=True,
                           region=args.check == "region")
            rows += or_rows("P2", "b", "share of lenient grades (association)", res, ["freq_often", "freq_middle"],
                            {"freq_often": "often vs rarely inspected", "freq_middle": "middle vs rarely inspected"},
                            len(d))
        if "P3" in policies:
            res, d = logit(reports.dropna(subset=["democrat"]), ["democrat"], state_fe=False,
                           cluster="state", with_year=True)
            rows += or_rows("P3", "b", "share of lenient grades (descriptive)", res, ["democrat"],
                            {"democrat": "Democrat vs other governor"}, len(d))

    if "a" in args.parts:
        if "P1" in policies:
            before = spread(reports[reports.after == 0], "before")
            after = spread(reports[reports.after == 1], "after")
            spreads += [dict(policy="P1", **before), dict(policy="P1", **after)]
            rows.append(spread_contrast("P1", before, after))
        if "P2" in policies:
            fits = {t: spread(reports[reports.freq_third == t], t) for t in THIRDS}
            spreads += [dict(policy="P2", **v) for v in fits.values()]
            rows.append(spread_contrast("P2", fits["rarely"], fits["often"]))
            rows.append(spread_contrast("P2", fits["rarely"], fits["middle"]))

    if "c" in args.parts:
        w, race = model_b_data(args.data, args.group, args.check, reports)
        print(f"Model B rows with race data: {len(race):,}")
        if "P1" in policies:
            rows += interaction("P1", w, race, ["after"], {"after": "Black share x after"})
        if "P2" in policies:
            rows += interaction("P2", w, race, ["freq_often", "freq_middle"],
                                {"freq_often": "Black share x often (vs rarely)",
                                 "freq_middle": "Black share x middle (vs rarely)"}, main_effects=False)
        if "P3" in policies:
            # In 2023-2026 the party changes only in LA and VA, so its main effect is (almost) absorbed
            # by the state fixed effects (no convergence): as for P2, only the interaction is estimated.
            p3 = interaction("P3", w, race.dropna(subset=["democrat"]), ["democrat"],
                             {"democrat": "Black share x Democrat governor"}, main_effects=False)
            for r in p3:
                r["outcome"] += " - exploratory"
            rows += p3

    tab = pd.DataFrame(rows)
    out = results_dir()
    tab.to_csv(out / f"policy_results_{tag}.csv", index=False)
    if spreads:
        pd.DataFrame(spreads).to_csv(out / f"policy_spread_{tag}.csv", index=False)

    main_contrast = {"P1": p1_label, "P2": "often vs rarely inspected"}
    hits = {}
    if not tab.empty:
        for p, c in main_contrast.items():
            h = tab[(tab.policy == p) & (tab.part == "b") & (tab.contrast == c)]
            if len(h):
                hits[p] = h.index[0]
    tab["p_holm"] = np.nan
    if len(hits) == 2:                                 # Holm across the two main outcomes
        idx = list(hits.values())
        tab.loc[idx, "p_holm"] = multipletests(tab.loc[idx, "p_value"], method="holm")[1]
    verdicts = []
    for p, i in hits.items():
        holm = len(hits) == 2
        pv = tab.loc[i, "p_holm"] if holm else tab.loc[i, "p_value"]
        verdicts.append({"policy": p, "main outcome": "share of lenient grades", "contrast": tab.loc[i, "contrast"],
                         "odds_ratio": tab.loc[i, "estimate"], "ci_low": tab.loc[i, "ci_low"],
                         "ci_high": tab.loc[i, "ci_high"], "p_value": tab.loc[i, "p_value"],
                         "p_used": pv, "p_used_is": "Holm (P1 and P2)" if holm else "unadjusted (check run)",
                         "verdict": verdict(p, tab.loc[i], pv)})
    tab.to_csv(out / f"policy_results_{tag}.csv", index=False)
    if verdicts:
        pd.DataFrame(verdicts).to_csv(out / f"policy_verdicts_{tag}.csv", index=False)

    pd.set_option("display.width", 220)
    if not tab.empty:
        print(tab.drop(columns=["note"], errors="ignore").round(3).to_string(index=False))
    if spreads:
        print(pd.DataFrame(spreads)[["policy", "subset", "n", "n_states", "converged", "state_sd", "sd_ci_low",
                                     "sd_ci_high", "median_or"]].round(3).to_string(index=False))
    for v in verdicts:
        print(f"{v['policy']}: {v['verdict']} ({v['contrast']}, {v['main outcome']}; "
              f"OR {v['odds_ratio']:.2f}, 95% CI {v['ci_low']:.2f} to {v['ci_high']:.2f}, "
              f"p {v['p_used_is']} = {v['p_used']:.3f})")
    print(f"Saved policy_*_{tag}.csv in {out}")


if __name__ == "__main__":
    main()
