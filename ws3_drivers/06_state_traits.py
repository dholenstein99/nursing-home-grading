"""WS3 package 4 (exploratory): do traits of the state system explain the state differences?

Takes the WS2 multilevel model unchanged (imported from ws2_differences/02_model.py, not edited):
    harm ~ F-tag + inspection type + log(report length) + year + (1 | state)
fits it once as it is (reproduces the WS2 state SD) and then again with state traits added as
fixed effects. A trait that explains part of the state differences makes the state SD smaller:
    variance explained = 1 - (SD with traits / SD without traits)^2   (latent logit scale)

State traits (choices written in the chat with the team, Oct 2026):
  * complaint_share_10pp: share of complaint inspections among all inspections of the state,
    2023 to 2026 (inspections.parquet, is_complaint, territories left out), per 10 pp.
  * inspection_frequency_months: months between standard inspections (WS4 state_table; one
    value per state, the mean over the years where it is filled).
  * governor_democrat: governor party in the inspection year (WS4 state_table; Independent
    counts as not Democrat). The only trait that changes over time.
  * CMS region: the 10 HHS/CMS regions (fixed map below), reference = Region 4 Atlanta.
  * Survey agency size: left out, no public state-by-state source was found.
  Continuous traits are centred on the mean over the 51 states, so the intercept stays the
  average state. With only 51 states, at most 3 traits enter together (plus one run that also
  adds the 9 region dummies, to be read with care).
  Model comparison: likelihood ratio test of each model against the model without traits.

Run from the repository root (full data only):
    python ws3_drivers/06_state_traits.py --data full                     # G1 (main)
    python ws3_drivers/06_state_traits.py --data full --group G2          # secondary
    python ws3_drivers/06_state_traits.py --data full --check rule_only   # or no_unclear
    Region checks (G1; rows added to drivers_state_full.csv, data = full_without_..., full_region_placebo):
    python ws3_drivers/06_state_traits.py --data full --exclude-states CA      # region model without CA
    python ws3_drivers/06_state_traits.py --data full --exclude-states NJ,NY   # without NJ and NY
    python ws3_drivers/06_state_traits.py --data full --region-placebo        # random regions, 1,000 times

Output (Teams 06 Workstreams/WS3_Drivers/WS3 results):
    drivers_state_full[_G2][_rule_only|_no_unclear].csv  one row per model and term; a rerun replaces
    only its own rows (column data)
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ws3_common import results_dir

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

# The WS2 model, imported read-only (file name starts with a digit, so importlib is needed).
_spec = importlib.util.spec_from_file_location(
    "ws2_model", Path(__file__).resolve().parents[1] / "ws2_differences" / "02_model.py")
ws2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ws2)

CMS_REGION = {
    1: ["CT", "ME", "MA", "NH", "RI", "VT"],                  # Boston
    2: ["NJ", "NY"],                                          # New York
    3: ["DE", "DC", "MD", "PA", "VA", "WV"],                  # Philadelphia
    4: ["AL", "FL", "GA", "KY", "MS", "NC", "SC", "TN"],      # Atlanta (reference)
    5: ["IL", "IN", "MI", "MN", "OH", "WI"],                  # Chicago
    6: ["AR", "LA", "NM", "OK", "TX"],                        # Dallas
    7: ["IA", "KS", "MO", "NE"],                              # Kansas City
    8: ["CO", "MT", "ND", "SD", "UT", "WY"],                  # Denver
    9: ["AZ", "CA", "HI", "NV"],                              # San Francisco
    10: ["AK", "ID", "OR", "WA"],                             # Seattle
}
REGION_NAMES = {1: "Boston", 2: "New York", 3: "Philadelphia", 4: "Atlanta", 5: "Chicago",
                6: "Dallas", 7: "Kansas City", 8: "Denver", 9: "San Francisco", 10: "Seattle"}
REF_REGION = 4
REGION_TERMS = [f"region_{r}" for r in CMS_REGION if r != REF_REGION]

LABELS = {
    "complaint_share_10pp": "Share of complaint inspections in the state (per 10 pp)",
    "inspection_frequency_months": "Months between standard inspections",
    "governor_democrat": "Governor: Democrat",
    **{f"region_{r}": f"CMS region {r} {REGION_NAMES[r]} (vs 4 Atlanta)" for r in CMS_REGION if r != REF_REGION},
}
MODELS = {   # model name -> trait terms added to the WS2 model
    "no_traits": [],
    "complaint_share": ["complaint_share_10pp"],
    "inspection_frequency": ["inspection_frequency_months"],
    "governor": ["governor_democrat"],
    "region": REGION_TERMS,
    "three_traits": ["complaint_share_10pp", "inspection_frequency_months", "governor_democrat"],
    "three_traits_region": ["complaint_share_10pp", "inspection_frequency_months", "governor_democrat"]
                           + REGION_TERMS,
}


def state_traits():
    """One row per state: complaint share, inspection frequency, CMS region."""
    ins = config.load("inspections", columns=["state", "year", "is_complaint", "territory"])
    ins = ins[~ins["territory"].astype(bool) & ins["year"].between(2023, 2026)]
    compl = ins["is_complaint"].astype("string").str.lower().eq("true")
    st = compl.groupby(ins["state"]).mean().rename("complaint_share").to_frame()

    tab = config.load_handover("state_table", columns=["state", "year", "inspection_frequency_months"])
    st = st.join(tab.groupby("state")["inspection_frequency_months"].mean())
    region = {s: r for r, states in CMS_REGION.items() for s in states}
    st["region"] = st.index.map(region)
    return st


def add_traits(df, st):
    out = df.merge(st, left_on="state", right_index=True, how="left")
    if out[["complaint_share", "inspection_frequency_months", "region"]].isna().any().any():
        missing = sorted(out.loc[out.region.isna() | out.complaint_share.isna(), "state"].unique())
        sys.exit(f"State traits missing for: {missing}")
    cs = st.loc[st.index.isin(df.state.unique())]       # centre on the mean over the states
    out["complaint_share_10pp"] = (out["complaint_share"] - cs["complaint_share"].mean()) * 10
    out["inspection_frequency_months"] = (out["inspection_frequency_months"]
                                          - cs["inspection_frequency_months"].mean())
    for r in CMS_REGION:
        if r != REF_REGION:
            out[f"region_{r}"] = (out["region"] == r).astype(float)

    gov = config.load_handover("state_table", columns=["state", "year", "governor_party"])
    out = out.merge(gov, on=["state", "year"], how="left")
    if out["governor_party"].isna().any():
        sys.exit("Governor party missing for some state-years")
    out["governor_democrat"] = out["governor_party"].str.lower().str.startswith("d").astype(float)
    return out


def fit_model(df, terms):
    X, names = ws2.design(df)
    if terms:
        X = np.column_stack([X] + [df[t].to_numpy(float) for t in terms])
        names = names + terms
    y = df["harm"].to_numpy(float)
    states, idx = ws2._state_index(df)
    params, se, ll_m, _, ok = ws2.fit(X, y, idx, len(states))
    sd = float(np.exp(params[-1]))
    return dict(params=pd.Series(params[:-1], index=names), se=pd.Series(se[:-1], index=names),
                sd=sd, sd_lo=float(np.exp(params[-1] - 1.96 * se[-1])),
                sd_hi=float(np.exp(params[-1] + 1.96 * se[-1])), loglik=ll_m, converged=ok)


COLS = ["data", "model", "term", "label", "estimate", "std_error", "odds_ratio", "or_ci_low",
        "or_ci_high", "p_value", "state_sd", "state_sd_ci_low", "state_sd_ci_high",
        "variance_explained", "lr_vs_no_traits", "lr_df", "lr_p_value", "n_reports", "n_states",
        "converged", "r2_weighted", "placebo_share_ge_real", "n_permutations"]


def save_rows(rows, tag, group):
    """Write the rows of this run into drivers_state_<file>.csv, replacing earlier rows of the same run.

    The region checks (--exclude-states, --region-placebo) go into the file of their group, so all
    G1 results stay in drivers_state_full.csv.
    """
    out = results_dir() / f"drivers_state_{tag if group is None else group}.csv"
    new = pd.DataFrame(rows).reindex(columns=COLS)
    if out.exists():
        old = pd.read_csv(out)
        new = pd.concat([old[old["data"] != tag].reindex(columns=COLS), new], ignore_index=True)
    new.to_csv(out, index=False)
    print(f"\nSaved {out}")


def region_placebo(n_perm=1000, seed=42):
    """Placebo for the region result on the WS2 state scores (G1 main run, leniency_state_full).

    Weighted regression (weights 1/SE^2) of the 51 leniency scores on the CMS region dummies.
    leniency_state_full has no SE column, so SE = (ci_high - ci_low) / (2 x 1.96) from its 95%
    interval (the interval is not exactly symmetric: an approximation). Then the states are
    randomly reassigned to 10 fake regions of the same sizes, n_perm times (fixed seed), and the
    share of fake R^2 at or above the real R^2 is reported.
    """
    import statsmodels.api as sm
    s = config.load_handover("leniency_state_full",
                             columns=["state", "leniency_score", "leniency_ci_low", "leniency_ci_high"])
    se = (s["leniency_ci_high"] - s["leniency_ci_low"]) / (2 * 1.96)
    w = 1 / se ** 2
    region = {st: r for r, states in CMS_REGION.items() for st in states}
    real = s["state"].map(region).to_numpy()

    def r2(labels):
        X = pd.get_dummies(pd.Series(labels), drop_first=True, dtype=float)
        return sm.WLS(s["leniency_score"].to_numpy(), sm.add_constant(X.to_numpy()), weights=w).fit().rsquared

    r2_real = r2(real)
    rng = np.random.default_rng(seed)
    fake = np.array([r2(rng.permutation(real)) for _ in range(n_perm)])
    share = float((fake >= r2_real).mean())
    print(f"Region placebo (WS2 state scores, {len(s)} states): weighted R^2 real regions {r2_real:.3f}; "
          f"fake regions median {np.median(fake):.3f} (90th percentile {np.quantile(fake, 0.9):.3f}); "
          f"share of fake R^2 >= real {share:.3f} ({n_perm} permutations, seed {seed})")
    return [{"data": "full_region_placebo", "model": "region_placebo", "term": "region_dummies",
             "label": "WS2 state scores on CMS region dummies (weighted 1/SE^2) vs random regions",
             "r2_weighted": r2_real, "placebo_share_ge_real": share, "n_permutations": n_perm,
             "n_states": len(s)}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["full"], default="full", help="full data only")
    ap.add_argument("--group", choices=["G1", "G2"], default="G1")
    ap.add_argument("--check", choices=["none", "no_unclear", "rule_only"], default="none")
    ap.add_argument("--exclude-states", help="region check: leave out these states (comma list, e.g. CA "
                    "or NJ,NY) and fit only the models without traits and with region")
    ap.add_argument("--region-placebo", action="store_true",
                    help="region check: placebo with random regions on the WS2 state scores (fast)")
    args = ap.parse_args()
    tag = "full" + ("" if args.group == "G1" else f"_{args.group}") + \
          ("" if args.check == "none" else f"_{args.check}")
    file_tag = None
    if args.region_placebo:
        return save_rows(region_placebo(), "full_region_placebo", tag)

    df = ws2.load_data("full", args.group, drop_unclear=args.check == "no_unclear",
                       rule_selected=args.check == "rule_only")
    st = state_traits()
    models = MODELS
    if args.exclude_states:
        drop = sorted(s.strip().upper() for s in args.exclude_states.split(","))
        df = df[~df["state"].isin(drop)].reset_index(drop=True)
        st = st.drop(index=drop)
        file_tag, tag = tag, f"{tag}_without_{'_'.join(drop)}"
        models = {"no_traits": [], "region": REGION_TERMS}
    df = add_traits(df, st)
    # a region without any state left (e.g. region 2 without NJ and NY) has no dummy
    models = {m: [t for t in terms if df[t].nunique() > 1] for m, terms in models.items()}
    print(f"Data: {tag}. Reports {len(df):,}, states {df.state.nunique()}, harm share {df.harm.mean():.1%}")
    print(f"State traits over the {len(st)} states: complaint share "
          f"{st.complaint_share.min():.2f} to {st.complaint_share.max():.2f}, inspection frequency "
          f"{st.inspection_frequency_months.min():.1f} to {st.inspection_frequency_months.max():.1f} months")

    rows, base = [], None
    for model, terms in models.items():
        r = fit_model(df, terms)
        if base is None:
            base = r
        var_expl = 1 - (r["sd"] / base["sd"]) ** 2
        lr = max(0.0, 2 * (r["loglik"] - base["loglik"]))
        lr_p = stats.chi2.sf(lr, len(terms)) if terms else np.nan
        print(f"\n{model}: state SD {r['sd']:.3f} ({r['sd_lo']:.3f} to {r['sd_hi']:.3f}), "
              f"variance explained {var_expl:+.1%}, LR {lr:.2f} on {len(terms)} df, p = {lr_p:.3g}, "
              f"converged = {r['converged']}")
        common = {"data": tag, "model": model, "n_reports": len(df), "n_states": df.state.nunique(),
                  "state_sd": r["sd"], "state_sd_ci_low": r["sd_lo"], "state_sd_ci_high": r["sd_hi"],
                  "variance_explained": var_expl, "lr_vs_no_traits": lr, "lr_df": len(terms),
                  "lr_p_value": lr_p, "converged": r["converged"]}
        if not terms:
            rows.append({**common, "term": "", "label": "WS2 model without state traits"})
        for t in terms:
            b, s = r["params"][t], r["se"][t]
            p = 2 * stats.norm.sf(abs(b / s)) if np.isfinite(s) else np.nan
            rows.append({**common, "term": t, "label": LABELS[t], "estimate": b, "std_error": s,
                         "odds_ratio": np.exp(b), "or_ci_low": np.exp(b - 1.96 * s),
                         "or_ci_high": np.exp(b + 1.96 * s), "p_value": p})
            print(f"  {LABELS[t]:<55} OR {np.exp(b):.2f} ({np.exp(b - 1.96 * s):.2f} to "
                  f"{np.exp(b + 1.96 * s):.2f}), p = {p:.3g}")

    save_rows(rows, tag, file_tag)
    print("Odds ratios are for a harm grade (G-I): below 1 = more lenient grading.")


if __name__ == "__main__":
    main()
