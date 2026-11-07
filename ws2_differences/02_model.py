"""WS2 step 2: multilevel model, leniency scores and the ranked figure.

Model (analysis plan, section 3):
    harm ~ F-tag + inspection type + log(report length) + year + (1 | state)
A logistic regression with a random intercept per state, fitted by maximum likelihood
(numerical integration over the state effect). On the test set the F-tag is constant
and drops out automatically.

Choices the plan leaves open (also written in the chat with the team):
  * year enters as a linear term (centred), log(length) is centred and scaled.
  * Leniency score per state: LENIENT = POSITIVE. It is the NEGATIVE of the state effect,
    in percentage points of the harm share against the average state
    (average over all reports of P(harm | state effect) - P(harm | no state effect)).
    Interval: 95% interval of the state effect given the fitted model (it does not include
    the uncertainty of the model coefficients).
  * Leniency score per report = predicted P(harm) WITHOUT the state effect minus the actual
    outcome (1 = harm grade). Positive = milder than the facts suggest.
  * leniency_third: strict / middle / lenient = thirds of all states by leniency score.
  * leniency_third_30plus (full files only): the same thirds among states with 30 or more cases.
  * Full data: reference F-tag = most common tag (F689). --group G2, --no-unclear, --rule-selected, --year-cat and --period are
    secondary / robustness runs: they write tables and a figure but no hand-over files.

Run from the repository root:
    python ws2_differences/02_model.py              # test set (default)
    python ws2_differences/02_model.py --data full  # analysis_sample.parquet (about 18 Oct)

Output:
  04 Dataset/handover/leniency_state_<test|full>.parquet and leniency_report_<test|full>.parquet
  WORK_DIR/ws2_results/  ranked figure (png), model_summary.csv, state_table.csv
  (copy the figure and tables to Teams, 06 Workstreams/WS2 results).
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # several parallel fits must not each grab every CPU core
    os.environ.setdefault(_v, "1")
import argparse
import sys
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import expit, logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load_testset, load_handover, save_handover, WORK_DIR  # noqa: E402

CUTOFF_P1 = "2025-04-28"          # CMS guidance date (WS4 policy P1)
MIN_CASES = 30                    # headline range uses states with at least this many cases
OUT_DIR = WORK_DIR / "ws2_results"
# Integration over the state effect: fine grid on a standard normal (stable also for states with many cases)
NODES = np.linspace(-7, 7, 561)
WEIGHTS = stats.norm.pdf(NODES)
WEIGHTS = WEIGHTS / WEIGHTS.sum()


# ----------------------------------------------------------------------------- data
def load_data(which, group="G1", drop_unclear=False, rule_selected=False, period=None, cutoff=None, window=None, states=None, hip_only=False):
    cols = ["ccn", "eventid", "tag", "state", "harm", "is_standard", "is_complaint", "len", "year"]
    if which == "test":
        df = load_testset(columns=cols)
    else:
        df = load_handover("analysis_sample", columns=cols + ["same_harm_group", "fact_any_unclear", "selected_by_rule",
                                                              "inspection_date"])
        # G1 (primary): fracture caused by a care failure. G2 (secondary): hospital stay caused by a care failure, no fracture.
        df = df[df["same_harm_group"] == group]
        if drop_unclear:                                 # robustness: drop reports with "unclear" in the fact columns
            df = df[~df["fact_any_unclear"].astype(bool)]
        if rule_selected:                                # robustness: only reports kept by the original selection rule
            df = df[df["selected_by_rule"].astype(bool)]
        if period:                                       # P1: before / after the cutoff date (inspection date)
            d = pd.to_datetime(df["inspection_date"])
            df = df[(d < pd.Timestamp(cutoff)) if period == "before" else (d >= pd.Timestamp(cutoff))]
        if window:                                       # check: only inspections inside [start, end] (e.g. one year around the cutoff)
            d = pd.to_datetime(df["inspection_date"])
            df = df[(d >= pd.Timestamp(window[0])) & (d <= pd.Timestamp(window[1]))]
        if hip_only:                                     # robustness: only citations whose injury is on the hip (body part from the language model)
            full = load_handover("analysis_sample")
            cand = [c for c in full.columns if "body_part" in c.lower()]
            if not cand:
                raise SystemExit("No column with 'body_part' in analysis_sample; check COLUMNS.xlsx and tell Claude the column name.")
            bp = "fact_body_part" if "fact_body_part" in cand else cand[0]
            print(f"hip-only check: using column '{bp}'; values: {full[bp].value_counts(dropna=False).head(8).to_dict()}")
            keep = full.loc[full[bp].astype(str).str.lower().str.strip() == "hip", ["ccn", "eventid", "tag"]].drop_duplicates()
            df = df[cols].merge(keep, on=["ccn", "eventid", "tag"], how="inner")
            print(f"hip-only check: {len(df)} citations kept")
        df = df[cols]
    if states is not None:                               # P2: only the given states (e.g. one frequency third)
        df = df[df["state"].isin(states)]
    df = df.dropna(subset=["state", "harm", "len", "year"]).copy()
    df["harm"] = df["harm"].astype(bool).astype(int)
    df["inspection_type"] = np.select(
        [df.is_standard & ~df.is_complaint, ~df.is_standard & df.is_complaint, df.is_standard & df.is_complaint],
        ["standard only", "complaint only", "both"], default="other")
    return df.reset_index(drop=True)


def design(df, drop_len=False):
    """Fixed-effect design matrix X (with intercept) and column names."""
    parts = {"intercept": np.ones(len(df))}
    counts = df["tag"].astype(str).value_counts()
    tags = [counts.index[0]] + sorted(t for t in counts.index[1:])   # reference = most common F-tag
    for t in tags[1:]:                                   # constant on the test set: nothing added
        parts[f"tag_{t}"] = (df["tag"].astype(str) == t).astype(float).to_numpy()
    parts["type_complaint_only"] = (df.inspection_type == "complaint only").astype(float).to_numpy()
    parts["type_both"] = (df.inspection_type == "both").astype(float).to_numpy()
    if not drop_len:
        ll = np.log(df["len"].to_numpy(float))
        parts["log_length_z"] = (ll - ll.mean()) / ll.std()
    if df.attrs.get("year_cat"):                         # robustness: year as categories (first year = reference)
        yrs = sorted(df["year"].unique())
        for y in yrs[1:]:
            parts[f"year_{int(y)}"] = (df["year"] == y).astype(float).to_numpy()
    else:
        parts["year_centred"] = (df["year"] - df["year"].mean()).to_numpy(float)
    names = list(parts)
    return np.column_stack([parts[n] for n in names]), names


# ----------------------------------------------------------------------------- model
def _state_index(df):
    states = np.array(sorted(df.state.unique()))
    idx = pd.Categorical(df.state, categories=states).codes
    return states, idx


def loglik_by_state(params, X, y, idx, n_states):
    """Marginal log-likelihood of each state: integral over the state effect u ~ N(0, sigma^2)."""
    beta, log_sigma = params[:-1], params[-1]
    sigma = np.exp(log_sigma)
    eta = X @ beta                                       # (n,)
    z = eta[:, None] + sigma * NODES[None, :]            # (n, K)
    ll = -np.logaddexp(0, -z) * y[:, None] - np.logaddexp(0, z) * (1 - y)[:, None]
    state_ll = np.zeros((n_states, len(NODES)))
    np.add.at(state_ll, idx, ll)
    return logsumexp(state_ll + np.log(WEIGHTS)[None, :], axis=1), state_ll


def fit(X, y, idx, n_states, start=None):
    def neg(params):
        return -loglik_by_state(params, X, y, idx, n_states)[0].sum()
    # start from the plain logistic fit
    import statsmodels.api as sm
    glm = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    start0 = np.append(glm.params, np.log(0.5)) if start is None else np.asarray(start, float)   # warm start for audit draws
    res = optimize.minimize(neg, start0, method="BFGS", options={"gtol": 1e-4, "maxiter": 1000})
    res = optimize.minimize(neg, res.x, method="Nelder-Mead",
                            options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 4000, "adaptive": True})
    res = optimize.minimize(neg, res.x, method="BFGS", options={"gtol": 1e-3, "maxiter": 1000})
    ll_glm = glm.llf                                     # likelihood of the model without a state effect
    ll_mixed = -res.fun
    # standard errors from a numerical Hessian (central differences)
    from statsmodels.tools.numdiff import approx_hess
    H = approx_hess(res.x, neg)
    # A very rare F-tag that is always (or never) harm is perfectly predicted: its coefficient runs off
    # (|estimate| > 10) and its Hessian row breaks the inversion. Such terms are left out of the
    # inversion (their SE is NaN), so the SE of log(SD) and of the other terms stay valid.
    keep = np.abs(res.x) < 10
    se = np.full(len(res.x), np.nan)
    se[keep] = np.sqrt(np.diag(np.linalg.inv(H[np.ix_(keep, keep)])))
    grad_ok = np.abs(optimize.approx_fprime(res.x, neg, 1e-6)).max() < 0.05
    res.success = bool(grad_ok)
    if start is not None and not res.success:                # warm start did not settle: try the plain start, keep the better fit
        alt = fit(X, y, idx, n_states)
        if alt[4] or alt[2] > ll_mixed:
            return alt
    return res.x, se, ll_mixed, ll_glm, res.success


def state_posterior(params, X, y, idx, n_states, grid):
    """Posterior of each state effect u on a grid (given the fitted coefficients)."""
    beta, sigma = params[:-1], np.exp(params[-1])
    eta = X @ beta
    z = eta[:, None] + grid[None, :]
    ll = -np.logaddexp(0, -z) * y[:, None] - np.logaddexp(0, z) * (1 - y)[:, None]
    state_ll = np.zeros((n_states, len(grid)))
    np.add.at(state_ll, idx, ll)
    logpost = state_ll + stats.norm.logpdf(grid, 0, sigma)[None, :]
    logpost -= logsumexp(logpost, axis=1, keepdims=True)
    return np.exp(logpost)                               # (states, grid), rows sum to 1


def summarise_states(params, X, y, idx, states, n_by_state):
    sigma = np.exp(params[-1])
    eta = X @ params[:-1]
    grid = np.linspace(-6 * sigma, 6 * sigma, 1201)
    post = state_posterior(params, X, y, idx, len(states), grid)
    base = expit(eta).mean()                             # average state: no state effect
    # average share over all reports as a function of u (population-averaged)
    share_u = np.array([expit(eta + u).mean() for u in grid])
    pp_u = (share_u - base) * 100                        # percentage points vs average state
    cdf = np.cumsum(post, axis=1)

    def q(p):
        return np.array([grid[min(np.searchsorted(c, p), len(grid) - 1)] for c in cdf])

    u_mean = post @ grid
    lo_u, hi_u = q(0.025), q(0.975)
    f = lambda u: np.interp(u, grid, pp_u)
    f_share = lambda u: np.interp(u, grid, share_u)
    out = pd.DataFrame({
        "state": states,
        "state_effect_logit": u_mean,
        # lenient = positive: the negative of the state effect
        "leniency_score": -f(u_mean),
        "leniency_ci_low": -f(hi_u),
        "leniency_ci_high": -f(lo_u),
        "model_share": f_share(u_mean),
        "model_ci_low": f_share(lo_u),
        "model_ci_high": f_share(hi_u),
    })
    return out


# ----------------------------------------------------------------------------- stats
def wilson(k, n, level=0.95):
    z = stats.norm.ppf(0.5 + level / 2)
    p = k / n
    c = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return c - h, c + h


LAST_PARAMS = None                                       # fitted parameters of the last run(), used as warm start for audit draws


def run(df, label, drop_len=False, save=True, quiet=False, warm=None):
    global LAST_PARAMS
    X, names = design(df, drop_len)
    y = df["harm"].to_numpy(float)
    states, idx = _state_index(df)
    params, se, ll_m, ll_g, ok = fit(X, y, idx, len(states), start=warm)
    LAST_PARAMS = params.copy()
    sigma = float(np.exp(params[-1]))
    lr = max(0.0, 2 * (ll_m - ll_g))
    p_lr = 0.5 * stats.chi2.sf(lr, 1)                    # boundary test: half chi-square(1)
    icc = sigma**2 / (sigma**2 + np.pi**2 / 3)
    mor = float(np.exp(np.sqrt(2 * sigma**2) * stats.norm.ppf(0.75)))
    st = summarise_states(params, X, y, idx, states, None)
    # 95% interval of the state SD from the model's own standard error of log(SD) (no bootstrap)
    se_log_sd = float(se[-1])
    sd_lo, sd_hi = np.exp(params[-1] - 1.96 * se_log_sd), np.exp(params[-1] + 1.96 * se_log_sd)
    mor_f = lambda sd: float(np.exp(np.sqrt(2 * sd**2) * stats.norm.ppf(0.75)))

    n = df.groupby("state").size().reindex(states).to_numpy()
    k = df.groupby("state")["harm"].sum().reindex(states).to_numpy()
    lo, hi = wilson(k, n)
    st["n"] = n
    st["harm_share"] = k / n
    st["ci_low"], st["ci_high"] = lo, hi
    big = st.n >= MIN_CASES
    st["leniency_third"] = pd.qcut(st.leniency_score.rank(method="first"), 3,
                                   labels=["strict", "middle", "lenient"]).astype(str)
    # strict = lowest leniency scores
    st["leniency_third_30plus"] = None                   # thirds among states with >= MIN_CASES cases only
    st.loc[big, "leniency_third_30plus"] = pd.qcut(st.loc[big, "leniency_score"].rank(method="first"), 3,
                                                   labels=["strict", "middle", "lenient"]).astype(str)
    coef = pd.DataFrame({"term": names + ["log_sigma_state"], "estimate": params, "std_error": se})
    coef["odds_ratio"] = np.exp(coef.estimate)
    summary = {
        "label": label, "n_reports": len(df), "n_states": len(states), "converged": ok,
        "sigma_state_logit": sigma, "log_sigma_se": se_log_sd, "sigma_ci_low": sd_lo, "sigma_ci_high": sd_hi,
        "icc_latent": icc, "median_odds_ratio": mor, "mor_ci_low": mor_f(sd_lo), "mor_ci_high": mor_f(sd_hi),
        "lr_chi2": lr, "lr_p_value": p_lr, "loglik_mixed": ll_m, "loglik_no_state": ll_g,
        "headline_states": int(big.sum()),
        "model_share_min": st.loc[big, "model_share"].min(), "model_share_max": st.loc[big, "model_share"].max(),
        "model_share_p10": st.loc[big, "model_share"].quantile(0.10),
        "model_share_p90": st.loc[big, "model_share"].quantile(0.90),
    }
    if not quiet:
        print(f"\n=== {label}: {len(df):,} reports, {len(states)} states, converged = {ok}")
        print(coef.round(3).to_string(index=False))
        print(f"State SD (logit) = {sigma:.3f} (95% CI {sd_lo:.3f} to {sd_hi:.3f}) | ICC (latent) = {icc:.3f} | "
              f"median odds ratio = {mor:.2f} (95% CI {mor_f(sd_lo):.2f} to {mor_f(sd_hi):.2f})")
        print(f"Likelihood ratio test of the state effect: chi2 = {lr:.1f}, p = {p_lr:.2g}")
        print(f"Model-based harm share, states with n >= {MIN_CASES} ({int(big.sum())} states): "
              f"{summary['model_share_min']:.0%} to {summary['model_share_max']:.0%} "
              f"(10th to 90th percentile {summary['model_share_p10']:.0%} to {summary['model_share_p90']:.0%})")
    # leniency per report: predicted P(harm) without the state effect minus the outcome
    p0 = expit(X @ params[:-1])
    rep = df[["ccn", "eventid", "tag"]].copy()
    rep["leniency_score"] = p0 - y
    return st, rep, coef, summary


# ----------------------------------------------------------------------------- figure
def make_figure(st, which, path):
    d = st.sort_values("leniency_score").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 11))
    ink, muted, blue, grey = "#1f2933", "#6b7280", "#2563eb", "#9ca3af"
    for i, r in d.iterrows():
        big = r.n >= MIN_CASES
        c = blue if big else grey
        ax.plot([r.leniency_ci_low, r.leniency_ci_high], [i, i], color=c, lw=1.6, solid_capstyle="round", zorder=2)
        ax.plot(r.leniency_score, i, "o", ms=6, color=c, mec="white", mew=1, zorder=3)
    ax.axvline(0, color=muted, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels([f"{s} ({n})" for s, n in zip(d.state, d.n)], fontsize=8, color=ink)
    ax.set_xlabel("Leniency score: percentage points vs the average state\n"
                  "← stricter (more harm grades)        milder (fewer harm grades) →", color=ink, fontsize=9)
    harm_label = ("hospital stay caused by a care failure, no fracture" if "G2" in which
                  else "fracture caused by a care failure" if which.startswith("full") else "fall with fracture")
    ax.set_title(f"How differently states grade the same harm\n({harm_label}), strict to lenient",
                 loc="left", fontsize=12, color=ink)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(grey)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=muted)
    ax.grid(axis="x", color="#e5e7eb", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylim(len(d) - 0.2, -0.8)                      # strictest state at the top
    ax.text(0.99, 0.995, f"Blue: states with at least {MIN_CASES} cases. Grey: fewer cases, pulled toward 0\n"
            "by the model (n in brackets). Bars: 95% interval. Data: " + ("test set" if which == "test" else "full sample"),
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=muted,
            bbox=dict(fc="white", ec="none", pad=3))
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ----------------------------------------------------------------------------- audit simulation (package 3)
def _audit_draw(args):
    """One draw: flagged citations with up=True are set to harm = 1 (graded G after review), then the G1 model is refitted."""
    d, df, up, base_scores, warm = args
    d2 = df.copy()
    d2["harm"] = np.where(up, 1, d2["harm"]).astype(int)
    d2.attrs["year_cat"] = df.attrs.get("year_cat", False)
    st, _, _, summ = run(d2, f"audit draw {d}", save=False, quiet=True, warm=warm)
    st = st.set_index("state")
    both = base_scores.index.intersection(st.index)
    big = [s_ for s_ in both if base_scores.loc[s_, "n"] >= MIN_CASES]
    rho_all = stats.spearmanr(base_scores.loc[both, "leniency_score"], st.loc[both, "leniency_score"])[0]
    rho_big = stats.spearmanr(base_scores.loc[big, "leniency_score"], st.loc[big, "leniency_score"])[0]
    row = {"draw": d, "n_upgraded": int(up.sum()), "n_harm_after": int(d2["harm"].sum()),
           "state_sd": summ["sigma_state_logit"], "mor": summ["median_odds_ratio"],
           "range_low": summ["model_share_min"], "range_high": summ["model_share_max"],
           "p10": summ["model_share_p10"], "p90": summ["model_share_p90"],
           "n_states_30plus": summ["headline_states"], "converged": summ["converged"],
           "spearman_rank_vs_today_all": rho_all, "spearman_rank_vs_today_30plus": rho_big}
    return row, st["leniency_score"]


def run_audit(args):
    """Package 3: how much of the state spread would the audit remove? G1 model refitted on upgraded grades."""
    if args.data != "full":
        sys.exit("--audit-file needs --data full")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data("full", "G1", args.no_unclear, args.rule_selected)
    df.attrs["year_cat"] = args.year_cat
    flags = pd.read_parquet(args.audit_file)
    for c in ("ccn", "eventid", "tag"):
        flags[c] = flags[c].astype(str)
    keys = ["ccn", "eventid", "tag"]
    df[keys] = df[keys].astype(str)
    flags = flags.drop_duplicates(keys)
    m = df[keys].merge(flags[keys + [c for c in flags.columns if c.startswith("up_") and c != "up_min"]], on=keys, how="left")
    is_flagged = m["up_001"].notna().to_numpy()
    print(f"G1 reports in the model: {len(df):,}; flagged in the audit file: {int(is_flagged.sum()):,}")
    draw_cols = sorted(c for c in flags.columns if c.startswith("up_") and c != "up_min")[:args.draws]
    if args.audit_p is not None:                           # sensitivity: new draws with another hit rate p
        rng = np.random.default_rng(args.seed)
        ups = [(is_flagged & (rng.random(len(df)) < args.audit_p)) for _ in draw_cols]
        tagp = f"_p{int(round(args.audit_p * 100)):03d}"
    else:
        ups = [(m[c] == True).to_numpy() for c in draw_cols]
        tagp = ""
    st0, _, _, summ0 = run(df, "today (no upgrades)", save=False, quiet=True)
    base = st0.set_index("state")[["n", "leniency_score"]]
    warm = LAST_PARAMS.copy()                              # the fit of today's data is the starting point of every draw
    rows = [{"draw": "today", "n_upgraded": 0, "n_harm_after": int(df["harm"].sum()),
             "state_sd": summ0["sigma_state_logit"], "mor": summ0["median_odds_ratio"],
             "range_low": summ0["model_share_min"], "range_high": summ0["model_share_max"],
             "p10": summ0["model_share_p10"], "p90": summ0["model_share_p90"],
             "n_states_30plus": summ0["headline_states"], "converged": summ0["converged"],
             "spearman_rank_vs_today_all": 1.0, "spearman_rank_vs_today_30plus": 1.0}]
    print(f"Today: state SD {summ0['sigma_state_logit']:.3f}, MOR {summ0['median_odds_ratio']:.2f}, "
          f"range {summ0['model_share_min']:.0%} to {summ0['model_share_max']:.0%}")
    scores = {}
    jobs = [(c.replace("up_", ""), df, u, base, warm) for c, u in zip(draw_cols, ups)]
    done = 0
    print(f"Fitting {len(jobs)} draws ({args.workers} at a time). Each fit takes a few minutes; one line is printed per finished draw.",
          flush=True)
    ex = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    results = ex.map(_audit_draw, jobs) if ex else map(_audit_draw, jobs)
    for row, sc in results:
        rows.append(row); scores[row["draw"]] = sc; done += 1
        print(f"  draw {done}/{len(jobs)} done: state SD {row['state_sd']:.3f}, range {row['range_low']:.0%} to {row['range_high']:.0%}",
              flush=True)
        pd.DataFrame(rows).to_csv(OUT_DIR / f"spread_audit{tagp}_partial.csv", index=False)   # safe to stop early
    if ex:
        ex.shutdown()
    res = pd.DataFrame(rows)
    dr_all = res[res.draw != "today"].drop(columns=["draw"]).astype(float)
    dr = dr_all[dr_all["converged"] == 1]                  # draws whose fit did not converge are left out of the summary
    n_bad = len(dr_all) - len(dr)
    if len(dr) == 0:
        dr = dr_all
    if n_bad:
        print(f"WARNING: {n_bad} of {len(dr_all)} draws did not converge and are left out of the summary (see column converged).")
    summary = pd.DataFrame({"draw": ["summary_mean", "summary_ci_low_2.5", "summary_ci_high_97.5"],
                            **{c: [dr[c].mean(), dr[c].quantile(0.025), dr[c].quantile(0.975)] for c in dr.columns}})
    pd.concat([res, summary], ignore_index=True).to_csv(OUT_DIR / f"spread_audit{tagp}.csv", index=False)
    sc = pd.DataFrame(scores)
    out = base.rename(columns={"leniency_score": "leniency_today"}).copy()
    out["leniency_audit_mean"] = sc.mean(axis=1)
    out["rank_today"] = out["leniency_today"].rank()
    out["rank_audit_mean"] = out["leniency_audit_mean"].rank()
    out.reset_index().sort_values("leniency_today").to_csv(OUT_DIR / f"state_leniency_audit{tagp}.csv", index=False)
    print(f"\n=== Audit simulation ({len(draw_cols)} draws{'' if args.audit_p is None else f', p = {args.audit_p}'}) ===")
    print(f"Draws used: {len(dr)} of {len(dr_all)}; largest state SD among them {dr['state_sd'].max():.3f}")
    print(f"State SD: today {summ0['sigma_state_logit']:.3f} -> audit {dr['state_sd'].mean():.3f} "
          f"(95% across draws {dr['state_sd'].quantile(0.025):.3f} to {dr['state_sd'].quantile(0.975):.3f})")
    print(f"MOR: today {summ0['median_odds_ratio']:.2f} -> audit {dr['mor'].mean():.2f}")
    print(f"Range (30+ states): today {summ0['model_share_min']:.0%} to {summ0['model_share_max']:.0%} -> audit "
          f"{dr['range_low'].mean():.0%} to {dr['range_high'].mean():.0%}")
    print(f"Rank agreement with today (Spearman, 30+ states): {dr['spearman_rank_vs_today_30plus'].mean():.2f}")
    print(f"\nFiles in {OUT_DIR}: spread_audit{tagp}.csv, state_leniency_audit{tagp}.csv")


# ----------------------------------------------------------------------------- P1: before vs after
def read_states(path, third=None):
    """States for --states-file (None = all states). Optional filter on the column 'third'."""
    if not path:
        return None
    t = pd.read_csv(path)
    if "state" not in t.columns:
        sys.exit("--states-file needs a column called 'state'")
    if third:
        if "third" not in t.columns:
            sys.exit("--third needs a column called 'third' in the states file")
        t = t[t["third"].astype(str) == third]
    st = sorted(t["state"].astype(str).str.strip().unique())
    if not st:
        sys.exit("No states left after reading the states file")
    return st


def subset_tag(args):
    tag = ""
    if args.window:
        lo = "" if args.window[0] == "1900-01-01" else "from" + args.window[0].replace("-", "")
        hi = "" if args.window[1] == "2999-12-31" else "to" + args.window[1].replace("-", "")
        tag += "_win" + lo + hi
    if getattr(args, "hip_only", False):
        tag += "_hiponly"
    if getattr(args, "no_length", False):
        tag += "_nolength"
    if args.states_file:
        tag += "_" + (args.third if args.third else Path(args.states_file).stem)
    return tag


def period_tag(period, cutoff):
    if not period:
        return ""
    return f"_{period}" + ("" if cutoff == CUTOFF_P1 else f"_cut{cutoff.replace('-', '')}")


def run_periods(args):
    """Fit the same model before and after the cutoff (G1 main, full data) and compare the state spread."""
    if args.data != "full":
        sys.exit("--period needs --data full")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = {}
    for per in ("before", "after"):
        tag = f"{args.data}_{args.group}{period_tag(per, args.cutoff)}{subset_tag(args)}"
        df = load_data(args.data, args.group, args.no_unclear, args.rule_selected, per, args.cutoff, args.window, args.states)
        df.attrs["year_cat"] = args.year_cat
        st, rep, coef, summary = run(df, f"model ({tag})")
        st[["state", "n", "harm_share", "leniency_score", "leniency_ci_low", "leniency_ci_high",
            "model_share"]].sort_values("leniency_score").to_csv(OUT_DIR / f"state_table_{tag}.csv", index=False)
        coef.to_csv(OUT_DIR / f"model_coefficients_{tag}.csv", index=False)
        pd.Series(summary).to_csv(OUT_DIR / f"model_summary_{tag}.csv", header=["value"])
        make_figure(st, tag, OUT_DIR / f"ranked_states_{tag}.png")
        rows[per] = summary
    b, a = rows["before"], rows["after"]
    diff = np.log(a["sigma_state_logit"]) - np.log(b["sigma_state_logit"])
    se = np.hypot(a["log_sigma_se"], b["log_sigma_se"])     # conservative: same states and homes in both periods
    z = diff / se
    p = 2 * stats.norm.sf(abs(z))
    comp = pd.DataFrame({
        "measure": ["n_reports", "n_states", "state_sd_logit", "sd_ci_low", "sd_ci_high",
                    "median_odds_ratio", "mor_ci_low", "mor_ci_high"],
        "before": [b["n_reports"], b["n_states"], b["sigma_state_logit"], b["sigma_ci_low"], b["sigma_ci_high"],
                   b["median_odds_ratio"], b["mor_ci_low"], b["mor_ci_high"]],
        "after": [a["n_reports"], a["n_states"], a["sigma_state_logit"], a["sigma_ci_low"], a["sigma_ci_high"],
                  a["median_odds_ratio"], a["mor_ci_low"], a["mor_ci_high"]]})
    test = pd.DataFrame({"cutoff": [args.cutoff], "log_sd_after_minus_before": [diff],
                         "ci_low": [diff - 1.96 * se], "ci_high": [diff + 1.96 * se], "se": [se], "z": [z], "p_value": [p],
                         "sd_ratio_after_vs_before": [np.exp(diff)]})
    suffix = ("" if args.cutoff == CUTOFF_P1 else f"_cut{args.cutoff.replace('-', '')}") + subset_tag(args)
    comp.to_csv(OUT_DIR / f"period_comparison_{args.group}{suffix}.csv", index=False)
    test.to_csv(OUT_DIR / f"period_test_{args.group}{suffix}.csv", index=False)
    print(f"\n=== P1 before vs after {args.cutoff} ({args.group}) ===")
    print(comp.round(3).to_string(index=False))
    print(f"\nDifference in log(state SD), after minus before: {diff:.3f} (95% CI {diff - 1.96 * se:.3f} to "
          f"{diff + 1.96 * se:.3f}), z = {z:.2f}, p = {p:.3f}; SD ratio after/before = {np.exp(diff):.2f}")
    print("Note: the same states and homes appear in both periods, so this test is conservative.")
    print(f"\nTables and figures are in {OUT_DIR}. Copy them to Teams: 06 Workstreams/WS2 results.")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["test", "full"], default="test")
    ap.add_argument("--group", choices=["G1", "G2"], default="G1",
                    help="same-harm group on the full data (G1 primary, G2 secondary)")
    ap.add_argument("--no-unclear", action="store_true",
                    help="robustness: drop reports with 'unclear' in the fact columns (full data)")
    ap.add_argument("--rule-selected", action="store_true",
                    help="robustness: only reports kept by the selection rule (selected_by_rule True)")
    ap.add_argument("--hip-only", action="store_true", help="check: only citations whose injury is on the hip")
    ap.add_argument("--no-length", action="store_true", help="check: model without log(report length)")
    ap.add_argument("--year-cat", action="store_true",
                    help="robustness: year as categories instead of one linear term")
    ap.add_argument("--period", choices=["before", "after", "both"],
                    help="P1 (WS4): fit the model on inspections before / after the cutoff date (both = fit both and compare)")
    ap.add_argument("--cutoff", default=CUTOFF_P1,
                    help=f"cutoff date for --period (default {CUTOFF_P1}, the CMS guidance; use 2024-04-28 for the placebo check)")
    ap.add_argument("--window-start", help="check: only inspections on or after this date (full data), e.g. 2024-04-28; can be used alone")
    ap.add_argument("--window-end", help="check: only inspections on or before this date (full data), e.g. 2026-04-27; can be used alone")
    ap.add_argument("--states-file", help="CSV with a column 'state' (two-letter codes): fit the model on these states only")
    ap.add_argument("--third", help="with --states-file: keep only rows where the column 'third' equals this value (e.g. often)")
    ap.add_argument("--audit-file", help="package 3: audit_flags.parquet from WS1; refits the G1 model on the upgraded grades (full data)")
    ap.add_argument("--draws", type=int, default=50, help="with --audit-file: number of draws (up_001, up_002, ...), default 50")
    ap.add_argument("--audit-p", type=float, default=None, help="with --audit-file: new random draws with this hit rate p (sensitivity), instead of the up_ columns")
    ap.add_argument("--workers", type=int, default=3, help="with --audit-file: how many fits to run in parallel (default 3)")
    ap.add_argument("--seed", type=int, default=1, help="random seed for --audit-p")
    args = ap.parse_args()
    # either end may be left out (open-ended window)
    args.window = ((args.window_start or "1900-01-01", args.window_end or "2999-12-31")
                   if (args.window_start or args.window_end) else None)
    args.states = read_states(args.states_file, args.third)
    if args.audit_file:
        return run_audit(args)
    if args.period == "both":
        return run_periods(args)
    # The hand-over files are written only by the main run (G1, all reports).
    extra = args.no_unclear or args.rule_selected or args.year_cat or bool(args.period) or bool(args.window) or bool(args.states) or args.hip_only or args.no_length
    main_run = args.data == "test" or (args.group == "G1" and not extra)
    tag = args.data if main_run else (f"{args.data}_{args.group}" + ("_nounclear" if args.no_unclear else "")
                                      + ("_ruleselected" if args.rule_selected else "") + ("_yearcat" if args.year_cat else "")
                                      + period_tag(args.period, args.cutoff) + subset_tag(args))
    df = load_data(args.data, args.group, args.no_unclear, args.rule_selected, args.period, args.cutoff,
                   args.window, args.states, args.hip_only)
    df.attrs["year_cat"] = args.year_cat
    st, rep, coef, summary = run(df, f"model ({tag})", drop_len=args.no_length)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["state", "n", "harm_share", "ci_low", "ci_high", "leniency_score", "leniency_ci_low",
            "leniency_ci_high", "leniency_third"]
    if args.data == "full":
        cols.append("leniency_third_30plus")
    cols += ["model_share", "model_ci_low", "model_ci_high"]
    st_out = st[cols].sort_values("leniency_score").reset_index(drop=True)
    st_out.to_csv(OUT_DIR / f"state_table_{tag}.csv", index=False)
    coef.to_csv(OUT_DIR / f"model_coefficients_{tag}.csv", index=False)
    pd.Series(summary).to_csv(OUT_DIR / f"model_summary_{tag}.csv", header=["value"])
    make_figure(st, tag, OUT_DIR / f"ranked_states_{tag}.png")

    if main_run:
        save_handover(st_out, f"leniency_state_{args.data}")
        save_handover(rep, f"leniency_report_{args.data}")
    else:
        print("\nRobustness / secondary run: no hand-over files written.")
    print(f"\nFigure and tables are in {OUT_DIR}. Copy them to Teams: 06 Workstreams/WS2 results.")
    print("Sign convention: leniency_score positive = LENIENT (milder than the average state).")


if __name__ == "__main__":
    main()
