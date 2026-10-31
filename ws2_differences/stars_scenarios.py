"""7a + 7b: rebuild today's health-inspection stars from the published survey scores (7a) and show how they would change if the
audit upgraded the flagged lenient citations (7b). No model fits, runs in about a minute.
Run from the repo root: python ws2_differences/stars_scenarios.py [--audit-file FILE] [--draws 200]

Method (CMS Technical Users' Guide):
  weighted survey score = 0.75 * cycle-1 score + 0.25 * cycle-2/3 score (checked: exact in 100% of facilities)
  stars within each state by weighted score: best 10% = 5, next 23.3% = 4, next 23.3% = 3, next 23.3% = 2, last 20% = 1
  homes with an abuse icon are capped at 2 health stars (CMS guide, Sept 2026)
Audit: a flagged citation D / E / F becomes G / H / I (same scope, now actual harm): +16 / +27 / +29 points, times the weight of its
survey: standard survey of cycle 1 = 3/4, of cycle 2 = 1/4, older = 0; complaint and other surveys by age at 1 Aug 2026:
up to 12 months = 3/4, 13 to 36 months = 1/4, older = 0. Revisit points are not changed.
Source: CMS, Design for Care Compare Nursing Home Five-Star Quality Rating System: Technical Users' Guide (September 2026)."""
import argparse
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load, HANDOVER, WORK_DIR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--audit-file", default=str(HANDOVER / "audit_flags.parquet"))
ap.add_argument("--draws", type=int, default=200)
ap.add_argument("--audit-p", type=float, default=None, help="sensitivity: new random draws with this hit rate instead of the file draws")
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()

DELTA = {"D": 20 - 4, "E": 35 - 8, "F": 45 - 16}          # D->G, E->H, F->I
OUT = Path(WORK_DIR) / "ws2_results"
OUT.mkdir(parents=True, exist_ok=True)
log = []
def say(s=""):
    log.append(str(s)); print(s)

# --- facilities
SNAPSHOT = pd.Timestamp("2026-08-01")                       # date of the provider file (prov_processing_date)
fcols = ["ccn", "prov_state", "prov_health_inspection_rating", "prov_overall_rating", "prov_staffing_rating", "prov_qm_rating",
         "prov_total_weighted_health_survey_score", "prov_rating_cycle_1_standard_survey_health_date",
         "prov_rating_cycle_2_standard_health_survey_date", "prov_abuse_icon"]
f = load("facilities", columns=fcols).reset_index(drop=True)
f["ccn"] = f["ccn"].astype(str)
for c in ["prov_health_inspection_rating", "prov_overall_rating", "prov_staffing_rating", "prov_qm_rating",
          "prov_total_weighted_health_survey_score"]:
    f[c] = pd.to_numeric(f[c], errors="coerce").astype("float64")
f["d1"] = pd.to_datetime(f["prov_rating_cycle_1_standard_survey_health_date"], errors="coerce")
f["d2"] = pd.to_datetime(f["prov_rating_cycle_2_standard_health_survey_date"], errors="coerce")
state = f["prov_state"].to_numpy()
abuse = (f["prov_abuse_icon"] == "Y").to_numpy()
score0 = f["prov_total_weighted_health_survey_score"].to_numpy()
rated = ~np.isnan(score0)

def stars_from_score(score, cap_abuse=True):
    """Stars 1-5 within each state (national distribution for states with fewer than 5 rated facilities); NaN if no score."""
    s = pd.Series(score)
    ok = s.notna()
    n_state = pd.Series(state)[ok].map(pd.Series(state)[ok].value_counts())
    rk_state = s[ok].groupby(pd.Series(state)[ok]).rank(method="min")
    pct = (rk_state - 1) / n_state
    small = n_state < 5
    if small.any():
        pct[small] = ((s[ok].rank(method="min") - 1) / ok.sum())[small]
    out = np.full(len(s), np.nan)
    out[ok.to_numpy()] = np.select([pct < .10, pct < .10 + 7 / 30, pct < .10 + 14 / 30, pct < .80], [5, 4, 3, 2], 1)
    if cap_abuse:                                        # abuse icon: health inspection rating capped at 2 stars
        out = np.where(abuse & ~np.isnan(out), np.minimum(out, 2), out)
    return out

def overall_from_health(h, staff, qm):
    adj = np.where(staff == 5, 1, 0) - np.where(staff == 1, 1, 0)
    adj = adj + np.where(qm == 5, 1, 0) - np.where(qm == 1, 1, 0)
    adj = np.where(h == 1, np.minimum(adj, 1), adj)
    return np.clip(h + adj, 1, 5)

# --- 7a: today
today = stars_from_score(score0)
pub = f["prov_health_inspection_rating"].to_numpy()
both = ~np.isnan(today) & ~np.isnan(pub)
say(f"7a) health stars rebuilt from the published weighted score: exact {np.mean(today[both] == pub[both]):.1%}, "
    f"within one star {np.mean(np.abs(today[both] - pub[both]) <= 1):.1%} (n = {both.sum()})")
ov_pub = f["prov_overall_rating"].to_numpy()
ov_today = overall_from_health(pub, f["prov_staffing_rating"].to_numpy(), f["prov_qm_rating"].to_numpy())
okv = ~np.isnan(ov_pub) & ~np.isnan(ov_today)
say(f"    overall stars rebuilt from published health / staffing / QM stars: exact {np.mean(ov_today[okv] == ov_pub[okv]):.1%} (n = {okv.sum()})")
for k, g in f.groupby(f["prov_abuse_icon"].fillna("NA")):
    idx = g.index.to_numpy()
    mk = okv[idx]
    if mk.sum():
        say(f"      abuse icon = {k}: exact {np.mean(ov_today[idx][mk] == ov_pub[idx][mk]):.1%} (n = {mk.sum()})")
say()

# --- 7b: audit
flags = pd.read_parquet(args.audit_file)
for c in ("ccn", "eventid", "tag"):
    flags[c] = flags[c].astype(str)
draw_cols = sorted(c for c in flags.columns if c.startswith("up_") and c != "up_min")[:args.draws]
cit = load("citations", columns=["ccn", "eventid", "tag", "sev", "inspection_date", "is_standard"])
for c in ("ccn", "eventid", "tag"):
    cit[c] = cit[c].astype(str)
cit = cit.drop_duplicates(["ccn", "eventid", "tag"])
m = flags[["ccn", "eventid", "tag", "up_min"] + draw_cols].merge(cit, on=["ccn", "eventid", "tag"], how="left")
m = m.merge(f[["ccn", "d1", "d2"]].assign(fi=np.arange(len(f))), on="ccn", how="left")
say(f"7b) flagged citations: {len(flags)}; found in citations: {m['sev'].notna().sum()}; found in facilities: {m['fi'].notna().sum()}")
m = m[m["sev"].isin(DELTA) & m["fi"].notna() & m["inspection_date"].notna() & m["d1"].notna()].copy()
std = m["is_standard"].astype(bool).to_numpy()
age = (SNAPSHOT - m["inspection_date"]).dt.days.to_numpy()
w_std = np.where(m["inspection_date"] >= m["d1"], 0.75, np.where(m["d2"].notna() & (m["inspection_date"] >= m["d2"]), 0.25, 0.0))
w_oth = np.where(age <= 365, 0.75, np.where(age <= 1095, 0.25, 0.0))
w = np.where(std, w_std, w_oth)
contrib = w * m["sev"].map(DELTA).to_numpy()
say(f"    used: {len(m)} citations; severity letters: {m['sev'].value_counts().to_dict()}; "
    f"weight 3/4: {np.mean(w == 0.75):.1%}, weight 1/4: {np.mean(w == 0.25):.1%}, weight 0 (no effect): {np.mean(w == 0):.1%}")
fi = m["fi"].astype(int).to_numpy()

def scenario(up):
    d = np.zeros(len(f))
    np.add.at(d, fi, up.astype(float) * contrib)
    return d

U = {c: m[c].fillna(False).astype(bool).to_numpy() for c in draw_cols + ["up_min"]}
tag = ""
if args.audit_p is not None:
    rng = np.random.default_rng(args.seed)
    for c in draw_cols:
        U[c] = rng.random(len(m)) < args.audit_p
    tag = f"_p{int(round(args.audit_p * 100)):03d}"
    say(f"    sensitivity: each flagged citation is upgraded with probability {args.audit_p}")
S = np.full((len(f), len(draw_cols)), np.nan)
O = np.full((len(f), len(draw_cols)), np.nan)
staff = f["prov_staffing_rating"].to_numpy(); qm = f["prov_qm_rating"].to_numpy()
for k, c in enumerate(draw_cols):
    S[:, k] = stars_from_score(score0 + scenario(U[c]))
    O[:, k] = overall_from_health(S[:, k], staff, qm)
s_min = stars_from_score(score0 + scenario(U["up_min"]))

res = pd.DataFrame({"ccn": f["ccn"], "state": f["prov_state"], "stars_today_published": pub, "stars_rebuilt": today,
                    "stars_audit_mean": np.nanmean(S, axis=1), "stars_min": s_min,
                    "p_lose_star": np.nanmean(S < today[:, None], axis=1),
                    "overall_published": ov_pub, "overall_rebuilt": overall_from_health(today, staff, qm), "overall_audit_mean": np.nanmean(O, axis=1)})
res.to_csv(OUT / f"stars_scenarios_full{tag}.csv", index=False)

# summary over draws
rows = []
ov_rebuilt = overall_from_health(today, staff, qm)
for name, arr, base in (("health", S, today), ("overall", O, ov_rebuilt)):
    for star in (5, 4, 3, 2, 1):
        sh = np.nanmean(arr == star, axis=0) * 100 if name == "health" else np.array([np.mean(arr[okv, k] == star) for k in range(arr.shape[1])]) * 100
        b = (np.nanmean(base == star) if name == "health" else np.mean(base[okv] == star)) * 100
        rows.append((name, star, b, sh.mean(), np.percentile(sh, 2.5), np.percentile(sh, 97.5)))
    lose = np.array([np.mean(arr[rated & okv, k] < base[rated & okv]) for k in range(arr.shape[1])]) * 100
    rows.append((name, "lose >= 1 star (% of facilities)", 0, lose.mean(), np.percentile(lose, 2.5), np.percentile(lose, 97.5)))
sm = pd.DataFrame(rows, columns=["rating", "stars", "today_pct", "audit_mean_pct", "ci_low_2.5", "ci_high_97.5"])
sm.to_csv(OUT / f"stars_scenarios_summary{tag}.csv", index=False)
say()
say(sm.round(1).to_string(index=False))
say(f"\nup_min scenario: health stars lost by {np.nanmean(s_min < today):.1%} of facilities")
(OUT / f"stars_scenarios_log{tag}.txt").write_text("\n".join(log), encoding="utf-8")
print(f"\nSaved stars_scenarios_full{tag}.csv, stars_scenarios_summary{tag}.csv, stars_scenarios_log{tag}.txt in", OUT)
