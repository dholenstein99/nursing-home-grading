"""WS3 step 2: Model A (exploratory): which drivers matter for lenient grading?

Analysis plan, section 3: gradient boosting predicting `lenient` from the drivers, five-fold
cross-validation grouped by home (ccn), AUC on unseen data, importance with SHAP values.

Choices the plan leaves open (written in the chat with the team):
  * Model: scikit-learn HistGradientBoostingClassifier. It handles missing values itself, so no
    imputation here (unlike Model B). Settings fixed below, before looking at results;
    other settings are a check in step 9.
  * Folds: StratifiedGroupKFold (5 folds, grouped by ccn, similar lenient share per fold).
  * AUC: computed on the pooled out-of-fold predictions; 95% interval from 2,000 bootstrap
    samples of homes (cluster bootstrap). Fold AUCs are reported as well.
  * SHAP: model refitted on all rows, TreeExplainer, mean |SHAP| (log-odds) per driver.
    Direction: Spearman correlation between a driver's value and its SHAP value
    (positive = higher value goes with a higher chance of a lenient grade).
  * Drivers: all drivers of the plan; governor party joins once WS4's state_table exists.
    State itself is not a feature (Model A asks which characteristics matter, not which state).

Exploratory option --features workload (package 4 "Explain the differences", Oct 2026; not part of
the frozen plan, the default run is unchanged):
  * Adds inspector workload: n_citations (citations in the same inspection) and the month of
    inspection_date (1 to 12, as a number; the trees can split it into seasons).
  * A follow-up (revisit) flag is not added: survey_type has no follow-up category, and a flag
    built from inspection dates would be unreliable because CMS keeps only the three most recent
    standard inspections per home.
  * The base features are cross-validated again on the same folds, so the AUC gain from the two
    new features is reported with a 95% interval (paired cluster bootstrap of homes).
  * Output names get the suffix _workload, e.g. model_a_auc_full_workload.csv.

Run from the repository root:
    python ws3_drivers/02_model_a.py              # test set (default)
    python ws3_drivers/02_model_a.py --data full --features workload   # exploratory, see above
    python ws3_drivers/02_model_a.py --data full  # analysis_sample.parquet, group G1
    python ws3_drivers/02_model_a.py --data full --settings deeper     # check: other settings
    Further options: --group G2, --check no_unclear | rule_only | no_staffing

Output (Teams 06 Workstreams/WS3_Drivers/WS3 results):
    model_a_auc_<data>.csv, model_a_shap_<data>.csv, model_a_drivers_<data>.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from ws3_common import (LABELS, add_governor_party, add_run_args, build_drivers, load_data,
                        results_dir, run_tag)

SEED = 42
N_BOOT = 2000
SETTINGS = {   # "default" is the main run; the others are the "other model settings" check (step 9)
    "default": dict(learning_rate=0.05, max_iter=300, max_depth=3, min_samples_leaf=20,
                    l2_regularization=1.0),
    "deeper": dict(learning_rate=0.03, max_iter=600, max_depth=5, min_samples_leaf=10,
                   l2_regularization=1.0),
    "shallower": dict(learning_rate=0.1, max_iter=150, max_depth=2, min_samples_leaf=40,
                      l2_regularization=1.0),
}
PARAMS = dict(SETTINGS["default"], early_stopping=False, random_state=SEED)
FEATURES = ["black_10pp", "hispanic_10pp", "women_10pp", "avg_age", "dual_10pp", "dementia_10pp",
            "owner_non_profit", "owner_government", "chain", "beds_100", "staffing_hprd",
            "turnover_10pp", "type_complaint_only", "type_both", "year"]
WORKLOAD = ["n_citations", "inspection_month"]   # --features workload (exploratory)
BLUE = "#2a78d6"


def cross_validate(X, y, groups):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y))
    fold_auc = []
    for train, test in cv.split(X, y, groups):
        m = HistGradientBoostingClassifier(**PARAMS).fit(X.iloc[train], y[train])
        oof[test] = m.predict_proba(X.iloc[test])[:, 1]
        fold_auc.append(roc_auc_score(y[test], oof[test]))
    return oof, fold_auc


def cluster_bootstrap_auc(y, p, groups):
    rng = np.random.default_rng(SEED)
    homes = pd.Series(np.arange(len(y))).groupby(groups).apply(np.array)
    ids = homes.index.to_numpy()
    aucs = []
    for _ in range(N_BOOT):
        pick = rng.choice(ids, size=len(ids), replace=True)
        idx = np.concatenate(homes.loc[pick].to_numpy())
        if y[idx].min() == y[idx].max():
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def cluster_bootstrap_auc_gain(y, p_new, p_base, groups):
    """95% interval of AUC(p_new) - AUC(p_base), same resampled homes for both (paired)."""
    rng = np.random.default_rng(SEED)
    homes = pd.Series(np.arange(len(y))).groupby(groups).apply(np.array)
    ids = homes.index.to_numpy()
    gains = []
    for _ in range(N_BOOT):
        pick = rng.choice(ids, size=len(ids), replace=True)
        idx = np.concatenate(homes.loc[pick].to_numpy())
        if y[idx].min() == y[idx].max():
            continue
        gains.append(roc_auc_score(y[idx], p_new[idx]) - roc_auc_score(y[idx], p_base[idx]))
    return np.percentile(gains, [2.5, 97.5])


def plot_importance(imp, auc_text, path):
    imp = imp.sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(imp) + 1.4))
    ax.barh(imp["label"], imp["mean_abs_shap"], color=BLUE, height=0.6)
    for y, (v, d) in enumerate(zip(imp["mean_abs_shap"], imp["direction"])):
        sign = "" if np.isnan(d) else (" (+)" if d > 0 else " (−)")
        ax.text(v, y, f" {v:.2f}{sign}", va="center", fontsize=8, color="#52514e")
    ax.set_xlabel("Mean |SHAP value| (log-odds of a lenient grade)", color="#52514e")
    ax.set_title("Drivers linked to lenient grading (Model A, exploratory)", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c3c2b7")
    ax.tick_params(colors="#52514e", labelsize=8)
    ax.grid(axis="x", color="#e8e7e3", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.text(0.01, 0.01, auc_text + "   (+) higher value goes with more lenient grades, (−) with fewer.",
             fontsize=7, color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    global PARAMS
    ap = add_run_args(argparse.ArgumentParser())
    ap.add_argument("--settings", choices=list(SETTINGS), default="default",
                    help="model settings; deeper / shallower = the 'other model settings' check")
    ap.add_argument("--features", choices=["base", "workload"], default="base",
                    help="workload = exploratory: add citations per inspection and inspection month")
    args = ap.parse_args()
    PARAMS = dict(SETTINGS[args.settings], early_stopping=False, random_state=SEED)
    tag = run_tag(args) + ("" if args.settings == "default" else f"_{args.settings}")
    workload = args.features == "workload"
    if workload:
        tag += "_workload"

    extra = ["n_citations", "inspection_date"] if workload else []
    df = build_drivers(load_data(args.data, args.group, args.check, extra=extra))
    df, has_gov = add_governor_party(df)
    features = FEATURES + (["governor_democrat"] if has_gov else [])
    if args.check == "no_staffing":
        features = [f for f in features if f not in ("staffing_hprd", "turnover_10pp")]
    base_features = list(features)
    if workload:
        df["n_citations"] = pd.to_numeric(df["n_citations"], errors="coerce").astype(float)
        df["inspection_month"] = pd.to_datetime(df["inspection_date"]).dt.month.astype(float)
        features += WORKLOAD

    X = df[features].astype(float)
    y = df["lenient"].to_numpy()
    groups = df["ccn"].to_numpy()
    print(f"Data: {tag}. Citations {len(df):,}, homes {df.ccn.nunique():,}, "
          f"lenient {y.mean():.1%}. Features: {len(features)}")

    oof, fold_auc = cross_validate(X, y, groups)
    auc = roc_auc_score(y, oof)
    lo, hi = cluster_bootstrap_auc(y, oof, groups)
    print(f"Out-of-fold AUC {auc:.3f} (95% interval {lo:.3f} to {hi:.3f}); "
          f"folds {', '.join(f'{a:.3f}' for a in fold_auc)}")
    gain = {}
    if workload:
        oof_base, _ = cross_validate(df[base_features].astype(float), y, groups)
        auc_base = roc_auc_score(y, oof_base)
        g_lo, g_hi = cluster_bootstrap_auc_gain(y, oof, oof_base, groups)
        gain = {"auc_base_features": auc_base, "auc_gain": auc - auc_base,
                "auc_gain_ci_low": g_lo, "auc_gain_ci_high": g_hi}
        print(f"Base features only: AUC {auc_base:.3f}. Gain from workload {auc - auc_base:+.3f} "
              f"(95% interval {g_lo:+.3f} to {g_hi:+.3f})")

    model = HistGradientBoostingClassifier(**PARAMS).fit(X, y)
    sv = shap.TreeExplainer(model).shap_values(X)
    sv = sv[1] if isinstance(sv, list) else sv
    rows = []
    for j, f in enumerate(features):
        ok = X[f].notna().to_numpy()
        direction = (spearmanr(X[f].to_numpy()[ok], sv[ok, j]).statistic
                     if ok.sum() > 10 and X[f][ok].nunique() > 1 else np.nan)
        rows.append({"feature": f, "label": LABELS[f], "mean_abs_shap": np.abs(sv[:, j]).mean(),
                     "direction": direction, "filled": ok.mean()})
    imp = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False)
    print(imp[["label", "mean_abs_shap", "direction", "filled"]].round(3).to_string(index=False))

    out = results_dir()
    pd.DataFrame({"data": tag, "settings": args.settings, "auc_oof": auc, "auc_ci_low": lo, "auc_ci_high": hi,
                  "fold_aucs": "; ".join(f"{a:.4f}" for a in fold_auc), "n": len(df),
                  "n_homes": df.ccn.nunique(), "lenient_share": y.mean(),
                  "governor_party_included": has_gov, **gain}, index=[0]).to_csv(out / f"model_a_auc_{tag}.csv", index=False)
    imp.to_csv(out / f"model_a_shap_{tag}.csv", index=False)
    plot_importance(imp, f"{tag} data, n = {len(df):,}. Out-of-fold AUC {auc:.2f} "
                         f"(95% interval {lo:.2f} to {hi:.2f}).", out / f"model_a_drivers_{tag}.png")
    print(f"Saved model_a_auc_{tag}.csv, model_a_shap_{tag}.csv, "
          f"model_a_drivers_{tag}.png in {out}")


if __name__ == "__main__":
    main()
