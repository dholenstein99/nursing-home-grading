"""7a, check 1: can the published health-inspection stars be rebuilt from the published survey scores?
Run from the repo root: python ws2_differences/stars_check1.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load, WORK_DIR  # noqa: E402

cols = ["ccn", "prov_state", "prov_health_inspection_rating", "prov_overall_rating",
        "prov_rating_cycle_1_total_health_score", "prov_rating_cycle_2_3_total_health_score",
        "prov_total_weighted_health_survey_score", "prov_abuse_icon", "prov_special_focus_status"]
f = load("facilities", columns=cols)
for c in cols[2:7]:
    f[c] = pd.to_numeric(f[c], errors="coerce").astype("float64")
out = [f"facilities: {len(f)} rows",
       f"published health stars present: {f['prov_health_inspection_rating'].notna().sum()}",
       f"weighted score present: {f['prov_total_weighted_health_survey_score'].notna().sum()}", ""]

# 1) weights of the two survey scores
d = f.dropna(subset=["prov_rating_cycle_1_total_health_score", "prov_rating_cycle_2_3_total_health_score",
                     "prov_total_weighted_health_survey_score"])
X = d[["prov_rating_cycle_1_total_health_score", "prov_rating_cycle_2_3_total_health_score"]].to_numpy()
y = d["prov_total_weighted_health_survey_score"].to_numpy()
b, *_ = np.linalg.lstsq(X, y, rcond=None)
out.append(f"1) weighted score = {b[0]:.4f} * cycle1 + {b[1]:.4f} * cycle2/3   (n = {len(d)})")
for w1 in (0.5, 0.6, 2 / 3, 0.75):
    pred = w1 * X[:, 0] + (1 - w1) * X[:, 1]
    out.append(f"   weight on cycle 1 = {w1:.3f}: exact match {np.mean(np.abs(pred - y) < 0.06):.1%}")
out.append("")

# 2) stars from the weighted score, within each state
g = f.dropna(subset=["prov_total_weighted_health_survey_score", "prov_health_inspection_rating"]).copy()
g["rk"] = g.groupby("prov_state")["prov_total_weighted_health_survey_score"].rank(method="min")
g["n"] = g.groupby("prov_state")["prov_total_weighted_health_survey_score"].transform("size")
g["pct"] = (g["rk"] - 1) / g["n"]
g["stars_rebuilt"] = np.select([g.pct < .10, g.pct < .10 + 7 / 30, g.pct < .10 + 14 / 30, g.pct < .80], [5, 4, 3, 2], 1)
ok = g["stars_rebuilt"] == g["prov_health_inspection_rating"]
out.append(f"2) stars rebuilt from the weighted score (10 / 23.3 / 23.3 / 23.3 / 20 % within state): exact match {ok.mean():.1%} (n = {len(g)})")
out.append("   within one star: " + f"{(abs(g['stars_rebuilt'] - g['prov_health_inspection_rating']) <= 1).mean():.1%}")
out.append("   published (rows) vs rebuilt (columns):")
out.append(pd.crosstab(g["prov_health_inspection_rating"], g["stars_rebuilt"]).to_string())
out.append("")
out.append("   share of 5 / 4 / 3 / 2 / 1 stars published: " +
           ", ".join(f"{k}: {v:.1%}" for k, v in g["prov_health_inspection_rating"].value_counts(normalize=True).sort_index(ascending=False).items()))
out.append("   abuse icon / SFF values: " + str(f["prov_abuse_icon"].value_counts(dropna=False).to_dict()) + " / " +
           str(f["prov_special_focus_status"].value_counts(dropna=False).to_dict()))
path = Path(WORK_DIR) / "ws2_results" / "stars_check1.txt"
path.write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
print("\nSaved", path)
