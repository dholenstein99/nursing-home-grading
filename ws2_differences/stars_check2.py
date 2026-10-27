"""7a, check 2: can the survey scores of cycle 1 be rebuilt from the citations?
Run from the repo root: python ws2_differences/stars_check2.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load, WORK_DIR  # noqa: E402

POINTS = {"A": 0, "B": 0, "C": 0, "D": 4, "E": 8, "F": 16, "G": 20, "H": 35, "I": 45, "J": 50, "K": 100, "L": 150}

fc = ["ccn", "prov_rating_cycle_1_standard_survey_health_date", "prov_rating_cycle_2_standard_health_survey_date",
      "prov_rating_cycle_1_health_deficiency_score", "prov_rating_cycle_1_total_number_of_health_deficiencies",
      "prov_rating_cycle_1_number_of_standard_health_deficiencies", "prov_rating_cycle_1_number_of_complaint_health_deficiencies",
      "prov_rating_cycle_1_health_revisit_score", "prov_rating_cycle_1_total_health_score"]
f = load("facilities", columns=fc)
f["d1"] = pd.to_datetime(f["prov_rating_cycle_1_standard_survey_health_date"], errors="coerce")
for c in fc[3:]:
    f[c] = pd.to_numeric(f[c], errors="coerce").astype("float64")
c = load("citations", columns=["ccn", "inspection_date", "sev", "is_standard", "is_complaint", "infctrl"])
c["pts"] = c["sev"].map(POINTS).fillna(0)
c["is_standard"] = c["is_standard"].astype(bool)
c["is_complaint"] = c["is_complaint"].astype(bool)
m = c.merge(f[["ccn", "d1"]], on="ccn", how="inner")
m["days"] = (m["inspection_date"] - m["d1"]).dt.days
out = [f"citations merged with facilities: {len(m)} of {len(c)}", ""]

def build(mask, name):
    s = m[mask].groupby("ccn").agg(score=("pts", "sum"), n=("pts", "size"))
    d = f.set_index("ccn").join(s).fillna({"score": 0, "n": 0}).dropna(subset=["prov_rating_cycle_1_health_deficiency_score"])
    diff = d["score"] - d["prov_rating_cycle_1_health_deficiency_score"]
    ndiff = d["n"] - d["prov_rating_cycle_1_total_number_of_health_deficiencies"]
    out.append(f"{name}: facilities {len(d)}, score exact {np.mean(diff == 0):.1%}, within 5 points {np.mean(diff.abs() <= 5):.1%}, "
               f"median diff {diff.median():.0f}; number of citations exact {np.mean(ndiff == 0):.1%}")

build(m["days"] == 0, "A) citations of the cycle-1 standard survey date only")
build((m["days"] >= 0), "B) all citations from the cycle-1 standard survey date onwards")
build((m["days"] == 0) | (m["is_complaint"] & (m["days"] > 0) & (m["days"] <= 365)), "C) A + complaint citations within 12 months after")
build((m["days"] >= -15) & (m["days"] <= 365), "D) citations from 15 days before to 12 months after")
out.append("")
out.append("severity letters in citations: " + str(c["sev"].value_counts(dropna=False).to_dict()))
out.append("share of facilities with revisit score > 0 (cycle 1): " + f"{(f['prov_rating_cycle_1_health_revisit_score'] > 0).mean():.1%}")
path = Path(WORK_DIR) / "ws2_results" / "stars_check2.txt"
path.write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
print("\nSaved", path)
