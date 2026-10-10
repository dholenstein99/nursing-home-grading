"""Step 12: hand check of the G1 and G2 reports that only the full run found.

The full run (step 10) put 575 reports into G1 or G2 that the selection rule of step 7 had left out. 70% of
them are graded below G, against 32% of the rule-selected G1 and G2 reports. This check tells whether that is
real leniency or whether the model sees a same harm case where there is none.

Sample: 30 of the 575 reports plus 5 left-out reports that the model put into none (so that the reader does
not know that every report is a G1 or G2 case), mixed in random order. Reports longer than the 90th percentile
of the 575 are left out to keep the check short, as in step 8. The grade and the model answers are never shown.
Only the three facts that decide the same harm group are filled in: fracture, hospital, care_failure.

Commands (run from the repository root):
  python ws1_data/12_check_added_reports.py draw      write the files to fill in
  python ws1_data/12_check_added_reports.py summary   after the check: compare with the model

Output (WORK_DIR/handcheck/): Added_Reports.docx (read), Added_Answers.xlsx (fill in)
Output (WORK_DIR/lm/): added_key.parquet (ids, grades, model answers; do not open before the check is done)
"""
import importlib.util
import math
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from common import HARM_LETTERS  # noqa: E402  (puts the repository root on the path)
from config import load_handover  # noqa: E402
from lm_common import FACT_FORM, HANDCHECK, LM, SEVERAL_RESIDENTS, UNCLEAR, hide_grade  # noqa: E402

N_ADDED, N_DECOY, SEED = 30, 5, 20261013
FIELDS = ["fracture", "hospital", "care_failure"]
REPORTS = HANDCHECK / "Added_Reports.docx"
ANSWERS = HANDCHECK / "Added_Answers.xlsx"
KEY = LM / "added_key.parquet"


def step8():
    spec = importlib.util.spec_from_file_location("step8", Path(__file__).with_name("08_handcheck_sample.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def group(fracture, hospital, care):
    g1 = (fracture == "yes") & (care == "yes")
    g2 = (hospital == "yes") & (care == "yes") & (fracture != "yes")
    return pd.Series("none", index=fracture.index).mask(g2, "G2").mask(g1, "G1")


def draw():
    a = load_handover("analysis_sample")
    left = a[~a.selected_by_rule.astype(bool)]
    added = left[left.same_harm_group.isin(["G1", "G2"])]
    cap = added.len.quantile(0.9)
    pool = added[added.len <= cap]
    decoys = left[(left.same_harm_group == "none") & (left.len <= cap)]
    s = pd.concat([pool.sample(N_ADDED, random_state=SEED).assign(decoy=False),
                   decoys.sample(N_DECOY, random_state=SEED).assign(decoy=True)])
    s = s.sample(frac=1, random_state=SEED).reset_index(drop=True)
    s.insert(0, "hc_id", [f"AR{i + 1:02d}" for i in range(len(s))])
    s["text_hidden"] = s.text.astype(str).map(lambda x: hide_grade(x)[0])

    HANDCHECK.mkdir(parents=True, exist_ok=True)
    step8().write_reports(s, REPORTS, ANSWERS.name)
    write_answers(s)
    keep = ["hc_id", "decoy", "ccn", "eventid", "tag", "state", "sev", "harm", "lenient", "same_harm_group",
            "fact_fracture", "fact_hospital", "fact_care_failure", "fact_injury_type", "fact_evidence", "len"]
    s[keep].to_parquet(KEY, index=False)
    print(f"{len(added)} added G1/G2 reports, {len(pool)} up to {int(cap):,} characters. Drawn: {N_ADDED} of them "
          f"plus {N_DECOY} decoys, {s.state.nunique()} states, median {int(s.len.median()):,} characters.")
    print(f"Saved {REPORTS} and {ANSWERS}")


def write_answers(s):
    wb = Workbook()
    ws = wb.active
    ws.title = "Answers"
    ws.append(["hc_id", "tag"] + FIELDS + ["note"])
    for r in s.itertuples():
        ws.append([r.hc_id, f"F{r.tag}"] + [""] * len(FIELDS) + [""])
    for c in ws[1]:
        c.font = Font(bold=True)
    dv = DataValidation(type="list", formula1='"yes,no,unclear"', allow_blank=True, showErrorMessage=True,
                        errorTitle="Pick from the list", error="Please pick yes, no or unclear.")
    ws.add_data_validation(dv)
    dv.add(f"C2:E{len(s) + 1}")
    fill = PatternFill("solid", fgColor="FFF4DC")
    for i in range(2, len(s) + 2):
        for col in "CDE":
            ws[f"{col}{i}"].fill = fill
    for col, w in zip("ABCDEF", [8, 7, 11, 11, 13, 50]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "C2"

    d = wb.create_sheet("Definitions")
    d.append(["field", "allowed values", "definition"])
    for c in d[1]:
        c.font = Font(bold=True)
    defs = {f: (v, t) for f, v, t in FACT_FORM}
    for f in FIELDS:
        d.append([f, ", ".join(defs[f][0]), defs[f][1]])
    d.append(["several residents", "", SEVERAL_RESIDENTS])
    d.append(["unclear", "", UNCLEAR])
    for col, w in zip("ABC", [14, 20, 100]):
        d.column_dimensions[col].width = w
    for row in d.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(ANSWERS)


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    c = p + z * z / (2 * n)
    return (c - m) / (1 + z * z / n), (c + m) / (1 + z * z / n)


def summary():
    key = pd.read_parquet(KEY)
    h = pd.read_excel(ANSWERS, sheet_name="Answers", dtype=str)
    for f in FIELDS:
        h[f] = h[f].fillna("").str.strip().str.lower()
    missing = h[(h[FIELDS] == "").any(axis=1)].hc_id.tolist()
    if missing:
        sys.exit(f"Not filled in yet: {', '.join(missing)}")
    m = key.merge(h.drop(columns=["tag"], errors="ignore"), on="hc_id")
    m["hand_group"] = group(m.fracture, m.hospital, m.care_failure)
    m["confirmed"] = m.hand_group.isin(["G1", "G2"])
    add, dec = m[~m.decoy], m[m.decoy]

    k, n = int(add.confirmed.sum()), len(add)
    lo, hi = wilson(k, n)
    print(f"Added G1/G2 reports confirmed as G1 or G2 by hand: {k} of {n} = {k / n:.0%} (95% interval {lo:.0%} to {hi:.0%})")
    print(f"  same group as the model (G1 = G1, G2 = G2): {int((add.hand_group == add.same_harm_group).sum())} of {n}")
    for f in FIELDS:
        print(f"  {f}: hand = model in {int((add[f] == add['fact_' + f]).sum())} of {n}")
    print(f"Decoys (model: none) put into G1 or G2 by hand: {int(dec.confirmed.sum())} of {len(dec)}")
    print("\nGraded below G (lenient), added reports:")
    for label, part in [("confirmed by hand", add[add.confirmed]), ("not confirmed", add[~add.confirmed])]:
        print(f"  {label}: {int(part.lenient.astype(bool).sum())} of {len(part)}")
    out = LM / "added_check_result.parquet"
    m.drop(columns=["fact_evidence"]).to_parquet(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "draw":
        draw()
    elif cmd == "summary":
        summary()
    else:
        sys.exit(__doc__)
