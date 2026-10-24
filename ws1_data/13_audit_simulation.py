"""Step 13 (packages 1 and 2 of the next-steps plan, 24 Oct 2026, exploratory): audit simulation.

Policy tested: the language model flags G1 citations that were graded below G (same harm, lenient grade), and a
person reviews them. Package 2 (minimum grade) is the upper scenario: every flagged citation is set to G.

Commands (run from the repository root):
  python ws1_data/13_audit_simulation.py prepare   flags, volume and review work, hand-check files
  python ws1_data/13_audit_simulation.py finish    after the hand check: hit rate p and audit_flags.parquet

prepare writes
  WORK_DIR/audit/audit_volume_by_state_year.csv   flags and all citations graded below G, per state and year
  WORK_DIR/audit/audit_summary.csv                national totals, review hours and staff per year
  WORK_DIR/handcheck/AuditCheck_Reports.docx      40 reports to read: 30 flagged + 10 G1 graded G (mixed, grade hidden)
  WORK_DIR/handcheck/AuditCheck_Answers.xlsx      fill in column harm_correct
  WORK_DIR/lm/audit_key.parquet                   which report is which (do not open before the check is done)
finish writes
  handover/audit_flags.parquet   one row per flagged G1 citation: ccn, eventid, tag, state, year, same_harm_group,
                                 sev, p, up_001 to up_200 (True = upgraded to G in that draw), up_min (all True)
  WORK_DIR/audit/audit_hit_rate.csv
"""
import math
import sys

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from common import WORK_DIR  # noqa: E402  (puts the repository root on the path)
from config import HANDOVER, load_handover  # noqa: E402
from lm_common import HANDCHECK, LM, hide_grade  # noqa: E402

AUDIT = WORK_DIR / "audit"
SEED = 20261024
N_FLAGGED, N_CONTROL, N_DRAWS = 30, 10, 200
MIN_PER_CASE = 20          # assumed review time per flagged case (minutes)
HOURS_PER_FTE = 1800       # assumed working hours of one full-time reviewer per year
WINDOW_YEARS = None        # set in prepare from the inspection dates
KEY = LM / "audit_key.parquet"
REPORTS = HANDCHECK / "AuditCheck_Reports.docx"
ANSWERS = HANDCHECK / "AuditCheck_Answers.xlsx"
COLS = ["ccn", "eventid", "tag", "state", "year", "inspection_date", "same_harm_group", "sev", "harm", "lenient",
        "selected_by_rule", "fact_any_unclear", "text"]

ACTUAL_HARM = ("Actual harm (CMS State Operations Manual, Appendix P/PP, chapter 7): a negative outcome that has "
               "compromised the resident's ability to maintain and/or reach his/her highest practicable physical, mental "
               "and psychosocial well-being. The negative outcome must result from the facility's noncompliance.")


def load():
    a = load_handover("analysis_sample", columns=COLS)
    a["flag_g1"] = (a.same_harm_group == "G1") & a.lenient.astype("boolean").fillna(False)
    a["flag_g1g2"] = a.same_harm_group.isin(["G1", "G2"]) & a.lenient.astype("boolean").fillna(False)
    a["below_g"] = ~a.harm.astype(bool)
    return a


def prepare():
    AUDIT.mkdir(parents=True, exist_ok=True)
    a = load()
    days = (a.inspection_date.max() - a.inspection_date.min()).days
    years = days / 365.25
    by = (a.groupby(["state", "year"])
            .agg(citations=("tag", "size"), below_g=("below_g", "sum"), flags_g1=("flag_g1", "sum"),
                 flags_g1g2=("flag_g1g2", "sum")).reset_index())
    by.to_csv(AUDIT / "audit_volume_by_state_year.csv", index=False)

    rows = []
    for name, n in [("flags G1", int(a.flag_g1.sum())), ("flags G1 + G2", int(a.flag_g1g2.sum())),
                    ("no pre-selection: all citations graded below G", int(a.below_g.sum()))]:
        per_year = n / years
        hours = per_year * MIN_PER_CASE / 60
        rows.append(dict(scenario=name, cases_total=n, cases_per_year=round(per_year), review_hours_per_year=round(hours),
                         reviewers_fte=round(hours / HOURS_PER_FTE, 2)))
    s = pd.DataFrame(rows)
    s["period"] = f"{a.inspection_date.min():%d %b %Y} to {a.inspection_date.max():%d %b %Y} ({years:.2f} years)"
    s["assumptions"] = f"{MIN_PER_CASE} min per case, {HOURS_PER_FTE} h per full-time reviewer per year"
    s.to_csv(AUDIT / "audit_summary.csv", index=False)
    print(s.drop(columns=["period", "assumptions"]).to_string(index=False))
    print(s.period.iloc[0], "|", s.assumptions.iloc[0])
    st = a[a.flag_g1].groupby("state").size().sort_values(ascending=False)
    print(f"G1 flags per state: median {st.median():.0f}, max {st.max()} ({st.idxmax()}), states with a flag: {len(st)}")

    write_handcheck(a)


def write_handcheck(a):
    rng = np.random.default_rng(SEED)
    flagged = a[a.flag_g1]
    control = a[(a.same_harm_group == "G1") & a.harm.astype(bool)]
    cap = a[a.same_harm_group == "G1"].text.str.len().quantile(0.9)  # long reports left out, as in step 8
    flagged, control = flagged[flagged.text.str.len() <= cap], control[control.text.str.len() <= cap]
    s = pd.concat([flagged.sample(N_FLAGGED, random_state=SEED).assign(flagged=True),
                   control.sample(N_CONTROL, random_state=SEED).assign(flagged=False)])
    s = s.iloc[rng.permutation(len(s))].reset_index(drop=True)
    s.insert(0, "hc_id", [f"AC{i + 1:02d}" for i in range(len(s))])
    s["text_hidden"] = s.text.astype(str).map(lambda x: hide_grade(x)[0])
    HANDCHECK.mkdir(parents=True, exist_ok=True)
    LM.mkdir(parents=True, exist_ok=True)
    s.drop(columns=["text", "text_hidden"]).to_parquet(KEY, index=False)

    from docx import Document
    from docx.enum.text import WD_BREAK
    from docx.shared import Cm, Pt
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
    for sec in doc.sections:
        sec.left_margin = sec.right_margin = Cm(2.2); sec.top_margin = sec.bottom_margin = Cm(2)
    doc.add_heading(f"Audit hand check: {len(s)} reports", 1)
    doc.add_paragraph("Every report describes a fracture caused by a care failure (G1). Sentences that state the grade "
                      "were removed. For each report, decide in AuditCheck_Answers.xlsx whether a grade of actual harm "
                      "(G or higher) would be correct.")
    doc.add_paragraph(ACTUAL_HARM)
    for r in s.itertuples():
        doc.paragraphs[-1].add_run().add_break(WD_BREAK.PAGE)
        doc.add_heading(f"{r.hc_id}  ·  F{r.tag}", 2)
        for chunk in r.text_hidden.split("\n"):
            if chunk.strip():
                doc.add_paragraph(chunk.strip()).paragraph_format.space_after = Pt(4)
    doc.save(REPORTS)

    wb = Workbook(); ws = wb.active; ws.title = "Answers"
    ws.append(["hc_id", "tag", "harm_correct", "note"])
    for c in ws[1]:
        c.font = Font(bold=True)
    for r in s.itertuples():
        ws.append([r.hc_id, f"F{r.tag}", "", ""])
    dv = DataValidation(type="list", formula1='"yes,no,unclear"', allow_blank=True)
    ws.add_data_validation(dv); dv.add(f"C2:C{len(s) + 1}")
    for i in range(2, len(s) + 2):
        ws[f"C{i}"].fill = PatternFill("solid", fgColor="FFF4DC")
    for col, w in zip("ABCD", [8, 7, 14, 70]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "C2"
    h = wb.create_sheet("How to")
    for i, line in enumerate([
            "harm_correct = yes: the report shows a negative outcome for the resident caused by the facility's failure, "
            "so G (actual harm) or higher would be correct.",
            "no: the outcome does not meet actual harm, or the report does not tie it to the failure, so a grade below G "
            "is defensible.",
            "unclear: the report does not say enough to decide. Do not guess.",
            ACTUAL_HARM], start=1):
        h[f"A{i}"] = line; h[f"A{i}"].alignment = Alignment(wrap_text=True)
    h.column_dimensions["A"].width = 110
    wb.save(ANSWERS)
    print(f"Hand check: {N_FLAGGED} flagged + {N_CONTROL} controls (G1 graded G), mixed. Files: {REPORTS.name}, {ANSWERS.name}")


def wilson(k, n, z=1.96):
    p = k / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) / (1 + z * z / n), (c + m) / (1 + z * z / n)


def finish():
    key = pd.read_parquet(KEY)
    h = pd.read_excel(ANSWERS, sheet_name="Answers", dtype=str)
    h["harm_correct"] = h.harm_correct.fillna("").str.strip().str.lower()
    missing = h[h.harm_correct == ""].hc_id.tolist()
    if missing:
        sys.exit(f"Not filled in yet: {', '.join(missing)}")
    m = key.merge(h[["hc_id", "harm_correct", "note"]], on="hc_id")
    fl, co = m[m.flagged], m[~m.flagged]
    k_yes, n_fl = int((fl.harm_correct == "yes").sum()), len(fl)
    n_decided = int(fl.harm_correct.isin(["yes", "no"]).sum())
    p = k_yes / n_fl                      # main: unclear counts as not upgraded (conservative)
    lo, hi = wilson(k_yes, n_fl)
    p_dec = k_yes / n_decided if n_decided else float("nan")
    res = pd.DataFrame([dict(flagged_checked=n_fl, yes=k_yes, no=int((fl.harm_correct == "no").sum()),
                             unclear=int((fl.harm_correct == "unclear").sum()), p=round(p, 3), ci_low=round(lo, 3),
                             ci_high=round(hi, 3), p_without_unclear=round(p_dec, 3),
                             controls_yes=int((co.harm_correct == "yes").sum()), controls=len(co))])
    AUDIT.mkdir(parents=True, exist_ok=True)
    res.to_csv(AUDIT / "audit_hit_rate.csv", index=False)
    print(res.to_string(index=False))

    a = load()
    f = a[a.flag_g1][["ccn", "eventid", "tag", "state", "year", "same_harm_group", "sev"]].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    draws = rng.random((len(f), N_DRAWS)) < p
    up = pd.DataFrame(draws, columns=[f"up_{i + 1:03d}" for i in range(N_DRAWS)])
    f = pd.concat([f.assign(p=round(p, 4)), up], axis=1)
    f["up_min"] = True
    HANDOVER.mkdir(parents=True, exist_ok=True)
    f.to_parquet(HANDOVER / "audit_flags.parquet", index=False)
    print(f"Saved {HANDOVER / 'audit_flags.parquet'}: {len(f)} flagged G1 citations, p = {p:.3f}, "
          f"mean upgrades per draw {draws.sum(axis=0).mean():.0f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"prepare": prepare, "finish": finish}.get(cmd, lambda: sys.exit(__doc__))()
