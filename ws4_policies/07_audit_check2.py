"""Second audit hand check (next steps after the professor meeting, 26 Oct 2026): blind sample for a new reader.

Purpose: a larger and independent estimate of the hit rate p of the audit simulation (WS1 packages 1 and 2):
would actual harm (G or higher) have been correct for G1 citations that were graded below G?

Sample (seed 20261025), from analysis_sample.parquet:
  flagged  = G1 citations with lenient = True  (graded below G)       40 drawn
  controls = G1 citations with harm = True     (graded G or higher)   10 drawn, mixed in blind
  Citations longer than the 90th percentile of all G1 texts are left out (keeps the reading short).
  The 40 citations of the first audit check (WS1, 24 Oct) are excluded.
  The 50 are shuffled and get the ids AD01 to AD50. Grades, states and facilities are never shown.

Output (Teams 06 Workstreams/WS1 results/audit_check_2/):
  AuditCheck2_Reports.docx   one citation per page, grade sentences hidden (hide_grade of WS1)
  AuditCheck2_Answers.xlsx   harm_correct, reason, note per citation; sheet "How to" with the definitions
  audit_key2.parquet         which id is which (hc_id, flagged, ccn, eventid, tag, state, sev):
                             DO NOT OPEN before the hand check is finished

    python ws4_policies/07_audit_check2.py
"""
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_BREAK
from docx.shared import Cm, Pt
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from ws4_common import config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ws1_data"))
from lm_common import hide_grade  # noqa: E402  (WS1, read only)

SEED = 20261025
N_FLAGGED, N_CONTROL = 40, 10
OUT_DIR = config.DATA_DIR.parent / "06 Workstreams" / "WS1 results" / "audit_check_2"
FIRST_CHECK = (
    "235015|EP3711|689;265402|9V8I11|689;235036|XQZV11|689;055984|67HP11|689;146037|6DSX11|689;"
    "146149|U72C11|689;676133|DO5G11|689;106025|BPJ211|689;525573|IWLN11|689;145663|9NBP11|689;"
    "335537|6CNS11|689;215357|DQTB11|689;366214|0Z7511|689;155806|UG8811|689;165420|UM0711|689;"
    "145241|TBIO11|689;165207|XPEC11|689;055570|1D53B7|689;055650|Y57U11|689;175267|CP0F11|689;"
    "115670|235B6A|689;265285|GKX111|689;245507|1IMH11|689;325104|GRVS11|689;155796|GGKC11|689;"
    "105995|NH6N11|689;465153|1F5736|689;395582|1DFE73|689;075419|SUSU11|689;056084|I81S11|689;"
    "365891|QH3X11|689;465101|GGUN11|689;145016|1D117D|689;105558|1D3D1E|689;175165|66YL11|689;"
    "035154|MMYW11|689;676003|1D0FA6|689;115727|5D9J11|689;335424|SP9L11|689;155200|KFNX11|689")
HARM_CORRECT = ["yes", "no", "unclear"]
REASONS = ["deficiency only after the event", "failure not linked to the fracture",
           "minor fracture without lasting effect", "other"]
ACTUAL_HARM = ("Actual harm (CMS State Operations Manual, Appendix PP, chapter 7): a negative outcome that has "
               "compromised the resident's ability to maintain and/or reach his/her highest practicable physical, "
               "mental and psychosocial well-being; it must result from the facility's noncompliance.")
HOW_TO = [
    ("Actual harm", "", ACTUAL_HARM),
    ("harm_correct", "yes", "G or higher would be correct."),
    ("", "no", "A grade below G is defensible."),
    ("", "unclear", "The report does not say enough. Do not guess."),
    ("reason", "(only for no or unclear)", ""),
    ("", "deficiency only after the event", "The failure is about what happened after the fall (e.g. missing "
     "assessment or neuro checks), not its cause."),
    ("", "failure not linked to the fracture", "The failure described is not what led to the fracture."),
    ("", "minor fracture without lasting effect", "E.g. toe or finger, no surgery, back to baseline."),
    ("", "other", "Explain in note."),
    ("note", "", "Half a sentence with the key fact, especially for unclear and other."),
]


def draw():
    df = config.load_handover("analysis_sample", columns=["ccn", "eventid", "tag", "state", "same_harm_group",
                                                          "sev", "harm", "lenient", "text"])
    g1 = df[df["same_harm_group"] == "G1"].copy()
    g1["key"] = g1["ccn"].astype(str) + "|" + g1["eventid"].astype(str) + "|" + g1["tag"].astype(str)
    g1 = g1[g1["text"].fillna("").str.len() <= g1["text"].fillna("").str.len().quantile(0.9)]
    g1 = g1[~g1["key"].isin(set(FIRST_CHECK.split(";")))]
    lenient = g1["lenient"].astype("boolean").fillna(False).astype(bool)
    harm = g1["harm"].astype("boolean").fillna(False).astype(bool)
    flagged = g1[lenient].sample(n=N_FLAGGED, random_state=SEED).assign(flagged=True)
    controls = g1[harm].sample(n=N_CONTROL, random_state=SEED).assign(flagged=False)
    hc = pd.concat([flagged, controls]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    hc.insert(0, "hc_id", [f"AD{i + 1:02d}" for i in range(len(hc))])
    hc["text_hidden"] = [hide_grade(t)[0] for t in hc["text"]]
    return hc


def write_reports(hc, path):
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
    for sec in doc.sections:
        sec.left_margin = sec.right_margin = Cm(2.2); sec.top_margin = sec.bottom_margin = Cm(2)
    doc.add_heading(f"Audit hand check 2: {len(hc)} inspection citations", 1)
    doc.add_paragraph("Each citation describes a fracture that the language model linked to a care failure. "
                      "Sentences that state the inspector's grade were removed. For each citation, decide in "
                      "AuditCheck2_Answers.xlsx whether a grade of actual harm (G or higher) would be correct under "
                      "the CMS definition (sheet \"How to\"). Answer from the text only and decide each case on its own.")
    for _, r in hc.iterrows():
        doc.paragraphs[-1].add_run().add_break(WD_BREAK.PAGE)
        doc.add_heading(f"{r.hc_id} · F{r.tag}", 2)
        for chunk in r.text_hidden.split("\n"):
            if chunk.strip():
                q = doc.add_paragraph(chunk.strip()); q.paragraph_format.space_after = Pt(4)
    doc.save(path)


def write_answers(hc, path):
    wb = Workbook()
    ws = wb.active; ws.title = "Answers"
    ws.append(["hc_id", "tag", "harm_correct", "reason", "note"])
    for _, r in hc.iterrows():
        ws.append([r.hc_id, f"F{r.tag}", "", "", ""])
    bold = Font(bold=True); fill = PatternFill("solid", fgColor="FFF4DC")
    for c in ws[1]:
        c.font = bold
    lists = wb.create_sheet("Lists")
    for col, (name, values), target in [("A", ("harm_correct", HARM_CORRECT), "C"), ("B", ("reason", REASONS), "D")]:
        lists[f"{col}1"] = name
        for i, v in enumerate(values, start=2):
            lists[f"{col}{i}"] = v
        dv = DataValidation(type="list", formula1=f"=Lists!${col}$2:${col}${len(values) + 1}", allow_blank=True,
                            showErrorMessage=True, errorTitle="Pick from the list",
                            error="Please pick a value from the list.")
        ws.add_data_validation(dv)
        dv.add(f"{target}2:{target}{len(hc) + 1}")
        for i in range(2, len(hc) + 2):
            ws[f"{target}{i}"].fill = fill
    lists.sheet_state = "hidden"
    for k, w in {"A": 8, "B": 7, "C": 14, "D": 36, "E": 60}.items():
        ws.column_dimensions[k].width = w
    ws.freeze_panes = "C2"

    how = wb.create_sheet("How to", 1)
    how.append(["field", "value", "definition"])
    for c in how[1]:
        c.font = bold
    for row in HOW_TO:
        how.append(list(row))
    for col, w in zip("ABC", [14, 36, 90]):
        how.column_dimensions[col].width = w
    for row in how.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)


def main():
    hc = draw()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    docx_path = OUT_DIR / "AuditCheck2_Reports.docx"
    xlsx_path = OUT_DIR / "AuditCheck2_Answers.xlsx"
    key_path = OUT_DIR / "audit_key2.parquet"
    write_reports(hc, docx_path)
    write_answers(hc, xlsx_path)
    hc[["hc_id", "flagged", "ccn", "eventid", "tag", "state", "sev"]].to_parquet(key_path, index=False)
    print(f"Rows: {len(hc)}")
    for p in (docx_path, xlsx_path, key_path):
        print(p)


if __name__ == "__main__":
    main()
