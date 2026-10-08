"""Step 8: draw the 30 reports for the hand check and write the files to fill in.

30 reports from the selection: 10 per F-tag (689, 686, 760), within each tag 5 with a harm grade
and 5 without, each from a different state where possible. Reports longer than the 90th percentile
are left out to keep the hand check short (noted in the thesis). The grade is used only to mix the
sample; it is never shown.

Output (WORK_DIR/handcheck/):
  HandCheck_Reports.docx   the 30 reports with grade sentences hidden, one per page (read these)
  HandCheck_Answers.xlsx   one row per report with dropdowns for the fact form (fill in these)
Output (WORK_DIR/lm/):
  handcheck_key.parquet    report ids and grades (do not open before the hand check is done)

    python ws1_data/08_handcheck_sample.py
"""
import pandas as pd
from docx import Document
from docx.enum.text import WD_BREAK
from docx.shared import Pt, Cm
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from common import HARM_LETTERS, OUT
from lm_common import FACT_FORM, HANDCHECK, LM, LM_TAGS

SEED = 20261010
PER_TAG = 10


def draw():
    sel = pd.read_parquet(LM / "selection.parquet")
    grades = pd.read_parquet(OUT / "report_texts.parquet", columns=["ccn", "eventid", "tag", "sev"])
    sel = sel.merge(grades, on=["ccn", "eventid", "tag"], how="left")
    sel = sel[sel.len_hidden <= sel.len_hidden.quantile(0.9)]
    sel["harm"] = sel.sev.isin(HARM_LETTERS)
    picks, used_states = [], set()
    for tag in LM_TAGS:
        for harm in [True, False]:
            pool = sel[(sel.tag == tag) & (sel.harm == harm)].sample(frac=1, random_state=SEED)
            fresh = pool[~pool.state.isin(used_states)]
            take = pd.concat([fresh, pool[~pool.index.isin(fresh.index)]]).head(PER_TAG // 2)
            used_states |= set(take.state)
            picks.append(take)
    hc = pd.concat(picks).sample(frac=1, random_state=SEED).reset_index(drop=True)  # mix the order
    hc.insert(0, "hc_id", [f"HC{i + 1:02d}" for i in range(len(hc))])
    return hc


def write_reports(hc, path):
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
    for sec in doc.sections:
        sec.left_margin = sec.right_margin = Cm(2.2); sec.top_margin = sec.bottom_margin = Cm(2)
    doc.add_heading("Hand check: 30 inspection reports", 1)
    doc.add_paragraph("Read each report and fill in its row in HandCheck_Answers.xlsx. Sentences that state the "
                      "grade were removed. Definitions of the fields are in the Excel file, sheet Definitions.")
    for _, r in hc.iterrows():
        doc.paragraphs[-1].add_run().add_break(WD_BREAK.PAGE)
        doc.add_heading(f"{r.hc_id}  ·  F{r.tag}", 2)
        for chunk in r.text_hidden.split("\n"):
            if chunk.strip():
                q = doc.add_paragraph(chunk.strip()); q.paragraph_format.space_after = Pt(4)
    doc.save(path)


def write_answers(hc, path):
    wb = Workbook()
    ws = wb.active; ws.title = "Answers"
    fields = [f for f, _, _ in FACT_FORM]
    header = ["hc_id", "tag"] + fields + ["note"]
    ws.append(header)
    for _, r in hc.iterrows():
        ws.append([r.hc_id, f"F{r.tag}"] + [""] * len(fields) + [""])
    bold = Font(bold=True); fill = PatternFill("solid", fgColor="FFF4DC")
    for c in ws[1]:
        c.font = bold
    lists = wb.create_sheet("Lists")
    for j, (field, values, _) in enumerate(FACT_FORM):
        col = chr(ord("A") + j)
        lists[f"{col}1"] = field
        for i, v in enumerate(values, start=2):
            lists[f"{col}{i}"] = v
        dv = DataValidation(type="list", formula1=f"=Lists!${col}$2:${col}${len(values) + 1}", allow_blank=True,
                            showErrorMessage=True, errorTitle="Pick from the list", error="Please pick a value from the list.")
        ws.add_data_validation(dv)
        target = chr(ord("C") + j)
        dv.add(f"{target}2:{target}{len(hc) + 1}")
        for i in range(2, len(hc) + 2):
            ws[f"{target}{i}"].fill = fill
    lists.sheet_state = "hidden"
    widths = {"A": 8, "B": 7, "C": 26, "D": 18, "E": 11, "F": 11, "G": 9, "H": 13, "I": 40}
    for k, w in widths.items():
        ws.column_dimensions[k].width = w
    ws.freeze_panes = "C2"

    d = wb.create_sheet("Definitions", 1)
    d.append(["field", "allowed values", "definition"])
    for c in d[1]:
        c.font = bold
    for field, values, text in FACT_FORM:
        d.append([field, ", ".join(values), text])
    d.append([])
    d.append(["unclear", "", "Use unclear when the report does not say it clearly. Do not guess."])
    d.column_dimensions["A"].width = 14; d.column_dimensions["B"].width = 40; d.column_dimensions["C"].width = 90
    for row in d.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)


def main():
    hc = draw()
    HANDCHECK.mkdir(parents=True, exist_ok=True)
    write_reports(hc, HANDCHECK / "HandCheck_Reports.docx")
    write_answers(hc, HANDCHECK / "HandCheck_Answers.xlsx")
    hc[["hc_id", "ccn", "eventid", "tag", "state", "year", "sev", "harm", "len_hidden"]].to_parquet(
        LM / "handcheck_key.parquet", index=False)
    print(f"{len(hc)} reports, {hc.state.nunique()} states, tags {hc.tag.value_counts().to_dict()}, "
          f"median length {int(hc.len_hidden.median()):,} characters")
    print(f"Saved {HANDCHECK / 'HandCheck_Reports.docx'} and {HANDCHECK / 'HandCheck_Answers.xlsx'}")


if __name__ == "__main__":
    main()
