"""Step 11: check that the selection rule did not leave out reports with an injury.

200 random reports that the rule left out (F689, F686, F760 since 2023) are read by the same language
model with the same prompt. Only the reports where the model sees an injury, a hospital stay or a death
are written to a file for a check by hand: did the report really describe an injury that happened?
From this, the share of missed injury reports among all left-out reports is estimated.

Commands (run from the repository root):
  python ws1_data/11_check_left_out.py run       draw 200 reports, let the model read them, write the files to check
  python ws1_data/11_check_left_out.py summary   after the check by hand: estimate how many injury reports were missed

Output (WORK_DIR/handcheck/): LeftOut_Reports.docx (only the flagged reports), LeftOut_Check.xlsx (fill in column real_injury)
Output (WORK_DIR/lm/): left_out_check.jsonl (model answers), left_out_sample.parquet
"""
import json
import math
import os
import sys

import pandas as pd
from docx import Document
from docx.enum.text import WD_BREAK
from docx.shared import Cm, Pt
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from common import TERRITORIES  # noqa: E402  (puts the repository root on the path)
import config_local  # noqa: E402
from lm_common import FIELDS, HANDCHECK, LM, hide_grade, system_prompt, validate  # noqa: E402

N = 200
SEED = 20261012
SAMPLE = LM / "left_out_sample.parquet"
ANSWERS = LM / "left_out_check.jsonl"
CHECK = HANDCHECK / "LeftOut_Check.xlsx"
REPORTS = HANDCHECK / "LeftOut_Reports.docx"


def run():
    from openai import OpenAI
    k = getattr(config_local, "DEEPSEEK_API_KEY", None) or os.environ.get("DEEPSEEK_API_KEY")
    if not k:
        sys.exit("DEEPSEEK_API_KEY is missing in config_local.py.")
    client = OpenAI(api_key=k, base_url="https://api.deepseek.com")
    lo = pd.read_parquet(LM / "left_out.parquet")
    lo = lo[~lo.state.isin(TERRITORIES)]
    s = lo.sample(N, random_state=SEED).reset_index(drop=True)
    s["text_hidden"] = s.text.astype(str).map(lambda x: hide_grade(x)[0])
    s.insert(0, "lo_id", [f"LO{i + 1:03d}" for i in range(len(s))])
    s.to_parquet(SAMPLE, index=False)

    from concurrent.futures import ThreadPoolExecutor

    def one(r):
        try:
            resp = client.chat.completions.create(
                model="deepseek-flash", temperature=0, max_tokens=800, response_format={"type": "json_object"},
                extra_body={"thinking": {"type": "disabled"}},
                messages=[{"role": "system", "content": system_prompt()},
                          {"role": "user", "content": f"Report:\n\n{r.text_hidden}"}])
            ans, err = validate(json.loads(resp.choices[0].message.content or "{}"))
        except Exception as e:  # noqa: BLE001
            ans, err = None, str(e)[:200]
        return r.lo_id, dict(answer=ans, error=err)

    with ThreadPoolExecutor(16) as ex:
        answers = dict(ex.map(one, s.itertuples()))
    with open(ANSWERS, "w", encoding="utf-8") as f:
        for k_, v in answers.items():
            f.write(json.dumps({"lo_id": k_, **v}, ensure_ascii=False) + "\n")

    a = pd.DataFrame([{"lo_id": k_, **(v["answer"] or {f: None for f in FIELDS + ["evidence"]})} for k_, v in answers.items()])
    m = s.merge(a, on="lo_id")
    flagged = m[(m.injury_type.notna() & (m.injury_type != "none")) | m.fracture.eq("yes") | m.hospital.eq("yes") | m.death.eq("yes")]
    failed = m[m.injury_type.isna()]
    write_files(flagged)
    print(f"{N} left-out reports read, {len(failed)} without an answer. The model sees an injury, hospital stay or death in "
          f"{len(flagged)} of them.")
    print(f"Check these {len(flagged)} reports by hand: {REPORTS.name} and {CHECK.name} in {HANDCHECK}")


def write_files(fl):
    HANDCHECK.mkdir(parents=True, exist_ok=True)
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
    for sec in doc.sections:
        sec.left_margin = sec.right_margin = Cm(2.2); sec.top_margin = sec.bottom_margin = Cm(2)
    doc.add_heading(f"Left-out check: {len(fl)} reports", 1)
    doc.add_paragraph("These reports were left out by the selection rule, but the language model sees an injury, hospital "
                      "stay or death. For each one, decide in LeftOut_Check.xlsx whether the report really describes an "
                      "injury, hospital stay or death that happened to a resident (not a risk, not something from before).")
    for r in fl.itertuples():
        doc.paragraphs[-1].add_run().add_break(WD_BREAK.PAGE)
        doc.add_heading(f"{r.lo_id}  ·  F{r.tag}", 2)
        q = doc.add_paragraph()
        q.add_run(f"Model: {r.injury_type}, fracture {r.fracture}, hospital {r.hospital}, death {r.death}. Evidence: ").bold = True
        q.add_run(str(r.evidence))
        for chunk in r.text_hidden.split("\n"):
            if chunk.strip():
                doc.add_paragraph(chunk.strip()).paragraph_format.space_after = Pt(4)
    doc.save(REPORTS)

    wb = Workbook(); ws = wb.active; ws.title = "Check"
    ws.append(["lo_id", "tag", "model_injury_type", "model_fracture", "model_hospital", "model_death", "model_evidence",
               "real_injury", "note"])
    for c in ws[1]:
        c.font = Font(bold=True)
    for r in fl.itertuples():
        ws.append([r.lo_id, f"F{r.tag}", r.injury_type, r.fracture, r.hospital, r.death, r.evidence, "", ""])
    dv = DataValidation(type="list", formula1='"yes,no,unclear"', allow_blank=True)
    ws.add_data_validation(dv); dv.add(f"H2:H{len(fl) + 1}")
    for i in range(2, len(fl) + 2):
        ws[f"H{i}"].fill = PatternFill("solid", fgColor="FFF4DC")
        ws[f"G{i}"].alignment = Alignment(wrap_text=True, vertical="top")
    for col, w in zip("ABCDEFGHI", [8, 7, 18, 10, 10, 9, 70, 12, 30]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "B2"
    h = wb.create_sheet("How to")
    h["A1"] = ("real_injury = yes if the report describes an injury, hospital stay or death that happened to a resident "
               "because of the event. no if it is only a risk, a history, or something the model misread. unclear if "
               "the report does not say it clearly.")
    h["A1"].alignment = Alignment(wrap_text=True); h.column_dimensions["A"].width = 100
    wb.save(CHECK)


def summary():
    s = pd.read_parquet(SAMPLE)
    h = pd.read_excel(CHECK, sheet_name="Check", dtype=str)
    h["real_injury"] = h.real_injury.str.strip().str.lower()
    yes = int((h.real_injury == "yes").sum())
    n_left = len(pd.read_parquet(LM / "left_out.parquet", columns=["tag"]))
    p = yes / len(s)
    z = 1.96
    lo = (p + z * z / (2 * N) - z * math.sqrt(p * (1 - p) / N + z * z / (4 * N * N))) / (1 + z * z / N)
    hi = (p + z * z / (2 * N) + z * math.sqrt(p * (1 - p) / N + z * z / (4 * N * N))) / (1 + z * z / N)
    print(f"Flagged by the model: {len(h)} of {N}. Confirmed by hand: {yes} (unclear: {int((h.real_injury == 'unclear').sum())}).")
    print(f"Share of left-out reports with a real injury, hospital stay or death: {p:.1%} (95% interval {lo:.1%} to {hi:.1%}).")
    print(f"Out of {n_left:,} left-out reports, that is about {p * n_left:,.0f} ({lo * n_left:,.0f} to {hi * n_left:,.0f}).")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "run":
        run()
    elif cmd == "summary":
        summary()
    else:
        sys.exit(__doc__)
