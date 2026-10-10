"""Step 8: draw reports for the hand check and write the files to fill in.

Set 1 (development set, 10 Oct 2026): 30 reports used to find gaps in the fact form.
Set 2 (test set, 11 Oct 2026): 30 new reports, drawn after the fact form was revised, used for the
go/no-go. Set 2 excludes every report of set 1 and of the model test sample.

Each set: 10 reports per F-tag (689, 686, 760), within each tag 5 with a harm grade and 5 without,
each from a different state where possible. Reports longer than the 90th percentile are left out to
keep the hand check short (noted in the thesis). The grade is used only to mix the sample; it is never shown.

Output (WORK_DIR/handcheck/), with N = "" for set 1 and "2" for set 2:
  HandCheck{N}_Reports.docx   the 30 reports with grade sentences hidden, one per page (read these)
  HandCheck{N}_Answers.xlsx   one row per report with dropdowns for the fact form (fill in these)
Output (WORK_DIR/lm/):
  handcheck{N}_key.parquet    report ids and grades (do not open before the hand check is done)

    python ws1_data/08_handcheck_sample.py            set 1
    python ws1_data/08_handcheck_sample.py --set 2    set 2
"""
import argparse

import pandas as pd
from docx import Document
from docx.enum.text import WD_BREAK
from docx.shared import Pt, Cm
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from common import HARM_LETTERS, OUT
from lm_common import FACT_FORM, HANDCHECK, LM, LM_TAGS, SEVERAL_RESIDENTS, UNCLEAR

SEEDS = {1: 20261010, 2: 20261011}
PER_TAG = 10

# German reading aid for the Excel file (sheet "Deutsch"). The dropdown values stay English.
FIELDS_DE = {
    "injury_type": ("fracture = Bruch · head injury = Kopfverletzung · infection or sepsis = Infektion oder Sepsis · "
                    "pressure ulcer = Druckgeschwür · medication harm = Schaden durch Medikament · burn = Verbrennung · "
                    "skin tear or laceration = Hautriss oder Schnittwunde (inkl. Schürfung) · bruise = Bluterguss · "
                    "other = anderes · none = keine",
                    "Die Verletzung durch das beschriebene Ereignis. Bei mehreren gilt die, die in der Liste zuerst kommt. "
                    "head injury: Hirnblutung, Hämatom am Kopf, Gehirnerschütterung. medication harm: jede schädliche "
                    "Wirkung eines Medikationsfehlers beim Bewohner, auch durch eine falsche oder ausgelassene Dosis, z.B. "
                    "Blutung, Unter- oder Überzucker, Überdosis, Übersedierung, Entzug oder eine Verschlechterung der "
                    "behandelten Krankheit (Anfälle, Schmerzen, psychische Symptome), die der Bericht mit dem Fehler "
                    "verbindet. Ein Medikationsfehler ohne beschriebene Wirkung ist none. other: Luxation, Ersticken, "
                    "Unterkühlung. none, wenn keine Verletzung beschrieben ist."),
    "body_part": ("hip = Hüfte · leg = Bein · arm or shoulder = Arm oder Schulter · head or face = Kopf oder Gesicht · "
                  "spine or ribs = Wirbelsäule oder Rippen · sacrum or buttocks = Steissbein oder Gesäss · heel or foot = "
                  "Ferse oder Fuss · multiple = mehrere · other = anderes · not applicable = nicht zutreffend · none = keine",
                  "Wo diese Verletzung ist. not applicable bei einer Verletzung ohne Körperstelle (Sepsis, Unterzucker, "
                  "Wirkung eines Medikaments). none, wenn es keine Verletzung gibt."),
    "fracture": ("yes = ja · no = nein · unclear = unklar",
                 "yes, wenn das Ereignis einen neuen Bruch verursachte, bestätigt (Röntgen, Diagnose) oder klar gesagt. "
                 "Nicht: früherer Bruch, nicht bestätigter Verdacht, Risiko eines Bruchs."),
    "hospital": ("yes = ja · no = nein · unclear = unklar",
                 "yes, wenn der Bewohner wegen des Ereignisses oder seiner Folgen auf die Notfallstation oder ins Spital "
                 "kam. no, wenn er aus einem anderen Grund im Spital war (die Verletzung wurde dort nur nebenbei "
                 "festgestellt oder behandelt) oder nur für etwas Praktisches hinkam, etwa einen neuen Infusionszugang."),
    "death": ("yes = ja · no = nein · unclear = unklar",
              "yes, wenn der Bewohner starb und der Bericht den Tod mit dem Ereignis verbindet."),
    "care_failure": ("yes = ja · no = nein · unclear = unklar",
                     "yes, wenn der Bericht die Verletzung mit etwas verbindet, das das Personal tat oder unterliess. "
                     "Jede Beanstandung ist ein Mangel; die Frage ist, ob der Mangel die Verletzung verursacht hat. "
                     "Bestand die Verletzung schon vorher (z.B. Druckgeschwür seit Eintritt), dann yes nur, wenn der "
                     "Bericht sagt, dass der Fehler sie verschlimmert oder eine neue Verletzung verursacht hat; sonst no. "
                     "no, wenn keine Verletzung und weder Spital noch Tod beschrieben sind."),
}
RULES_DE = [("mehrere Bewohner", "Beschreibt der Bericht mehrere Bewohner, gilt der mit der schwersten Verletzung "
             "(die Verletzungsart, die in der Liste zuerst kommt). Alle Felder beziehen sich dann auf diesen Bewohner."),
            ("unclear", "unclear wählen, wenn der Bericht es nicht klar sagt. Nicht raten.")]


def names(set_no):
    n = "" if set_no == 1 else str(set_no)
    return (HANDCHECK / f"HandCheck{n}_Reports.docx", HANDCHECK / f"HandCheck{n}_Answers.xlsx",
            LM / f"handcheck{n}_key.parquet", f"HandCheck{n}_Answers.xlsx")


def draw(set_no):
    sel = pd.read_parquet(LM / "selection.parquet")
    grades = pd.read_parquet(OUT / "report_texts.parquet", columns=["ccn", "eventid", "tag", "sev"])
    sel = sel.merge(grades, on=["ccn", "eventid", "tag"], how="left")
    sel = sel[sel.len_hidden <= sel.len_hidden.quantile(0.9)]
    if set_no > 1:  # never reuse a report from set 1 or from the model test sample
        used = [pd.read_parquet(LM / "handcheck_key.parquet")]
        if (LM / "test_sample.parquet").exists():
            used.append(pd.read_parquet(LM / "test_sample.parquet"))
        used = pd.concat([u[["ccn", "eventid", "tag"]] for u in used]).drop_duplicates()
        sel = sel.merge(used.assign(_used=1), on=["ccn", "eventid", "tag"], how="left")
        sel = sel[sel._used.isna()].drop(columns="_used")
    sel["harm"] = sel.sev.isin(HARM_LETTERS)
    seed = SEEDS[set_no]
    picks, used_states = [], set()
    for tag in LM_TAGS:
        for harm in [True, False]:
            pool = sel[(sel.tag == tag) & (sel.harm == harm)].sample(frac=1, random_state=seed)
            fresh = pool[~pool.state.isin(used_states)]
            take = pd.concat([fresh, pool[~pool.index.isin(fresh.index)]]).head(PER_TAG // 2)
            used_states |= set(take.state)
            picks.append(take)
    hc = pd.concat(picks).sample(frac=1, random_state=seed).reset_index(drop=True)  # mix the order
    prefix = "HC" if set_no == 1 else f"S{set_no}-"
    hc.insert(0, "hc_id", [f"{prefix}{i + 1:02d}" for i in range(len(hc))])
    return hc


def write_reports(hc, path, answers_name):
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
    for sec in doc.sections:
        sec.left_margin = sec.right_margin = Cm(2.2); sec.top_margin = sec.bottom_margin = Cm(2)
    doc.add_heading(f"Hand check: {len(hc)} inspection reports", 1)
    doc.add_paragraph(f"Read each report and fill in its row in {answers_name}. Sentences that state the "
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
    ws.append(["hc_id", "tag"] + fields + ["note"])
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
    for k, w in {"A": 8, "B": 7, "C": 26, "D": 18, "E": 11, "F": 11, "G": 9, "H": 13, "I": 40}.items():
        ws.column_dimensions[k].width = w
    ws.freeze_panes = "C2"

    def sheet(title, idx, header, rows, widths):
        d = wb.create_sheet(title, idx)
        d.append(header)
        for c in d[1]:
            c.font = bold
        for r in rows:
            d.append(list(r))
        for col, w in zip("ABC", widths):
            d.column_dimensions[col].width = w
        for row in d.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")

    sheet("Definitions", 1, ["field", "allowed values", "definition"],
          [(f, ", ".join(v), t) for f, v, t in FACT_FORM] + [("several residents", "", SEVERAL_RESIDENTS),
                                                              ("unclear", "", UNCLEAR)], [14, 40, 90])
    sheet("Deutsch", 2, ["Feld", "Werte (englisch = deutsch)", "Definition"],
          [(f, *FIELDS_DE[f]) for f in fields] + [(a, "", b) for a, b in RULES_DE], [14, 55, 80])
    wb.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", type=int, default=1, choices=[1, 2])
    a = ap.parse_args()
    docx_path, xlsx_path, key_path, answers_name = names(a.set)
    hc = draw(a.set)
    HANDCHECK.mkdir(parents=True, exist_ok=True)
    write_reports(hc, docx_path, answers_name)
    write_answers(hc, xlsx_path)
    hc[["hc_id", "ccn", "eventid", "tag", "state", "year", "sev", "harm", "len_hidden"]].to_parquet(key_path, index=False)
    print(f"Set {a.set}: {len(hc)} reports, {hc.state.nunique()} states, tags {hc.tag.value_counts().to_dict()}, "
          f"median length {int(hc.len_hidden.median()):,} characters")
    print(f"Saved {docx_path} and {xlsx_path}")


if __name__ == "__main__":
    main()
