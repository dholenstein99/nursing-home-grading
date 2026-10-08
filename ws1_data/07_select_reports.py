"""Step 7: select the reports for the language model and hide the grade words.

Selection: F689, F686 and F760 citations since 2023 (no territories) whose text describes an
injury or outcome that happened (rule in lm_common.py). The rule never looks at the grade.
Grade words are removed sentence by sentence (lm_common.hide_grade).

Output (stays on your computer, WORK_DIR/lm/):
  selection.parquet   one row per selected report: ccn, eventid, tag, state, year, text_hidden, n_hidden, len_hidden
  left_out.parquet    reports that the rule left out (for the check of 200 left-out reports)

    python ws1_data/07_select_reports.py
"""
import pandas as pd

from common import OUT, TERRITORIES, log_count, log_rate
from lm_common import FROM_YEAR, LM, LM_TAGS, describes_outcome, hide_grade


def main():
    t = pd.read_parquet(OUT / "report_texts.parquet", filters=[("tag", "in", LM_TAGS), ("year", ">=", FROM_YEAR)])
    t = t[~t.state.isin(TERRITORIES)].copy()
    t["text"] = t.text.fillna("").astype(str)
    t["selected"] = t.text.map(describes_outcome)

    sel = t[t.selected].copy()
    hidden = sel.text.map(hide_grade)
    sel["text_hidden"] = hidden.str[0]
    sel["n_hidden"] = hidden.str[1]
    sel["len_hidden"] = sel.text_hidden.str.len()
    keep = ["ccn", "eventid", "tag", "state", "year", "inspection_date", "text_hidden", "n_hidden", "len_hidden"]
    LM.mkdir(parents=True, exist_ok=True)
    sel[keep].to_parquet(LM / "selection.parquet", index=False)
    t[~t.selected][["ccn", "eventid", "tag", "state", "year", "text"]].to_parquet(LM / "left_out.parquet", index=False)

    print("\nLanguage model selection")
    log_count("LM candidates (F689/F686/F760 since 2023)", len(t))
    log_rate("LM reports selected (describe an injury or outcome)", len(sel), len(t))
    for tag in LM_TAGS:
        log_rate(f"LM reports selected, F{tag}", int((sel.tag == tag).sum()), int((t.tag == tag).sum()))
    log_rate("LM selected reports with grade sentences removed", int((sel.n_hidden > 0).sum()), len(sel))
    log_count("LM characters sent (selection, after hiding)", int(sel.len_hidden.sum()))
    print(f"\nSaved {LM / 'selection.parquet'}")


if __name__ == "__main__":
    main()
