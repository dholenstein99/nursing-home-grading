"""Step 5: build the test set for WS2 to WS4.

The test set is the reports (F689 citations, no territories) that describe a fall
with a fracture, found with the same sentence rule as strict.py (review of
26 Sep 2026, n = 1,983). Each row gets the inspection, fine, home and resident
data, plus the column "lenient": grade below G although a fracture is described.

State level data (party, policies) is added later by WS4.

Analysis plan rule: until the plan is frozen on 9 Oct, this script only reports
counts and match rates. It does not compare "lenient" with any home, resident or
state characteristic.

    python ws1_data/05_testset.py
"""
import re

import pandas as pd

from common import HARM_LETTERS, OUT, TESTSET, TERRITORIES, log_count, log_rate, text_to_string

EXPECTED_N = 1983

# Sentence rule, copied unchanged from strict.py
POS = re.compile(r"(?:fell|fall)", re.I)
FR = re.compile(r"fractur", re.I)
EV = re.compile(r"sustain|result|caus|x-?ray|reveal|confirm|diagnosed with an? (?:acute|new)|acute", re.I)
NEG = re.compile(r"\bno\b|\bnot\b|negative|could|risk|potential|history|may\b|prior|admitted|admission|"
                 r"diagnoses (?:that )?includ", re.I)


def strict(txt):
    for s in re.split(r"(?<=[.!?])\s+|<BR/>", txt):
        if POS.search(s) and FR.search(s) and EV.search(s) and not NEG.search(s):
            return True
    return False


def main():
    t = pd.read_parquet(OUT / "report_texts.parquet")
    t = t[(t.tag == "689") & ~t.state.isin(TERRITORIES)].copy()
    t["strict"] = t.text.fillna("").astype(str).map(strict)
    ts = t[t.strict].drop(columns="strict").copy()

    ts["harm"] = ts.sev.isin(HARM_LETTERS)
    ts["lenient"] = (~ts.harm).where(ts.sev.isin(list("ABCDEFGHIJKL")))

    ins = pd.read_parquet(OUT / "inspections.parquet")
    ins = ins[ins.source == "fsd"][["ccn", "eventid", "n_citations", "n_harm", "any_harm", "worst_sev",
                                    "survey_type", "in_penalty_window", "n_penalties", "has_fine",
                                    "fine_total", "has_payment_denial"]]
    fac = pd.read_parquet(OUT / "facilities.parquet")
    ts = ts.merge(ins, on=["ccn", "eventid"], how="left").merge(fac, on="ccn", how="left")
    ts["has_provider_info"] = ts.has_provider_info.astype("boolean").fillna(False)
    ts["has_resident_data"] = ts.has_resident_data.astype("boolean").fillna(False)

    front = ["ccn", "state", "eventid", "inspection_date", "year", "tag", "sev", "harm", "lenient",
             "is_standard", "is_complaint", "len"]
    ts = ts[front + [c for c in ts.columns if c not in front + ["text"]] + ["text"]]
    TESTSET.mkdir(parents=True, exist_ok=True)
    text_to_string(ts).to_parquet(TESTSET / "testset_falls_fracture.parquet", index=False)

    print("\nTest set")
    log_count("Test set rows (falls with fracture)", len(ts), f"expected {EXPECTED_N} from strict.py")
    if len(ts) != EXPECTED_N:
        print(f"  WARNING: {len(ts)} rows instead of {EXPECTED_N}. Check that the same FSD release (Aug 2026) is used.")
    log_count("Test set states", int(ts.state.nunique()))
    log_count("Test set rows with a grade", int(ts.lenient.notna().sum()))
    log_rate("Test set rows with Provider Information", ts.has_provider_info.sum(), len(ts))
    log_rate("Test set rows with resident data", ts.has_resident_data.sum(), len(ts))
    log_rate("Test set rows inside the penalty data window", ts.in_penalty_window.fillna(False).astype(bool).sum(), len(ts),
             "fines data covers Aug 2023 to Jul 2026")
    print(f"\nSaved {TESTSET / 'testset_falls_fracture.parquet'}")


if __name__ == "__main__":
    main()
