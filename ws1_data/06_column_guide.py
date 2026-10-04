"""Step 6: write COLUMNS.md, one line per column for every file in test_set/ and shared_dataset/.

Hand-written descriptions are below. Columns from Provider Information (prov_)
and the resident file (res_) are described by their source; see the CMS data
dictionaries for details. Each line also shows the type and the share filled.

    python ws1_data/06_column_guide.py
"""
import datetime as dt

import pandas as pd
import pyarrow.parquet as pq

from common import OUT, TESTSET, WORK_DIR

DESC = {
    "ccn": "Facility number (CMS Certification Number), cleaned: no trailing '.0', zero padded to 6 characters. Join key for all files.",
    "state": "Two-letter state code of the home.",
    "eventid": "Inspection id from the FSD file. Join key with ccn between citations and inspections.",
    "inspection_date": "Date of the inspection (first day if several).",
    "year": "Year of inspection_date.",
    "tag": "Deficiency tag (F-tag) without 'F' and leading zeros, e.g. 689 = accidents/falls, 686 = pressure ulcers, 760 = significant medication errors, 600 = abuse.",
    "tag_raw": "Deficiency tag as written in the source file.",
    "sev": "Scope and severity letter A to L. G or higher = actual harm or worse.",
    "sev_rank": "sev as a number, A = 1 to L = 12.",
    "harm": "True if sev is G to L (actual harm or immediate jeopardy).",
    "lenient": "Test set only: True if the grade is below G although the report describes a fall with a fracture. Missing if there is no grade.",
    "is_standard": "True if the citation comes from a standard (routine) inspection.",
    "is_complaint": "True if the citation comes from a complaint inspection.",
    "len": "Length of the report text in characters.",
    "text": "Full report text (Statement of Deficiencies narrative).",
    "territory": "True for PR, GU, VI, MP, AS. These are excluded from the analysis.",
    "src_file": "FSD file the row comes from.",
    "src_row": "Row number in that FSD file.",
    "n_citations": "Number of citations in the inspection (0 for inspections without findings).",
    "n_harm": "Number of citations graded G or higher in the inspection.",
    "any_harm": "True if at least one citation in the inspection is graded G or higher.",
    "worst_sev": "Highest scope and severity letter in the inspection.",
    "source": "'fsd' = inspection with findings from the FSD file; 'inspection_dates_only' = health inspection from the Inspection Dates file with no matching FSD inspection (no findings).",
    "survey_type": "Type of inspection from the Inspection Dates file.",
    "in_penalty_window": "True if the inspection date lies inside the period covered by the Penalties file (fine columns are only filled then).",
    "n_penalties": "Number of penalties (fines and payment denials) dated the same day as the inspection.",
    "has_fine": "True if a fine is dated the same day as the inspection.",
    "fine_total": "Sum of fines in US dollars dated the same day as the inspection.",
    "has_payment_denial": "True if a payment denial is dated the same day as the inspection.",
    "has_provider_info": "True if the home is in the Provider Information file.",
    "has_resident_data": "True if the home is in the SNF 2024 resident file (Medicare short stays only).",
    "penalty_date": "Date of the penalty.",
    "penalty_type": "Fine or Payment Denial.",
    "fine_amount": "Fine amount in US dollars.",
    "fine_id": "Fine id from the Penalties file.",
    "penalty_row": "Row number in the Penalties file.",
    "n_same_day_inspections": "Number of FSD inspections of the home on the penalty date. If more than 1, the penalty is linked to the one with the most harm citations.",
    "survey_date": "Inspection date in the source file.",
    "date": "Inspection date.",
    "facility_id": "Facility number as in the FSD file (not cleaned). Use ccn instead.",
    "facility_name": "Name of the home (FSD file).",
    "address": "Street address of the home (FSD file).",
    "city": "City of the home (FSD file).",
    "zip": "ZIP code of the home (FSD file).",
    "infctrl": "1 if the citation is an infection control deficiency (FSD file).",
    "idr": "1 if the citation is under Informal Dispute Resolution (FSD file).",
    "iidr": "1 if the citation is under Independent Informal Dispute Resolution (FSD file).",
    "deficiency_tag": "Deficiency tag as written in the FSD file. Use tag instead.",
    "scope_severity": "Scope and severity as written in the FSD file. Use sev instead.",
    "standard": "Standard inspection flag as written in the FSD file. Use is_standard instead.",
    "complaint": "Complaint inspection flag as written in the FSD file. Use is_complaint instead.",
}

SOURCES = {
    "prov_": "From CMS Provider Information (Aug 2026), original column",
    "res_": "From CMS SNF by Provider 2024 resident file (Medicare short stays; small counts hidden), original column",
}


def describe(col):
    if col in DESC:
        return DESC[col]
    for p, s in SOURCES.items():
        if col.startswith(p):
            return f"{s} '{col[len(p):]}'."
    return "From the CMS source file, name kept (snake case)."


def main():
    lines = ["# Column guide (WS1 shared dataset)", "",
             f"Generated by ws1_data/06_column_guide.py on {dt.date.today():%Y-%m-%d}. "
             "Filled = share of rows that are not empty.", ""]
    for f in sorted(TESTSET.glob("*.parquet")) + sorted(OUT.glob("*.parquet")):
        meta = pq.ParquetFile(f)
        n = meta.metadata.num_rows
        lines += [f"## {f.name}", "", f"{n:,} rows, {meta.metadata.num_columns} columns.", "",
                  "| Column | Type | Filled | Description |", "| --- | --- | --- | --- |"]
        cols = meta.schema_arrow.names
        for i in range(0, len(cols), 40):  # read in chunks to keep memory low
            d = pd.read_parquet(f, columns=cols[i:i + 40])
            for c in d.columns:
                filled = d[c].notna().mean() if n else 0
                lines.append(f"| {c} | {d[c].dtype} | {filled:.0%} | {describe(c)} |")
            del d
        lines.append("")
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    (WORK_DIR / "COLUMNS.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote", WORK_DIR / "COLUMNS.md")


if __name__ == "__main__":
    main()
