"""Step 3: read the other CMS downloads, clean the facility number and save them as parquet.

  data/interim/provider.parquet       Provider Information, one row per home, columns prefixed prov_
  data/interim/residents.parquet      SNF 2024 resident data, one row per home, columns prefixed res_
  data/interim/deficiencies.parquet   Health Deficiencies (grades from the CMS website file)
  data/interim/penalties.parquet      Penalties (fines and payment denials)
  data/interim/survey_dates.parquet   Inspection Dates (all inspections, also those without findings)

    python ws1_data/03_prepare_cms.py
"""
import pandas as pd

from common import (INTERIM, CCN_CANDIDATES, clean_ccn, clean_tag, find_col, find_raw, log_count,
                    snake_columns, text_to_string, to_numeric_where_possible)


def read(key):
    path = find_raw(key)
    try:
        d = pd.read_csv(path, dtype=str, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        d = pd.read_csv(path, dtype=str, encoding="latin-1", low_memory=False)
    d = snake_columns(d)
    c = find_col(d, CCN_CANDIDATES, what=f"facility number in {path.name}")
    d.insert(0, "ccn", clean_ccn(d[c]))
    if c != "ccn":
        d = d.drop(columns=[c])
    print(f"{key}: {path.name}, {len(d):,} rows, {d.shape[1]} columns")
    return d


def save(d, name):
    text_to_string(d).to_parquet(INTERIM / f"{name}.parquet", index=False)


def one_row_per_home(d, key):
    dup = d.ccn.duplicated(keep=False)
    if dup.any():
        print(f"  WARNING: {key} has {dup.sum():,} rows with a repeated CCN; the first row per CCN is kept.")
        log_count(f"{key}: rows with repeated CCN (first kept)", int(dup.sum()))
        d = d.drop_duplicates("ccn")
    return d


def main():
    INTERIM.mkdir(parents=True, exist_ok=True)

    # Provider Information
    p = to_numeric_where_possible(read("provider"), skip=["ccn"])
    p = one_row_per_home(p, "provider")
    p.columns = ["ccn"] + [f"prov_{c}" for c in p.columns[1:]]
    save(p, "provider")

    # Resident data per home (SNF 2024 PAC PUF). The file can also hold national
    # and state summary rows; keep provider rows only when such a column exists.
    r = read("residents")
    lvl = find_col(r, ["smry_ctgry", "summary_category", r".*smry.*"], required=False)
    if lvl:
        print(f"  summary column '{lvl}' values: {r[lvl].value_counts().to_dict()}")
        is_prov = r[lvl].astype("string").str.upper().str.contains("PROVIDER|FACILITY|PRVDR", na=False)
        if is_prov.any():
            r = r[is_prov]
    r = r[r.ccn.str.len() == 6]
    r = to_numeric_where_possible(r, skip=["ccn"])
    r = one_row_per_home(r, "residents")
    r.columns = ["ccn"] + [f"res_{c}" for c in r.columns[1:]]
    save(r, "residents")

    # Health Deficiencies (website file, about three inspection cycles)
    h = read("deficiencies")
    h["survey_date"] = pd.to_datetime(h[find_col(h, ["survey_date", r".*survey_date.*"], what="survey date")], errors="coerce")
    h["tag"] = clean_tag(h[find_col(h, ["deficiency_tag_number", r".*tag.*"], what="deficiency tag")])
    h["sev"] = h[find_col(h, ["scope_severity_code", r".*severity.*"], what="scope/severity")].str.strip().str.upper()
    save(h, "deficiencies")

    # Penalties
    pen = read("penalties")
    pen["penalty_date"] = pd.to_datetime(pen[find_col(pen, ["penalty_date"], what="penalty date")], errors="coerce")
    c_type = find_col(pen, ["penalty_type"], what="penalty type")
    pen["penalty_type"] = pen[c_type].str.strip()
    c_amt = find_col(pen, ["fine_amount", r".*fine.*amount.*"], what="fine amount")
    pen["fine_amount"] = pd.to_numeric(pen[c_amt].str.replace(r"[$,]", "", regex=True), errors="coerce")
    save(pen, "penalties")

    # Inspection Dates
    s = read("survey_dates")
    s["survey_date"] = pd.to_datetime(s[find_col(s, ["survey_date", r".*date.*"], what="survey date")], errors="coerce")
    c_st = find_col(s, ["type_of_survey", "survey_type", r".*type.*"], required=False)
    s["survey_type"] = s[c_st].str.strip() if c_st else pd.NA
    save(s, "survey_dates")

    print("\nSummary")
    log_count("Provider Information homes", int(p.ccn.nunique()))
    log_count("Resident data homes", int(r.ccn.nunique()))
    log_count("Health Deficiencies rows", len(h))
    log_count("Penalty rows", len(pen))
    log_count("Penalty date range", f"{pen.penalty_date.min():%Y-%m-%d} to {pen.penalty_date.max():%Y-%m-%d}")
    log_count("Inspection Dates rows", len(s))
    print("\nResident data columns (check names for race, sex, age, Medicaid/dual, dementia):")
    print(" ", list(r.columns))


if __name__ == "__main__":
    main()
