"""Step 2: read the converted FSD files one by one and write

  data/interim/fsd_meta.parquet    all citations, without the report text
  data/interim/fsd_text.parquet    report texts for F689, F686, F760 and F600

The facility number (CCN) is cleaned here (trailing '.0' removed, zero padded
to six digits), so every later join uses the same key.

    python ws1_data/02_extract.py
"""
import gc
import sys

import pandas as pd

from common import (FSD, INTERIM, TARGET_TAGS, TERRITORIES, CCN_CANDIDATES, clean_ccn, clean_tag, find_raw, snake_columns,
                    find_col, log_count)

TRUE_VALUES = {"1", "1.0", "y", "yes", "true", "t"}


def as_bool(s):
    return s.astype("string").str.strip().str.lower().isin(TRUE_VALUES)


def norm_name(s):
    return s.astype("string").str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)


def provider_lookup():
    """Map (normalised name, state) -> CCN from Provider Information.

    Used to repair CCNs that Excel turned into numbers, e.g. '30E076' read as 3e+77.
    """
    try:
        p = snake_columns(pd.read_csv(find_raw("provider"), dtype=str, encoding="utf-8-sig"))
    except SystemExit:
        print("WARNING: Provider Information not found, invalid CCNs cannot be repaired.")
        return {}
    c = find_col(p, CCN_CANDIDATES, what="facility number in Provider Information")
    key = norm_name(p[find_col(p, ["provider_name"], what="provider name")]) + "|" + p["state"].str.strip().str.upper()
    lk = pd.DataFrame({"key": key, "ccn": clean_ccn(p[c])}).drop_duplicates("key", keep=False)
    return dict(zip(lk.key, lk.ccn))


def main():
    files = sorted(FSD.rglob("*.parquet"))
    if not files:
        sys.exit(f"ERROR: no parquet files in {FSD}. Run 01_convert_fsd.py first.")
    INTERIM.mkdir(parents=True, exist_ok=True)
    lookup = provider_lookup()
    repaired = []
    meta, text = [], []
    for f in files:
        d = pd.read_parquet(f)
        c_ccn = find_col(d, CCN_CANDIDATES, what="facility number")
        c_tag = find_col(d, ["deficiency_tag", "deficiency_tag_number", "tag", r".*tag.*"], what="deficiency tag")
        c_sev = find_col(d, ["scope_severity", "scope_severity_code", r".*severity.*"], what="scope/severity")
        c_date = find_col(d, ["inspection_date", "survey_date", r".*date.*"], what="inspection date")
        c_txt = find_col(d, ["inspection_text", r".*text.*"], what="report text")
        c_ev = find_col(d, ["eventid", "event_id"], what="event id")
        c_state = find_col(d, ["state", "provider_state"], what="state")

        d["ccn"] = clean_ccn(d[c_ccn])
        d["eventid"] = d[c_ev].astype("string").str.strip()
        d["state"] = d[c_state].astype("string").str.strip().str.upper()
        bad = ~d["ccn"].str.fullmatch(r"[0-9A-Z]{6}", na=False)
        if bad.any():
            c_name = find_col(d, ["facility_name", "provider_name"], required=False)
            if c_name:
                key = norm_name(d.loc[bad, c_name]) + "|" + d.loc[bad, "state"]
                fix = key.map(lookup)
                for (old, k, new) in set(zip(d.loc[bad, "ccn"], key, fix)):
                    repaired.append((f.stem, old, k, new))
                d.loc[bad & fix.reindex(d.index).notna(), "ccn"] = fix.dropna()
        d["tag"] = clean_tag(d[c_tag])
        d["sev"] = d[c_sev].astype("string").str.strip().str.upper()
        d["inspection_date"] = pd.to_datetime(d[c_date], errors="coerce")
        d["year"] = d["inspection_date"].dt.year.astype("Int64")
        d["text"] = d[c_txt].astype("string")
        d["len"] = d["text"].str.len().fillna(0).astype("int64")
        for flag in ["standard", "complaint"]:
            c_flag = find_col(d, [flag, f"{flag}_deficiency", f".*{flag}.*"], required=False)
            d[f"is_{flag}"] = as_bool(d[c_flag]) if c_flag else pd.NA
        d["territory"] = d["state"].isin(TERRITORIES)
        d["src_file"] = f.stem
        d["src_row"] = range(len(d))

        drop = {c_txt, "text"} | ({c_ccn} if c_ccn != "ccn" else set())
        meta.append(d[[c for c in d.columns if c not in drop]])
        t = d[d["tag"].isin(TARGET_TAGS)]
        text.append(t[["ccn", "state", "eventid", "inspection_date", "year", "tag", "sev",
                       "is_standard", "is_complaint", "len", "src_file", "src_row", "text"]])
        print(f"{f.name}: {len(d):,} citations, {len(t):,} with tags {TARGET_TAGS}")
        del d, t
        gc.collect()

    m = pd.concat(meta, ignore_index=True)
    m.to_parquet(INTERIM / "fsd_meta.parquet", index=False)
    t = pd.concat(text, ignore_index=True)
    t.to_parquet(INTERIM / "fsd_text.parquet", index=False)

    print("\nSummary")
    for src, old, k, new in repaired:
        log_count(f"Invalid CCN repaired via Provider Information name+state ({src})",
                  f"{old} -> {new if isinstance(new, str) else 'NOT FOUND'}", k)
    log_count("FSD citations (all)", len(m))
    log_count("FSD citations without territories", int((~m.territory).sum()))
    log_count("FSD inspections (ccn + eventid)", int(m[["ccn", "eventid"]].drop_duplicates().shape[0]))
    log_count("FSD facilities", int(m.ccn.nunique()))
    log_count("FSD inspection date range", f"{m.inspection_date.min():%Y-%m-%d} to {m.inspection_date.max():%Y-%m-%d}")
    log_count("FSD missing CCN", int(m.ccn.isna().sum()))
    log_count("FSD CCN still invalid after repair", int((m.ccn.str.len() != 6).sum()))
    log_count("FSD missing severity letter", int((~m.sev.isin(list("ABCDEFGHIJKL"))).sum()))
    dup = m.duplicated(["ccn", "eventid", "tag"], keep=False).sum()
    log_count("FSD rows sharing ccn+eventid+tag", int(dup), "more than one citation of the same tag in one inspection")
    log_count("Text rows written (F689/F686/F760/F600)", len(t))


if __name__ == "__main__":
    main()
