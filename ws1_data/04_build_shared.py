"""Step 4: join everything into the shared dataset and write the match rates.

Writes to shared_dataset/:
  citations.parquet         one row per citation (FSD), with inspection level fine columns
  inspections.parquet       one row per health inspection, including inspections without findings
  facilities.parquet        one row per home: Provider Information + resident data
  penalties_linked.parquet  one row per penalty, with the inspection it belongs to (same day)
  report_texts.parquet      report texts for F689, F686, F760 and F600

Join keys: ccn (all tables), ccn + eventid (citations <-> inspections).
Match rates go to logs/match_rates.csv.

    python ws1_data/04_build_shared.py
"""
import pandas as pd

from common import HARM_LETTERS, INTERIM, OUT, log_count, log_rate, text_to_string

SEV_ORDER = {c: i for i, c in enumerate("ABCDEFGHIJKL", start=1)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = pd.read_parquet(INTERIM / "fsd_meta.parquet")
    txt = pd.read_parquet(INTERIM / "fsd_text.parquet")
    prov = pd.read_parquet(INTERIM / "provider.parquet")
    res = pd.read_parquet(INTERIM / "residents.parquet")
    hd = pd.read_parquet(INTERIM / "deficiencies.parquet")
    pen = pd.read_parquet(INTERIM / "penalties.parquet")
    sd = pd.read_parquet(INTERIM / "survey_dates.parquet")

    m["harm"] = m.sev.isin(HARM_LETTERS)
    m["sev_rank"] = m.sev.map(SEV_ORDER)

    print("\n1. Reports to grades")
    log_rate("Report texts with a valid grade (A-L)", txt.sev.isin(list(SEV_ORDER)).sum(), len(txt),
             "F689/F686/F760/F600 texts in FSD", "100%")
    lo, hi = hd.survey_date.min(), hd.survey_date.max()
    win = m[(m.inspection_date >= lo) & (m.inspection_date <= hi) & ~m.territory]
    k = ["ccn", "date", "tag"]
    a = win.rename(columns={"inspection_date": "date"})[k + ["sev"]].drop_duplicates(k)
    b = hd.rename(columns={"survey_date": "date"})[k + ["sev"]].drop_duplicates(k)
    j = a.merge(b, on=k, how="left", suffixes=("", "_hd"))
    log_rate("FSD citations found in Health Deficiencies (same ccn, date, tag)", j.sev_hd.notna().sum(), len(j),
             f"window {lo:%Y-%m-%d} to {hi:%Y-%m-%d}, no territories")
    both = j[j.sev_hd.notna()]
    log_rate("Same grade in FSD and Health Deficiencies", (both.sev == both.sev_hd).sum(), len(both))

    print("\n2. Inspections")
    ins = (m.groupby(["ccn", "eventid"], dropna=False)
             .agg(state=("state", "first"), inspection_date=("inspection_date", "min"),
                  is_standard=("is_standard", "max"), is_complaint=("is_complaint", "max"),
                  n_citations=("tag", "size"), n_harm=("harm", "sum"),
                  worst_rank=("sev_rank", "max"), territory=("territory", "first"))
             .reset_index())
    ins["year"] = ins.inspection_date.dt.year.astype("Int64")
    ins["any_harm"] = ins.n_harm > 0
    ins["worst_sev"] = ins.worst_rank.map({v: k for k, v in SEV_ORDER.items()})
    ins = ins.drop(columns="worst_rank")
    ins["source"] = "fsd"

    health = sd[~sd.survey_type.astype("string").str.contains("fire|life safety", case=False, na=False)]
    health = health[["ccn", "survey_date", "survey_type"]].drop_duplicates(["ccn", "survey_date"])
    f_lo, f_hi = m.inspection_date.min(), m.inspection_date.max()
    in_win = health[(health.survey_date >= f_lo) & (health.survey_date <= f_hi)]
    found = ins.merge(in_win, left_on=["ccn", "inspection_date"], right_on=["ccn", "survey_date"], how="left")
    log_rate("FSD inspections found in Inspection Dates (same ccn and day)", found.survey_date.notna().sum(), len(found))
    keyset = set(zip(ins.ccn, ins.inspection_date))
    extra = in_win[[(c, d) not in keyset for c, d in zip(in_win.ccn, in_win.survey_date)]].copy()
    extra = extra.rename(columns={"survey_date": "inspection_date"})
    extra["eventid"] = pd.NA
    extra["n_citations"] = 0
    extra["n_harm"] = 0
    extra["any_harm"] = False
    extra["year"] = extra.inspection_date.dt.year.astype("Int64")
    extra["source"] = "inspection_dates_only"
    extra = extra.merge(prov[["ccn", "prov_state"]] if "prov_state" in prov else prov[["ccn"]], on="ccn", how="left")
    if "prov_state" in extra:
        extra = extra.rename(columns={"prov_state": "state"})
    extra["territory"] = extra.get("state", pd.Series(index=extra.index, dtype="string")).isin(["PR", "GU", "VI", "MP", "AS"])
    ins = ins.merge(found[["ccn", "eventid", "survey_type"]], on=["ccn", "eventid"], how="left")
    ins = pd.concat([ins, extra], ignore_index=True)
    log_count("Inspections without findings added from Inspection Dates", len(extra), f"health surveys {f_lo:%Y-%m-%d} to {f_hi:%Y-%m-%d}")

    print("\n3. Fines to inspections (same ccn, same day)")
    # Each penalty is linked to exactly one inspection. If several inspections of the
    # home share the penalty date (e.g. a standard and a complaint survey on the same
    # day), the penalty goes to the one with the most harm citations, then the most
    # citations, so fines are never counted twice.
    ev = ins[ins.source == "fsd"][["ccn", "eventid", "inspection_date", "n_harm", "n_citations"]]
    pen = pen.reset_index(drop=True)
    pen["penalty_row"] = pen.index
    pl = pen.merge(ev, left_on=["ccn", "penalty_date"], right_on=["ccn", "inspection_date"], how="left")
    pl["n_same_day_inspections"] = pl.groupby("penalty_row").eventid.transform("count")
    pl = (pl.sort_values(["penalty_row", "n_harm", "n_citations", "eventid"], ascending=[True, False, False, True])
            .drop_duplicates("penalty_row").drop(columns=["n_harm", "n_citations"]))
    key = ["ccn", "penalty_date", "penalty_type"]
    log_rate("Penalty rows matched to an inspection on the same day",
             pl[pl.eventid.notna()].drop_duplicates(key).shape[0], pen.drop_duplicates(key).shape[0],
             "unique ccn+date+type", "about 85%")
    log_count("Penalties with more than one inspection on the same day", int((pl.n_same_day_inspections > 1).sum()),
              "linked to the inspection with the most harm citations, counted once")
    assert len(pl) == len(pen), "penalty rows were duplicated"
    pl.to_parquet(OUT / "penalties_linked.parquet", index=False)

    hit = pl[pl.eventid.notna()]
    is_fine = hit.penalty_type.str.lower().str.contains("fine", na=False)
    fines = (hit.assign(fine=is_fine, denial=~is_fine,
                        amt=hit.fine_amount.where(is_fine))
                .groupby(["ccn", "eventid"])
                .agg(n_penalties=("penalty_type", "size"), has_fine=("fine", "any"),
                     fine_total=("amt", "sum"), has_payment_denial=("denial", "any"))
                .reset_index())
    ins = ins.merge(fines, on=["ccn", "eventid"], how="left")
    in_pen_window = ins.inspection_date.between(pen.penalty_date.min(), pen.penalty_date.max())
    ins["in_penalty_window"] = in_pen_window
    for c in ["n_penalties", "fine_total"]:
        ins[c] = ins[c].fillna(0).where(in_pen_window)
    for c in ["has_fine", "has_payment_denial"]:
        ins[c] = ins[c].astype("boolean").fillna(False).where(in_pen_window)
    text_to_string(ins).to_parquet(OUT / "inspections.parquet", index=False)

    print("\n4. Homes with Provider Information and resident data")
    fac = prov.merge(res, on="ccn", how="outer", indicator=True)
    fac["has_provider_info"] = fac._merge.isin(["both", "left_only"])
    fac["has_resident_data"] = fac._merge.isin(["both", "right_only"])
    fac = fac.drop(columns="_merge")
    text_to_string(fac).to_parquet(OUT / "facilities.parquet", index=False)

    log_rate("Homes in Provider Information with resident data", fac[fac.has_provider_info].has_resident_data.sum(),
             fac.has_provider_info.sum(), "", "about 92%")
    homes = pd.Series(m.loc[~m.territory, "ccn"].dropna().unique())
    log_rate("FSD homes (no territories) with Provider Information", homes.isin(prov.ccn).sum(), len(homes))
    log_rate("FSD homes (no territories) with resident data", homes.isin(res.ccn).sum(), len(homes))
    race = [c for c in res.columns if "black" in c.lower()]
    if race:
        log_rate(f"Homes with resident data and a value in {race[0]}", res[race[0]].notna().sum(), len(res),
                 "CMS hides small numbers", "about 50%")

    print("\n5. Citations")
    cit = m.merge(ins[ins.source == "fsd"][["ccn", "eventid", "n_penalties", "has_fine", "fine_total",
                                            "has_payment_denial", "in_penalty_window"]],
                  on=["ccn", "eventid"], how="left")
    text_to_string(cit).to_parquet(OUT / "citations.parquet", index=False)
    txt.to_parquet(OUT / "report_texts.parquet", index=False)
    log_count("citations.parquet rows", len(cit))
    log_count("inspections.parquet rows", len(ins))
    log_count("facilities.parquet rows", len(fac))
    print("\nDone. Files in", OUT)


if __name__ == "__main__":
    main()
