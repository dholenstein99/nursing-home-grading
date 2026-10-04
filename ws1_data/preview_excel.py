"""Write Excel previews of the parquet files, to look at the data by eye.

  test_set/testset_falls_fracture.xlsx   the test set in full
  WORK_DIR/preview/<name>.xlsx           first 2,000 rows of each shared dataset file

Long report texts are cut to 32,000 characters (Excel cell limit). The previews are
for looking only; always analyse the parquet files.

    python ws1_data/preview_excel.py
"""
import pandas as pd

from common import OUT, TESTSET, WORK_DIR

PREVIEW = WORK_DIR / "preview"
MAX_ROWS = 2000


def main():
    PREVIEW.mkdir(parents=True, exist_ok=True)
    for f in sorted(TESTSET.glob("*.parquet")) + sorted(OUT.glob("*.parquet")):
        d = pd.read_parquet(f)
        if not f.stem.startswith("testset"):
            d = d.head(MAX_ROWS)
        for c in d.columns:
            if pd.api.types.is_datetime64_any_dtype(d[c]):
                d[c] = d[c].dt.tz_localize(None) if d[c].dt.tz is not None else d[c]
            elif not pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c]):
                d[c] = d[c].astype("string").str.slice(0, 32000)
        out = (TESTSET if f.stem.startswith("testset") else PREVIEW) / f"{f.stem}.xlsx"
        d.to_excel(out, index=False, freeze_panes=(1, 0))
        print(f"{out.name}: {len(d):,} rows, {d.shape[1]} columns")
    print("Done. Test set preview in", TESTSET, "and other previews in", PREVIEW)


if __name__ == "__main__":
    main()
