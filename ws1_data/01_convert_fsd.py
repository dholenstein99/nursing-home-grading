"""Step 1: convert the 11 Full Statement of Deficiencies Excel files to parquet.

Each file is converted in its own Python process, one after the other, so the
memory is freed after every file (all at once needs more than 8 GB RAM).
Files that already have a parquet next to them are skipped; use --force to redo.

    python ws1_data/01_convert_fsd.py            # all files, one by one
    python ws1_data/01_convert_fsd.py --force    # redo all
"""
import subprocess
import sys
import time

import pandas as pd

from common import FSD, snake_columns, text_to_string


def convert_one(path):
    t = time.time()
    d = pd.read_excel(path, engine="calamine")
    d = text_to_string(snake_columns(d))
    out = path.with_suffix(".parquet")
    d.to_parquet(out, index=False)
    print(f"{path.name}: {d.shape[0]:,} rows, {d.shape[1]} columns, {time.time() - t:.0f}s")
    print("  columns:", list(d.columns))


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        from pathlib import Path
        convert_one(Path(sys.argv[2]))
        return
    force = "--force" in sys.argv
    files = sorted(FSD.rglob("*.xlsx"))
    if not files:
        sys.exit(f"ERROR: no .xlsx files in {FSD}. Unzip the Full Statement of Deficiencies there (README step 1).")
    print(f"{len(files)} Excel files found in {FSD}")
    for f in files:
        if f.with_suffix(".parquet").exists() and not force:
            print(f"{f.name}: parquet exists, skipped")
            continue
        r = subprocess.run([sys.executable, __file__, "--one", str(f)])
        if r.returncode != 0:
            sys.exit(f"ERROR while converting {f.name}. Fix it and run again; finished files are kept.")
    print("Done.")


if __name__ == "__main__":
    main()
