"""Shared paths and helpers for the WS1 pipeline.

All scripts import from here, so paths and cleaning rules live in one place.
Paths come from config.py in the repository root (set them in config_local.py).
"""
from pathlib import Path
import csv
import datetime as dt
import re
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR, WORK_DIR, SHARED, TESTSET  # noqa: E402

ROOT = DATA_DIR                      # synced Teams folder "04 Dataset" (outputs go here)
RAW = WORK_DIR / "raw"               # downloaded CMS files, stay on your computer (never edited)
FSD = RAW / "fsd"                    # unzipped Full Statement of Deficiencies (.xlsx)
INTERIM = WORK_DIR / "interim"       # intermediate parquet files, stay on your computer
OUT = SHARED                         # shared dataset (5 parquet files)
LOGS = WORK_DIR / "logs"           # match rates and counts, stay on your computer

TERRITORIES = ["PR", "GU", "VI", "MP", "AS"]
HARM_LETTERS = list("GHIJKL")        # "actual harm" or worse
TARGET_TAGS = ["689", "686", "760", "600"]
SUPPRESSED = ["*", "**", "", ".", "NA", "N/A", "n/a", "NULL"]  # CMS markers for hidden or missing values

# Glob patterns used to find each CMS download in WORK_DIR/raw/.
RAW_FILES = {
    "provider": ["*ProviderInfo*.csv", "*Provider_Info*.csv", "*provider_info*.csv"],
    "deficiencies": ["*HealthCitations*.csv", "*HealthDeficiencies*.csv", "*Health_Deficiencies*.csv", "*health_deficiencies*.csv"],
    "penalties": ["*Penalties*.csv", "*penalties*.csv", "pen.csv"],
    "survey_dates": ["*SurveyDates*.csv", "*Survey_Dates*.csv", "*InspectionDates*.csv", "*survey_dates*.csv"],
    "residents": ["*PACPUF_SNF*.csv", "*SNF_2024*.csv", "*snf_2024*.csv"],
}


def snake(name: str) -> str:
    """'CMS Certification Number (CCN)' -> 'cms_certification_number_ccn'."""
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(name)).strip("_").lower()
    return s or "col"


def snake_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [snake(c) for c in df.columns]
    return df


def clean_ccn(s: pd.Series) -> pd.Series:
    """Clean the facility number (CCN).

    Removes spaces and a trailing '.0' (region 1 ids are stored as decimals in
    some files) and pads with zeros to six characters. Empty values become NA.
    """
    out = s.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    out = out.mask(out.isin(["", "nan", "None", "<NA>"]))
    return out.str.zfill(6)


def clean_tag(s: pd.Series) -> pd.Series:
    """'F0689', 'F689', '0689', '689.0' -> '689'."""
    out = s.astype("string").str.strip().str.upper()
    out = out.str.replace(r"\.0$", "", regex=True).str.replace("F", "", regex=False)
    return out.str.lstrip("0")


def find_col(df: pd.DataFrame, candidates, required=True, what=""):
    """Return the first column of df whose (snake case) name matches a candidate.

    Candidates are exact names first, then regular expressions.
    """
    cols = list(df.columns)
    for c in candidates:
        if c in cols:
            return c
    for c in candidates:
        for col in cols:
            if re.fullmatch(c, col):
                return col
    if required:
        sys.exit(f"ERROR: could not find column for {what or candidates}.\n"
                 f"Columns in file: {cols}")
    return None


CCN_CANDIDATES = ["ccn", "facility_id", "federal_provider_number", "provider_id", "prvdr_id",
                  "cms_certification_number_ccn", "prvdr_num", r".*ccn.*", r".*certification_number.*"]


def find_raw(key: str) -> Path:
    hits = []
    for pat in RAW_FILES[key]:
        hits += sorted(RAW.glob(pat))
    hits = list(dict.fromkeys(hits))
    if not hits:
        sys.exit(f"ERROR: no file for '{key}' in {RAW}. Expected a name like {RAW_FILES[key][0]}. "
                 f"See README, step 1.")
    if len(hits) > 1:
        print(f"WARNING: several files for '{key}', using the newest name: {hits[-1].name}")
    return hits[-1]


def to_numeric_where_possible(df: pd.DataFrame, skip=()) -> pd.DataFrame:
    """Convert text columns to numbers when at least 95% of the non-empty values parse.

    CMS writes suppressed small counts as '*' or blank; those become NaN.
    """
    df = df.copy()
    for c in df.columns:
        if c in skip:
            continue
        if df[c].dtype == object or str(df[c].dtype) in ("string", "str"):
            raw = df[c].astype("string").str.strip().str.replace(",", "", regex=False)
            suppressed = raw.isin(SUPPRESSED) | raw.str.startswith("<", na=False)
            raw = raw.mask(suppressed)
            nonempty = raw.notna() & (raw != "")
            if nonempty.sum() == 0:
                continue
            num = pd.to_numeric(raw, errors="coerce")
            if num[nonempty].notna().mean() >= 0.95:
                df[c] = num
    return df


def log_rate(name: str, num: float, den: float, note: str = "", expected: str = ""):
    """Print a match rate and append it to logs/match_rates.csv with today's date."""
    LOGS.mkdir(parents=True, exist_ok=True)
    rate = (num / den) if den else float("nan")
    print(f"  {name}: {int(num):,} / {int(den):,} = {rate:.1%}" + (f"  (expected {expected})" if expected else ""))
    path = LOGS / "match_rates.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "check", "matched", "total", "rate", "expected", "note"])
        w.writerow([dt.datetime.now().strftime("%Y-%m-%d %H:%M"), name, int(num), int(den),
                    f"{rate:.4f}", expected, note])


def log_count(name: str, value, note: str = ""):
    """Print a single number and append it to logs/counts.csv with today's date."""
    LOGS.mkdir(parents=True, exist_ok=True)
    print(f"  {name}: {value:,}" if isinstance(value, (int, float)) else f"  {name}: {value}")
    path = LOGS / "counts.csv"
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "count", "value", "note"])
        w.writerow([dt.datetime.now().strftime("%Y-%m-%d %H:%M"), name, value, note])


def text_to_string(df: pd.DataFrame) -> pd.DataFrame:
    """Cast mixed-type object columns to string so parquet writing does not fail."""
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype("string")
    return df
