"""Prints the columns of the shared files needed to rebuild the CMS star rating (7a). Run from the repo root."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load, WORK_DIR  # noqa: E402

out = []
for name in ["citations", "inspections", "facilities"]:
    df = load(name)
    out.append(f"=== {name}: {df.shape[0]} rows, {df.shape[1]} columns")
    for c in df.columns:
        out.append(f"  {c}  [{df[c].dtype}]  e.g. {df[c].dropna().iloc[0] if df[c].notna().any() else 'all missing'}")
    out.append("")
path = Path(WORK_DIR) / "ws2_results" / "star_data_columns.txt"
path.write_text("\n".join(str(x)[:200] for x in out), encoding="utf-8")
print("\n".join(str(x)[:200] for x in out))
print("\nSaved", path)
