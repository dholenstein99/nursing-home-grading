"""Step 0: check Python packages and that the CMS downloads are in place.

    python ws1_data/00_check_setup.py
"""
import importlib
import sys

from common import FSD, RAW, RAW_FILES

ok = True
print("Python", sys.version.split()[0])
for pkg in ["pandas", "numpy", "pyarrow", "python_calamine"]:
    try:
        m = importlib.import_module(pkg)
        print(f"  ok  {pkg} {getattr(m, '__version__', '')}")
    except ImportError:
        ok = False
        print(f"  MISSING  {pkg}  ->  pip install -r requirements.txt")

xlsx = sorted(FSD.rglob("*.xlsx"))
parq = sorted(FSD.rglob("*.parquet"))
print(f"\nFSD folder {FSD}: {len(xlsx)} .xlsx, {len(parq)} .parquet (expected 11)")
if not xlsx and not parq:
    ok = False
for key, pats in RAW_FILES.items():
    hits = sorted({p for pat in pats for p in RAW.glob(pat)})
    print(f"  {'ok' if hits else 'MISSING'}  {key}: {', '.join(h.name for h in hits) or 'expected e.g. ' + pats[0]}")
    ok &= bool(hits)

print("\nAll set." if ok else "\nSomething is missing, see above and README step 1.")
sys.exit(0 if ok else 1)
