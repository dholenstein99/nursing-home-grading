"""Run the whole WS1 pipeline in order. Stops at the first error.

    python ws1_data/run_all.py
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["00_check_setup.py", "01_convert_fsd.py", "02_extract.py", "03_prepare_cms.py",
         "04_build_shared.py", "05_testset.py", "06_column_guide.py"]

for s in STEPS:
    print(f"\n===== {s} =====")
    t = time.time()
    r = subprocess.run([sys.executable, str(HERE / s)], cwd=HERE)
    if r.returncode != 0:
        sys.exit(f"\nStopped: {s} failed. Fix the problem and run again (finished steps are kept).")
    print(f"({time.time() - t:.0f}s)")
print("\nAll steps done. Match rates: logs/match_rates.csv, counts: logs/counts.csv, columns: COLUMNS.md")
