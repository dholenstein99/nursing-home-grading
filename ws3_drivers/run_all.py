"""Run every WS3 step in order: main analyses first, then the checks of the analysis plan (step 9).

Run from the repository root:
    python ws3_drivers/run_all.py              # test set: steps 1 to 4 (checks need the full data)
    python ws3_drivers/run_all.py --data full  # full data: steps 1 to 4, all checks and the bias figure

Every step prints its numbers; tables and figures go to Teams 06 Workstreams/WS3_Drivers/WS3 results.
Only the main Model B run writes the hand-over file bias_result_<test|full>.parquet.
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["test", "full"], default="test")
    args = ap.parse_args()

    steps = [
        ["01_coverage.py"],
        ["02_model_a.py"],
        ["03_model_b.py"],
        ["04_county_census.py"],
    ]
    if args.data == "full":
        steps += [
            ["02_model_a.py", "--settings", "deeper"],
            ["02_model_a.py", "--settings", "shallower"],
            ["03_model_b.py", "--check", "no_unclear"],
            ["03_model_b.py", "--check", "rule_only"],
            ["03_model_b.py", "--check", "no_staffing"],
            ["03_model_b.py", "--group", "G2"],
            ["05_figure_bias.py"],
        ]
    for step in steps:
        cmd = [sys.executable, str(HERE / step[0]), "--data", args.data] + step[1:]
        print("\n" + "=" * 100 + "\n" + " ".join(["python", f"ws3_drivers/{step[0]}", "--data", args.data] + step[1:])
              + "\n" + "=" * 100, flush=True)
        if subprocess.run(cmd).returncode != 0:
            sys.exit(f"Step failed: {' '.join(step)}. Fix it and run again.")
    print("\nAll WS3 steps done.")


if __name__ == "__main__":
    main()
