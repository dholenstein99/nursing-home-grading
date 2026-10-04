"""Example: load the test set. Run from the repository root: python ws2_differences/00_example_load.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load_testset, load_handover, save_handover  # noqa: E402

ts = load_testset(columns=["ccn", "state", "sev", "harm", "lenient", "is_standard", "is_complaint", "len", "year"])
print(ts.shape)
print(ts.head())
