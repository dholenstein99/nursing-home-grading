"""WS4 Consequences and policies: shared paths and helpers for all WS4 scripts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

# Figures and tables for the thesis (Teams), next to the WS4 workstream folder (same pattern as WS3).
RESULTS_DIR = config.DATA_DIR.parent / "06 Workstreams" / "WS4_Consequences_and_Policies" / "WS4 results"

# CMS revised surveyor guidance for nursing homes (QSO-25-14-NH, revised 10 Mar 2025).
CMS_GUIDANCE_DATE = "2025-04-28"
CMS_GUIDANCE_SOURCE = ("CMS memo QSO-25-14-NH (revised 2025-03-10), "
                       "https://www.cms.gov/files/document/qso-25-14-nh-revised-2025-03-10.pdf: "
                       "implementation moved from 24 Mar 2025 to 28 Apr 2025; same date for all states")

US_TERRITORIES = {"PR", "GU", "VI", "MP", "AS"}


def results_dir():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR
