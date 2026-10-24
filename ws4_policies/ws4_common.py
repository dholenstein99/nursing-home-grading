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

# CMS regions (the ten HHS regions used by CMS regional offices). Used as a control in a P2 check.
CMS_REGION = {
    1: ["CT", "ME", "MA", "NH", "RI", "VT"],
    2: ["NJ", "NY"],
    3: ["DE", "DC", "MD", "PA", "VA", "WV"],
    4: ["AL", "FL", "GA", "KY", "MS", "NC", "SC", "TN"],
    5: ["IL", "IN", "MI", "MN", "OH", "WI"],
    6: ["AR", "LA", "NM", "OK", "TX"],
    7: ["IA", "KS", "MO", "NE"],
    8: ["CO", "MT", "ND", "SD", "UT", "WY"],
    9: ["AZ", "CA", "HI", "NV"],
    10: ["AK", "ID", "OR", "WA"],
}
STATE_TO_REGION = {s: r for r, states in CMS_REGION.items() for s in states}
