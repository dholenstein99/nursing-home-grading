"""Shared rules for the language model step: report selection, hiding grade words, fact form.

Used by 07_select_reports.py, 08_handcheck_sample.py and the model scripts, so every step
uses exactly the same rules.
"""
import re

from common import WORK_DIR

LM = WORK_DIR / "lm"                 # selection, model answers, costs (stay on your computer)
HANDCHECK = WORK_DIR / "handcheck"   # hand check files

LM_TAGS = ["689", "686", "760"]      # falls and accidents, pressure ulcers, medication errors
FROM_YEAR = 2023

# ---------- selection: the report describes an injury or outcome that happened ----------
# A report is selected if at least one sentence names an injury or outcome (TERM), contains a
# word showing it happened (EV) and no word pointing to a risk, negation or earlier event (NEG).
# The rule never looks at the grade.
TERM = re.compile(
    r"fractur|injur|lacerat|skin tear|bruis|contusion|hematoma|abrasion|dislocat|sutur|\bburn"
    r"|pressure ulcer|pressure injur|stage (?:2|3|4|ii|iii|iv)\b|unstageable|deep tissue"
    r"|hypoglyc|bleed|hemorrhag|overdos|toxicit|naloxone|narcan|sepsis|infection|chok|aspirat|hypotherm"
    r"|hospital|emergency (?:room|department)|expired|\bdied\b", re.I)
EV = re.compile(
    r"sustain|result|caus|x-?ray|reveal|confirm|diagnos|develop|transferr|sent (?:out )?to|admitted to"
    r"|expired|died|observed|noted|identified|acquired|worsen|required", re.I)
NEG = re.compile(
    r"\bno\b|\bnot\b|without|negative|risk|potential|prevent|history of|prior to admission|on admission"
    r"|upon admission|may\b|could|would", re.I)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|<BR/>")


def describes_outcome(text: str) -> bool:
    for s in SENT_SPLIT.split(text or ""):
        if TERM.search(s) and EV.search(s) and not NEG.search(s):
            return True
    return False


# ---------- hiding the grade ----------
# Sentences that name the grade or the enforcement that follows from it are removed completely
# (no placeholder, so the model cannot see that something was removed). Every sentence with the word
# "harm" or "jeopardy" goes, because inspectors use them to state the grade ("which constitutes harm").
GRADE_WORDS = re.compile(
    r"\bharm(?:s|ed)?\b|jeopardy|\bIJ\b"
    r"|scope and severity|scope/severity|severity level|\b[Ss]/[Ss]\b|\b(?:level|severity|scope) [A-L]\b"
    r"|substandard quality of care|\bSQC\b|past non-?compliance|removal plan|abate|jeopardy template"
    r"|likelihood of serious|serious (?:injury, )?(?:harm|impairment)", re.I)


def hide_grade(text: str):
    """Return (text without grade sentences, number of sentences removed).

    Line breaks (<BR/> in the CMS text) are kept as new lines so the text stays readable.
    """
    lines_out, removed = [], 0
    for line in (text or "").split("<BR/>"):
        parts = [p for p in re.split(r"(?<=[.!?])\s+", line) if p.strip()]
        keep = [p.strip() for p in parts if not GRADE_WORDS.search(p)]
        removed += len(parts) - len(keep)
        if keep:
            lines_out.append(" ".join(keep))
    return "\n".join(lines_out), removed


# ---------- fact form ----------
INJURY_TYPES = ["fracture", "head injury", "infection or sepsis", "pressure ulcer", "medication harm", "burn",
                "skin tear, laceration or abrasion", "bruise", "other", "none"]
BODY_PARTS = ["hip", "leg", "arm or shoulder", "head or face", "spine or ribs", "sacrum or buttocks",
              "heel or foot", "multiple", "other", "not applicable", "none"]
YES_NO = ["yes", "no", "unclear"]

FACT_FORM = [
    ("injury_type", INJURY_TYPES,
     "The injury the resident suffered from the event described. If there are several, take the one that comes "
     "first in this list. head injury includes brain bleed, hematoma on the head and concussion. medication harm "
     "includes bleeding, low or high blood sugar, overdose and oversedation. other includes dislocation, choking "
     "and hypothermia. none if the report describes no injury."),
    ("body_part", BODY_PARTS,
     "Where this injury is. not applicable if there is an injury without a body location (for example sepsis or "
     "low blood sugar). none if there is no injury."),
    ("fracture", YES_NO,
     "yes if the event described caused a new fracture that was confirmed (x-ray, diagnosis) or is clearly "
     "stated. Not a fracture from before, a suspected fracture that was not confirmed, or a risk of fracture."),
    ("hospital", YES_NO,
     "yes if the resident went to the emergency room or was admitted to a hospital because of the event."),
    ("death", YES_NO,
     "yes if the resident died and the report links the death to the event."),
    ("care_failure", YES_NO,
     "yes if the report links the injury or outcome to something staff did or failed to do (for example the care "
     "plan was not followed, a transfer was done by one person instead of two, an alarm was off). Every citation "
     "is a deficiency, so the question is not whether there was a deficiency but whether it caused the injury."),
]
