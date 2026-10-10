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
                "skin tear or laceration", "bruise", "other", "none"]
BODY_PARTS = ["hip", "leg", "arm or shoulder", "head or face", "spine or ribs", "sacrum or buttocks",
              "heel or foot", "multiple", "other", "not applicable", "none"]
YES_NO = ["yes", "no", "unclear"]

FACT_FORM = [
    ("injury_type", INJURY_TYPES,
     "The injury the resident suffered from the event described. If there are several, take the one that comes "
     "first in this list. head injury includes brain bleed, hematoma on the head and concussion. medication harm "
     "is any harmful effect of a medication error on the resident, including a wrong or missed dose: for example "
     "bleeding, low or high blood sugar, overdose, oversedation, withdrawal, or a worsening of the treated condition "
     "(such as seizures, pain or psychiatric symptoms) that the report links to the error. A medication error "
     "without a described effect on the resident is none. skin tear or laceration includes abrasions. other "
     "includes dislocation, choking and hypothermia. none if the report describes no injury."),
    ("body_part", BODY_PARTS,
     "Where this injury is. not applicable if there is an injury without a body location (for example sepsis, "
     "low blood sugar or a medication effect). none if there is no injury."),
    ("fracture", YES_NO,
     "yes if the event described caused a new fracture that was confirmed (x-ray, diagnosis) or is clearly "
     "stated. Not a fracture from before, a suspected fracture that was not confirmed, or a risk of fracture."),
    ("hospital", YES_NO,
     "yes if the resident went to the emergency room or was admitted to a hospital because of the event or its "
     "consequences. No if the resident was in hospital for another reason (the injury was only found or treated "
     "there along the way) or was sent only for something practical such as a new IV line."),
    ("death", YES_NO,
     "yes if the resident died and the report links the death to the event."),
    ("care_failure", YES_NO,
     "yes if the report links the injury or outcome to something staff did or failed to do (for example the care "
     "plan was not followed, a transfer was done by one person instead of two, an alarm was off). Every citation "
     "is a deficiency, so the question is not whether there was a deficiency but whether it caused the injury. "
     "If the injury existed before (for example a pressure ulcer present on admission), answer yes only if the "
     "report says the failure made it worse or caused a new injury; otherwise no. "
     "Answer no if the report describes no injury and no hospital stay or death."),
]


SEVERAL_RESIDENTS = ("If the report describes several residents, answer for the resident with the most serious "
                     "injury (the injury type that comes first in the list).")
UNCLEAR = "Use unclear when the report does not say it clearly. Do not guess."
FIELDS = [f for f, _, _ in FACT_FORM]


def system_prompt() -> str:
    """Instructions for the model. The same text for every model and every report."""
    lines = [
        "You read the narrative of a citation from a US nursing home inspection report (CMS Form 2567).",
        "Fill in a fact form about what happened to the resident. Record facts only, as written in the report.",
        "Do not judge how serious the citation is and do not guess a grade.",
        "",
        "Rules:",
        f"- {SEVERAL_RESIDENTS}",
        f"- {UNCLEAR}",
        "- Use only the allowed values, written exactly as below.",
        "",
        "Fields:",
    ]
    for field, values, text in FACT_FORM:
        allowed = " | ".join(f'"{v}"' for v in values)
        lines.append(f"- {field}, one of {allowed}: {text}")
    lines.append("- evidence: copy the one sentence from the report that best supports injury_type and care_failure "
                 "(at most 300 characters).")
    lines += ["", "Answer with a json object and nothing else, for example:",
              '{"injury_type": "fracture", "body_part": "hip", "fracture": "yes", "hospital": "yes", '
              '"death": "no", "care_failure": "yes", "evidence": "Resident #1 fell during a one-person '
              'transfer and sustained a right hip fracture."}']
    return "\n".join(lines)


def json_schema() -> dict:
    props = {f: {"type": "string", "enum": v} for f, v, _ in FACT_FORM}
    props["evidence"] = {"type": "string"}
    return {"type": "object", "properties": props, "required": FIELDS + ["evidence"]}


def validate(answer: dict):
    """Return (clean answer, error or None). Values are lower-cased and checked against the allowed values."""
    if not isinstance(answer, dict):
        return None, "answer is not a json object"
    out = {}
    for field, values, _ in FACT_FORM:
        v = str(answer.get(field, "")).strip().lower()
        if v not in values:
            return None, f"invalid value for {field}: {answer.get(field)!r}"
        out[field] = v
    # Rule of the fact form, applied the same way to every model: without an injury, hospital stay or
    # death there is nothing a care failure could have caused.
    if out["injury_type"] == "none" and out["hospital"] != "yes" and out["death"] != "yes":
        out["care_failure"] = "no"
    out["evidence"] = str(answer.get("evidence", ""))[:500]
    return out, None
