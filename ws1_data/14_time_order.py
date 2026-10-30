"""Step 14: does the cited deficiency come before the injury, or is the injury only history?

The audit hand check (step 13) showed that most G1 reports graded below G share one pattern: a fall with a
fracture happens, a measure is introduced afterwards (fall mat, alarm, reacher), and the inspection weeks later
finds that this measure is missing. The fracture is only history in the report; the cited deficiency did not
cause it, so a grade below G is correct under the CMS definition of actual harm. The fact form of step 10 does
not separate these cases well (care_failure is its weakest field).

This step asks the model one extra question for all G1 and G2 reports, with the same model and settings as
step 10 (DeepSeek Flash, reasoning off, temperature 0, grade sentences hidden). It is a robustness check added
after the hand check (change log); analysis_sample.parquet is not changed.

Commands (run from the repository root):
  python ws1_data/14_time_order.py test    the hand checked audit cases only (step 13), compared with the hand answers
  python ws1_data/14_time_order.py run     all G1 and G2 reports; run again to retry failures
  python ws1_data/14_time_order.py build   save handover/time_order.parquet and print the summary

Output:
  WORK_DIR/lm/time_order/answers_v2.jsonl  every answer with model name, tokens and time (keep it)
  WORK_DIR/lm/time_order/prompt.txt      the exact prompt used
  WORK_DIR/lm/time_order/test_result.csv hand answers next to the model answer (test)
  handover/time_order.parquet            ccn, eventid, tag, link (linked / history / unclear), evidence
"""
import datetime as dt
import importlib.util
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from common import WORK_DIR  # noqa: E402  (puts the repository root on the path)
from config import load_handover, save_handover  # noqa: E402
from lm_common import LM, SEVERAL_RESIDENTS  # noqa: E402

MODEL = "deepseek-flash"
PRICE = dict(inp=0.30, out=1.20)  # dollars per million tokens at peak; outside peak hours half
RUN = LM / "time_order"
VERSION = 2  # 1: first prompt (test only); 2: with dates of injury and failure
ANSWERS = RUN / f"answers_v{VERSION}.jsonl"
MAX_TOKENS = 500
WORKERS = 32
LINKS = ["linked", "history", "unclear"]
HAND = [  # hand checked audit cases: key file, answers file
    (LM / "audit_key.parquet", WORK_DIR.parent.parent / "HandCheck" / "AuditCheck_Answers.xlsx"),
    (WORK_DIR / "audit" / "check2" / "audit_key2.parquet", WORK_DIR / "audit" / "check2" / "AuditCheck2_Answers.xlsx"),
]
_lock = threading.Lock()


def step10():
    spec = importlib.util.spec_from_file_location("step10", Path(__file__).with_name("10_extract_facts.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def system_prompt() -> str:
    return "\n".join([
        "You read the narrative of a citation from a US nursing home inspection report (CMS Form 2567).",
        "The resident had an injury or outcome, for example a fracture, an emergency room visit or a hospital stay.",
        "Your only task: say how the deficiency cited in this report relates in time to that injury.",
        "Record facts only, as written in the report. Do not judge how serious the citation is and do not guess a grade.",
        "",
        "Rules:",
        f"- {SEVERAL_RESIDENTS}",
        "- If the report describes several events, look at the event that caused the most serious injury.",
        "- Use unclear when the report does not make the order clear. Do not guess.",
        "",
        "Fields:",
        "- injury_date: the date of the injury as written in the report, or unknown.",
        "- failure_date: the date of the cited failure as written in the report (for example the date a surveyor "
        "observed it or a staff member described it), or unknown.",
        '- link, one of "linked" | "history" | "unclear":',
        "  linked: the failure the citation is about existed before or at the time of the injury and the report "
        "links it to how the injury happened (for example a transfer done by one person instead of two, an alarm "
        "that was off at the time of the fall, a care plan measure already in place before the fall that was not "
        "followed at the time of the fall). Also linked: a failure after the injury that the report says made it "
        "worse (for example a delayed transfer to hospital that caused more pain or a worse outcome).",
        "  history: the injury happened first and the cited failure is only about what came later, and the report "
        "does not say it made the injury worse. Typical: a measure introduced after the fall (fall mat, alarm, "
        "low bed, reacher, footwear) was found missing days, weeks or months later; a late or missing assessment, "
        "monitoring, notification or documentation after the injury; a later fall without injury. The injury is "
        "then only background or history in the report.",
        "  Important: a surveyor observation during the inspection that a measure is missing shows the failure at "
        "that later date, not at the time of the injury. A measure that was added in response to the fall cannot "
        "have prevented that fall. Answer linked only if the report says the failure existed or happened at the "
        "time of the injury.",
        "  If the report cites both a failure at the time of the injury and later failures, answer linked.",
        "- injury: copy the sentence that describes the injury (at most 300 characters).",
        "- failure: copy the sentence that best shows the cited failure and when it happened (at most 300 characters).",
        "",
        "Answer with a json object and nothing else, for example:",
        '{"injury_date": "3/2/25", "failure_date": "4/15/25", "link": "history", "injury": "On 3/2/25 Resident #4 fell in her room and sustained a left wrist fracture.", '
        '"failure": "On 4/15/25 at 10:20 AM Resident #4 was observed in bed without the floor mat that was added '
        'to the care plan on 3/3/25."}',
    ])


def validate(answer):
    if not isinstance(answer, dict):
        return None, "answer is not a json object"
    link = str(answer.get("link", "")).strip().lower()
    if link not in LINKS:
        return None, f"invalid value for link: {answer.get('link')!r}"
    return dict(link=link, injury_date=str(answer.get("injury_date", ""))[:40],
                failure_date=str(answer.get("failure_date", ""))[:40], injury=str(answer.get("injury", ""))[:400],
                failure=str(answer.get("failure", ""))[:400]), None


def g1g2():
    a = load_handover("analysis_sample", columns=["ccn", "eventid", "tag", "same_harm_group"])
    a = a[a.same_harm_group.isin(["G1", "G2"])]
    c = step10().candidates()
    a["rid"] = a.ccn.astype(str) + "|" + a.eventid.astype(str) + "|" + a.tag.astype(str)
    return c[c.rid.isin(set(a.rid))]


def hand_cases():
    rows = []
    for key, answers in HAND:
        if not (key.exists() and answers.exists()):
            print(f"Skipped (missing): {key.name} or {answers.name}")
            continue
        k = pd.read_parquet(key)
        h = pd.read_excel(answers, sheet_name="Answers", dtype=str)
        h["harm_correct"] = h.harm_correct.fillna("").str.strip().str.lower()
        m = k.merge(h[["hc_id", "harm_correct"] + [c for c in ["reason", "note"] if c in h]], on="hc_id")
        m["set"] = key.stem
        m = m[m.harm_correct.isin(["yes", "no", "unclear"])]  # set 2: only the cases that were read
        rows.append(m)
    m = pd.concat(rows, ignore_index=True)
    m["rid"] = m.ccn.astype(str) + "|" + m.eventid.astype(str) + "|" + m.tag.astype(str)
    return m


def done_ids():
    ok = set()
    if ANSWERS.exists():
        for line in ANSWERS.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("ok"):
                ok.add(r["rid"])
    return ok


def ask(todo):
    from openai import OpenAI
    client = OpenAI(api_key=step10().key(), base_url="https://api.deepseek.com")
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "prompt.txt").write_text(system_prompt(), encoding="utf-8")
    todo = todo[~todo.rid.isin(done_ids())]
    if todo.empty:
        print("All reports are done.")
        return
    est = (todo.len_hidden.sum() / 4 + len(todo) * len(system_prompt()) / 4) / 1e6 * PRICE["inp"] \
        + len(todo) * 150 / 1e6 * PRICE["out"]
    print(f"{len(todo):,} reports to read, estimated cost at most {est:.2f} dollars.", flush=True)

    def one(r):
        last = ""
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=MODEL, temperature=0, max_tokens=MAX_TOKENS,
                    response_format={"type": "json_object"},
                    extra_body={"thinking": {"type": "disabled"}},
                    messages=[{"role": "system", "content": system_prompt()},
                              {"role": "user", "content": f"Report:\n\n{r.text_hidden}"}])
                txt = resp.choices[0].message.content or ""
                try:
                    ans, err = validate(json.loads(txt))
                except json.JSONDecodeError:
                    ans, err = None, "no valid json"
                u = resp.usage
                return dict(rid=r.rid, ok=err is None, answer=ans, error=err, model=resp.model,
                            in_tok=u.prompt_tokens, out_tok=u.completion_tokens,
                            ts=dt.datetime.now(dt.timezone.utc).isoformat())
            except Exception as e:  # noqa: BLE001
                last = str(e)[:300]
                time.sleep(5 * (attempt + 1) + random.random())
        return dict(rid=r.rid, ok=False, error=last, ts=dt.datetime.now(dt.timezone.utc).isoformat())

    ok = fail = 0
    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(one, r) for r in todo.itertuples()]
        for i, f in enumerate(as_completed(futs), 1):
            rec = f.result()
            with _lock, open(ANSWERS, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ok += rec["ok"]
            fail += not rec["ok"]
            if i % 500 == 0 or i == len(futs):
                print(f"  {i:,}/{len(futs):,} done, {fail} failed, {(time.time() - t0) / 60:.0f} min", flush=True)
    print(f"Finished: {ok:,} ok, {fail} failed.")


def answers():
    recs = [json.loads(x) for x in ANSWERS.read_text(encoding="utf-8").splitlines()]
    recs = [r for r in recs if r.get("ok")]
    d = pd.DataFrame([dict(rid=r["rid"], **r["answer"], in_tok=r["in_tok"], out_tok=r["out_tok"]) for r in recs])
    return d.drop_duplicates("rid", keep="last")


def test():
    h = hand_cases()
    c = step10().candidates()
    ask(c[c.rid.isin(set(h.rid))])
    m = h.merge(answers(), on="rid", how="left")
    m.drop(columns=["in_tok", "out_tok"]).to_csv(RUN / f"test_result_v{VERSION}.csv", index=False)
    print("\nHand answer (rows) against model answer (columns):")
    print(pd.crosstab([m.flagged.map({True: "flagged", False: "control"}), m.harm_correct], m.link, margins=True))


def build():
    d = answers()
    t = g1g2()[["rid", "ccn", "eventid", "tag"]].merge(d, on="rid", how="left")
    missing = t.link.isna().sum()
    if missing:
        sys.exit(f"{missing} reports have no answer yet. Run: python ws1_data/14_time_order.py run")
    save_handover(t[["ccn", "eventid", "tag", "link", "injury_date", "failure_date", "injury", "failure"]], "time_order")
    cost = (d.in_tok.sum() * PRICE["inp"] + d.out_tok.sum() * PRICE["out"]) / 1e6
    print(f"{len(t):,} G1/G2 reports. link: {t.link.value_counts().to_dict()}. Cost at most {cost:.2f} dollars.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "test":
        test()
    elif cmd == "run":
        ask(g1g2())
    elif cmd == "build":
        build()
    else:
        sys.exit(__doc__)
