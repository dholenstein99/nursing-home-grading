"""Step 10: the language model reads all selected reports and WS1 builds analysis_sample.parquet.

Model: DeepSeek Flash (decision of 10 Oct 2026, see the change log of the analysis plan), with the same
prompt, the same rules and the same settings as in the model test (reasoning off, temperature 0).

Commands (run from the repository root):
  python ws1_data/10_extract_facts.py run      read all reports of the selection (about 30 minutes); run again to retry failures
  python ws1_data/10_extract_facts.py build    build analysis_sample.parquet and save it into handover/

Needs WORK_DIR/lm/selection.parquet (step 7) and DEEPSEEK_API_KEY in config_local.py.
Output:
  WORK_DIR/lm/main_run/ds-flash.jsonl   every answer with model name, tokens and time (keep it)
  WORK_DIR/lm/main_run/prompt.txt       the exact prompt used
  handover/analysis_sample.parquet      one row per selected report: all test set columns, the fact columns,
                                        same_harm_group and lenient (lenient only for G1 and G2 reports)
"""
import datetime as dt
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from common import HARM_LETTERS, OUT, log_count, log_rate, text_to_string  # noqa: E402  (puts the repository root on the path)
import config_local  # noqa: E402
from config import save_handover  # noqa: E402
from lm_common import FIELDS, LM, system_prompt, validate  # noqa: E402

MODEL = "deepseek-flash"
PRICE = dict(inp=0.30, hit=0.006, out=1.20)  # dollars per million tokens at peak; outside peak hours half
RUN = LM / "main_run"
ANSWERS = RUN / "ds-flash.jsonl"
MAX_TOKENS = 800
WORKERS = 32
_lock = threading.Lock()


def key():
    k = getattr(config_local, "DEEPSEEK_API_KEY", None) or os.environ.get("DEEPSEEK_API_KEY")
    if not k:
        sys.exit('DEEPSEEK_API_KEY is missing. Add the line DEEPSEEK_API_KEY = "..." to config_local.py.')
    return k


def peak(t):
    return t.weekday() < 5 and (1 <= t.hour < 4 or 6 <= t.hour < 10)


def done_ids():
    ok = set()
    if ANSWERS.exists():
        for line in ANSWERS.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("ok"):
                ok.add(r["rid"])
    return ok


def rid_of(df):
    return df.ccn.astype(str) + "|" + df.eventid.astype(str) + "|" + df.tag.astype(str)


def run():
    from openai import OpenAI
    client = OpenAI(api_key=key(), base_url="https://api.deepseek.com")
    sel = pd.read_parquet(LM / "selection.parquet")
    sel["rid"] = rid_of(sel)
    todo = sel[~sel.rid.isin(done_ids())]
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "prompt.txt").write_text(system_prompt(), encoding="utf-8")
    if todo.empty:
        print("All reports are done. Next: python ws1_data/10_extract_facts.py build")
        return
    est = (todo.len_hidden.sum() / 4 + len(todo) * len(system_prompt()) / 4) / 1e6 * PRICE["inp"] + len(todo) * 120 / 1e6 * PRICE["out"]
    now = dt.datetime.now(dt.timezone.utc)
    print(f"{len(todo):,} reports to read. Estimated cost {est if peak(now) else est / 2:.2f} dollars"
          f"{' (peak hours: twice the price)' if peak(now) else ' (outside peak hours)'}.")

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
                            hit_tok=getattr(u, "prompt_cache_hit_tokens", 0) or 0,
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
                print(f"  {i:,}/{len(futs):,} done, {fail} failed, {(time.time() - t0) / 60:.0f} min")
    print(f"Finished: {ok:,} ok, {fail} failed. Run the same command again to retry the failed ones, then: build")


def build():
    sel = pd.read_parquet(LM / "selection.parquet", columns=["ccn", "eventid", "tag", "n_hidden"])
    sel["rid"] = rid_of(sel)
    rows, cost = {}, 0.0
    for line in ANSWERS.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("ok"):
            rows[r["rid"]] = r
    for r in rows.values():
        f = 1 if peak(dt.datetime.fromisoformat(r["ts"])) else 0.5
        miss = r["in_tok"] - r.get("hit_tok", 0)
        cost += (miss * PRICE["inp"] + r.get("hit_tok", 0) * PRICE["hit"] + r["out_tok"] * PRICE["out"]) / 1e6 * f
    facts = pd.DataFrame([{"rid": k, **{f"fact_{f}": v["answer"][f] for f in FIELDS},
                           "fact_evidence": v["answer"]["evidence"], "lm_model": v["model"], "lm_time": v["ts"]}
                          for k, v in rows.items()])

    t = pd.read_parquet(OUT / "report_texts.parquet")
    t["rid"] = rid_of(t)
    t = t[t.rid.isin(sel.rid)].drop(columns=["src_file", "src_row"], errors="ignore")
    t["harm"] = t.sev.isin(HARM_LETTERS)
    ins = pd.read_parquet(OUT / "inspections.parquet")
    ins = ins[ins.source == "fsd"][["ccn", "eventid", "n_citations", "n_harm", "any_harm", "worst_sev",
                                    "survey_type", "in_penalty_window", "n_penalties", "has_fine",
                                    "fine_total", "has_payment_denial"]]
    fac = pd.read_parquet(OUT / "facilities.parquet")
    a = t.merge(ins, on=["ccn", "eventid"], how="left").merge(fac, on="ccn", how="left")
    a["has_provider_info"] = a.has_provider_info.astype("boolean").fillna(False)
    a["has_resident_data"] = a.has_resident_data.astype("boolean").fillna(False)
    a = a.merge(facts, on="rid", how="left").merge(sel[["rid", "n_hidden"]].rename(columns={"n_hidden": "lm_sentences_hidden"}),
                                                   on="rid", how="left")

    # same harm groups from the facts only (analysis plan, section 2)
    g1 = (a.fact_fracture == "yes") & (a.fact_care_failure == "yes")
    g2 = (a.fact_hospital == "yes") & (a.fact_care_failure == "yes") & (a.fact_fracture != "yes")
    a["same_harm_group"] = pd.Series("none", index=a.index).mask(g1, "G1").mask(g2 & ~g1, "G2")
    a.loc[a.fact_fracture.isna(), "same_harm_group"] = pd.NA
    a["fact_any_unclear"] = (a[[f"fact_{f}" for f in ["fracture", "hospital", "death", "care_failure"]]] == "unclear").any(axis=1)
    # lenient: same harm (G1 or G2) but grade A to F; empty for all other reports
    a["lenient"] = (~a.harm).astype("boolean").where(a.same_harm_group.isin(["G1", "G2"]).fillna(False), pd.NA)

    front = ["ccn", "state", "eventid", "inspection_date", "year", "tag", "sev", "harm", "lenient", "same_harm_group",
             "is_standard", "is_complaint", "len"]
    fact_cols = [f"fact_{f}" for f in FIELDS] + ["fact_any_unclear", "fact_evidence", "lm_model", "lm_time", "lm_sentences_hidden"]
    rest = [c for c in a.columns if c not in front + fact_cols + ["text", "rid"]]
    a = a[front + fact_cols + rest + ["text"]].sort_values(["state", "ccn", "eventid", "tag"]).reset_index(drop=True)
    save_handover(text_to_string(a), "analysis_sample")

    print("\nanalysis_sample.parquet")
    log_count("Analysis sample rows (selection)", len(a))
    log_rate("Analysis sample rows with facts from the language model", int(a.fact_fracture.notna().sum()), len(a), "target at least 95%")
    for g in ["G1", "G2", "none"]:
        log_count(f"Analysis sample same_harm_group = {g}", int((a.same_harm_group == g).sum()))
    log_rate("Analysis sample rows with an unclear fact", int(a.fact_any_unclear.sum()), len(a))
    log_count("Language model main run cost (dollars)", round(cost, 2))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "run":
        return run()
    if cmd == "build":
        return build()
    sys.exit(__doc__)


if __name__ == "__main__":
    main()
