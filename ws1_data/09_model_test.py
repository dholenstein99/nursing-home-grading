"""Step 9: test four language models on the same reports and compare quality and cost.

Models: Claude Haiku 4.5, Claude Sonnet 5.5 (Anthropic, Batch API at half price),
DeepSeek Flash and DeepSeek V4 Pro (DeepSeek, run outside peak hours to pay half).

Test sample (the same for every model, about 1,330 reports):
  auc        1,000 random reports from the selection: within-state check score (AUC)
  testset      200 reports from the test set (falls with fracture): every one should give fracture = yes
  negative     100 left-out reports without any injury word: should give injury_type = none
  handcheck     30 reports of the hand check: compared with your answers in HandCheck_Answers.xlsx

Commands (run from the repository root):
  python ws1_data/09_model_test.py prepare                 build the test sample and print a cost estimate
  python ws1_data/09_model_test.py run haiku --limit 5     quick test with 5 reports (checks key and output)
  python ws1_data/09_model_test.py run haiku               full test sample (Claude: batch, finishes within hours)
  python ws1_data/09_model_test.py status haiku            Claude only: is the batch done? fetches the results
  python ws1_data/09_model_test.py cancel haiku            Claude only: stop a batch that is still running
  python ws1_data/09_model_test.py run sonnet --groups handcheck,testset,negative   only some groups (cheaper)
  python ws1_data/09_model_test.py add-set2                add hand check set 2 (30 new reports) to the test sample
  python ws1_data/09_model_test.py evaluate                compare all models, write model_test_results.xlsx

Models: haiku, sonnet, ds-flash, ds-pro. Runs can be stopped and started again; finished reports are kept.
API keys: ANTHROPIC_API_KEY and DEEPSEEK_API_KEY in config_local.py (or as environment variables).
Output (WORK_DIR/lm/): test_sample.parquet, test_runs/<model>.jsonl, model_test_results.xlsx
"""
import argparse
import datetime as dt
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from common import OUT, TESTSET, TERRITORIES  # noqa: E402  (puts the repository root on the path)
import config_local  # noqa: E402
from lm_common import (FIELDS, HANDCHECK, LM, TERM, hide_grade, json_schema, system_prompt, validate)

RUNS = LM / "test_runs"
SAMPLE = LM / "test_sample.parquet"
SEED = 20261011
N_AUC, N_TESTSET, N_NEGATIVE = 1000, 200, 100
FULL_SELECTION = 18001

# Prices in dollars per million tokens (checked 8 Oct 2026, see the providers' price pages).
MODELS = {
    "haiku": dict(provider="anthropic", id="claude-haiku-4-5-20251001", inp=1.00, out=5.00, batch=0.5),
    "sonnet": dict(provider="anthropic", id="claude-sonnet-5-5", inp=2.00, out=10.00, batch=0.5),
    # DeepSeek: peak prices; outside peak hours everything costs half.
    "ds-flash": dict(provider="deepseek", id="deepseek-flash", inp=0.30, hit=0.006, out=1.20),
    "ds-pro": dict(provider="deepseek", id="deepseek-v4-pro", inp=1.32, hit=0.044, out=3.96),
}
MAX_TOKENS = 600


def key(name):
    k = getattr(config_local, name, None) or os.environ.get(name)
    if not k:
        sys.exit(f"{name} is missing. Add the line {name} = \"...\" to config_local.py.")
    return k


def deepseek_peak(t: dt.datetime) -> bool:
    """DeepSeek peak hours: 01:00 to 04:00 and 06:00 to 10:00 UTC, Monday to Friday."""
    return t.weekday() < 5 and (1 <= t.hour < 4 or 6 <= t.hour < 10)


# ---------------------------------------------------------------- prepare
def prepare():
    sel = pd.read_parquet(LM / "selection.parquet")
    grades = pd.read_parquet(OUT / "report_texts.parquet", columns=["ccn", "eventid", "tag", "sev"])
    sel = sel.merge(grades, on=["ccn", "eventid", "tag"], how="left")
    hc_key = pd.read_parquet(LM / "handcheck_key.parquet")[["hc_id", "ccn", "eventid", "tag"]]
    cols = ["ccn", "eventid", "tag", "state", "year", "sev", "text_hidden"]

    hc = hc_key.merge(sel[cols], on=["ccn", "eventid", "tag"])
    hc["group"] = "handcheck"
    rest = sel[~sel.set_index(["ccn", "eventid", "tag"]).index.isin(hc.set_index(["ccn", "eventid", "tag"]).index)]
    auc = rest.sample(N_AUC, random_state=SEED)[cols].assign(group="auc")

    ts = pd.read_parquet(TESTSET / "testset_falls_fracture.parquet", columns=["ccn", "eventid", "tag", "state", "year", "sev", "text"])
    ts = ts.sample(N_TESTSET, random_state=SEED)
    ts["text_hidden"] = ts.text.astype(str).map(lambda x: hide_grade(x)[0])
    ts = ts[cols].assign(group="testset")

    lo = pd.read_parquet(LM / "left_out.parquet")
    lo = lo[~lo.state.isin(TERRITORIES)]
    lo = lo[~lo.text.astype(str).str.contains(TERM)].sample(N_NEGATIVE, random_state=SEED)
    lo = lo.merge(grades, on=["ccn", "eventid", "tag"], how="left")
    lo["text_hidden"] = lo.text.astype(str).map(lambda x: hide_grade(x)[0])
    lo = lo[cols].assign(group="negative")

    s = pd.concat([auc, ts, lo, hc], ignore_index=True)
    s.insert(0, "rid", [f"r{i:05d}" for i in range(len(s))])
    s.to_parquet(SAMPLE, index=False)
    print(f"Test sample: {len(s):,} reports {s.group.value_counts().to_dict()}")
    estimate(s)


def estimate(s):
    p = len(system_prompt()) / 4
    tin = (s.text_hidden.str.len() / 4 + p).sum() / 1e6
    tout = len(s) * 250 / 1e6
    print(f"About {tin:.1f} million input tokens per model. Estimated cost of the test per model:")
    for m, c in MODELS.items():
        f = c.get("batch", 1)
        cost = (tin * c["inp"] + tout * c["out"]) * f
        note = "with Batch API" if c["provider"] == "anthropic" else f"peak price, outside peak about {cost / 2:.2f}"
        print(f"  {m:9s} {cost:6.2f} dollars ({note})")


# ---------------------------------------------------------------- run
def load_done(model):
    path = RUNS / f"{model}.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("ok"):
                done[r["rid"]] = r
    return done


_lock = threading.Lock()


def save(model, rec):
    RUNS.mkdir(parents=True, exist_ok=True)
    with _lock, open(RUNS / f"{model}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def todo(model, limit, groups=None):
    s = pd.read_parquet(SAMPLE)
    if groups:
        s = s[s.group.isin(groups)]
    done = load_done(model)
    s = s[~s.rid.isin(done)]
    if limit:
        s = s.sample(min(limit, len(s)), random_state=1)
    return s


def anthropic_params(model, text, batch=False):
    """Structured output: the answer must follow the json schema of the fact form (works for both Claude models)."""
    c = MODELS[model]
    schema = dict(json_schema(), additionalProperties=False)
    fmt = {"format": {"type": "json_schema", "schema": schema}}
    p = dict(model=c["id"], max_tokens=MAX_TOKENS, system=system_prompt(),
             messages=[{"role": "user", "content": f"Report:\n\n{text}"}])
    if batch:
        p["output_config"] = fmt
    else:
        p["extra_body"] = {"output_config": fmt}
    return p


def anthropic_record(rid, msg, batch):
    txt = next((b.text for b in msg.content if b.type == "text"), "")
    try:
        ans, err = validate(json.loads(txt))
    except json.JSONDecodeError:
        ans, err = None, "no valid json"
    return dict(rid=rid, ok=err is None, answer=ans, error=err, model=msg.model, batch=batch,
                in_tok=msg.usage.input_tokens, out_tok=msg.usage.output_tokens, hit_tok=0,
                ts=dt.datetime.now(dt.timezone.utc).isoformat())


def run_anthropic(model, s, use_batch):
    import anthropic
    client = anthropic.Anthropic(api_key=key("ANTHROPIC_API_KEY"))
    if not use_batch:
        for _, r in s.iterrows():
            try:
                msg = client.messages.create(**anthropic_params(model, r.text_hidden))
                rec = anthropic_record(r.rid, msg, False)
            except Exception as e:  # noqa: BLE001
                rec = dict(rid=r.rid, ok=False, error=str(e)[:300])
            save(model, rec)
            print(f"{r.rid}: {'ok' if rec['ok'] else rec['error']}")
        return
    reqs = [{"custom_id": r.rid, "params": anthropic_params(model, r.text_hidden, batch=True)} for _, r in s.iterrows()]
    batch = client.messages.batches.create(requests=reqs)
    (RUNS / f"{model}_batch.txt").write_text(batch.id)
    print(f"Batch {batch.id} sent with {len(reqs):,} reports. Check later with: "
          f"python ws1_data/09_model_test.py status {model}")


def status_anthropic(model):
    import anthropic
    client = anthropic.Anthropic(api_key=key("ANTHROPIC_API_KEY"))
    bid = (RUNS / f"{model}_batch.txt").read_text().strip()
    b = client.messages.batches.retrieve(bid)
    print(f"Batch {bid}: {b.processing_status}, counts {b.request_counts}")
    if b.processing_status != "ended":
        return
    done = load_done(model)
    n = 0
    for res in client.messages.batches.results(bid):
        if res.custom_id in done:
            continue
        if res.result.type == "succeeded":
            rec = anthropic_record(res.custom_id, res.result.message, True)
        else:
            rec = dict(rid=res.custom_id, ok=False, error=f"batch result {res.result.type}")
        save(model, rec)
        n += 1
    print(f"Saved {n:,} results to {RUNS / (model + '.jsonl')}. Failed ones can be sent again with: run {model}")


def cancel_anthropic(model):
    import anthropic
    client = anthropic.Anthropic(api_key=key("ANTHROPIC_API_KEY"))
    bid = (RUNS / f"{model}_batch.txt").read_text().strip()
    b = client.messages.batches.cancel(bid)
    print(f"Batch {bid}: {b.processing_status}, counts {b.request_counts}. Reports not processed yet are not billed.")


def run_deepseek(model, s, workers=16):
    from openai import OpenAI
    client = OpenAI(api_key=key("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
    c = MODELS[model]
    now = dt.datetime.now(dt.timezone.utc)
    if deepseek_peak(now):
        print("Note: DeepSeek peak hours right now (prices doubled). Cheaper: run outside 03-06 and 08-12 Swiss time, "
              "or at the weekend.")

    def one(r):
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=c["id"], temperature=0, max_tokens=MAX_TOKENS,
                    response_format={"type": "json_object"},
                    extra_body={"thinking": {"type": "disabled"}},  # no reasoning: same setup as Claude, cheaper
                    messages=[{"role": "system", "content": system_prompt()},
                              {"role": "user", "content": f"Report:\n\n{r.text_hidden}"}])
                txt = resp.choices[0].message.content or ""
                try:
                    ans, err = validate(json.loads(txt))
                except json.JSONDecodeError:
                    ans, err = None, "no valid json"
                u = resp.usage
                hit = getattr(u, "prompt_cache_hit_tokens", 0) or 0
                return dict(rid=r.rid, ok=err is None, answer=ans, error=err, model=resp.model, batch=False,
                            in_tok=u.prompt_tokens, out_tok=u.completion_tokens, hit_tok=hit,
                            ts=dt.datetime.now(dt.timezone.utc).isoformat())
            except Exception as e:  # noqa: BLE001
                last = str(e)[:300]
                time.sleep(5 * (attempt + 1) + random.random())
        return dict(rid=r.rid, ok=False, error=last)

    ok = fail = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, r) for _, r in s.iterrows()]
        for i, f in enumerate(as_completed(futs), 1):
            rec = f.result()
            save(model, rec)
            ok += rec["ok"]; fail += not rec["ok"]
            if i % 50 == 0 or i == len(futs):
                print(f"  {i:,}/{len(futs):,} done, {fail} failed")
    print(f"Finished: {ok:,} ok, {fail} failed. Run the same command again to retry the failed ones.")


# ---------------------------------------------------------------- evaluate
def cost_of(model, runs):
    c = MODELS[model]
    total = 0.0
    for r in runs:
        if c["provider"] == "anthropic":
            f = c["batch"] if r.get("batch") else 1
            total += (r["in_tok"] * c["inp"] + r["out_tok"] * c["out"]) / 1e6 * f
        else:
            f = 1 if deepseek_peak(dt.datetime.fromisoformat(r["ts"])) else 0.5
            miss = r["in_tok"] - r.get("hit_tok", 0)
            total += (miss * c["inp"] + r.get("hit_tok", 0) * c["hit"] + r["out_tok"] * c["out"]) / 1e6 * f
    return total


def within_state_auc(df, score):
    """Share of pairs (harm report, other report) in the same state where the harm report has the higher score."""
    num = den = 0.0
    for _, g in df.assign(_s=score).groupby("state"):
        pos, neg = g[g.harm]._s.values, g[~g.harm]._s.values
        if len(pos) and len(neg):
            diff = pos[:, None] - neg[None, :]
            num += (diff > 0).sum() + 0.5 * (diff == 0).sum()
            den += len(pos) * len(neg)
    return num / den if den else np.nan


def fact_score(df):
    """Cross-validated probability of a harm grade from the facts (and the F-tag), grouped by home."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    X = pd.get_dummies(df[FIELDS + ["tag"]].astype(str), drop_first=False).astype(float).values
    y = df.harm.values.astype(int)
    pred = np.zeros(len(df))
    for tr, te in GroupKFold(5).split(X, y, df.ccn):
        m = LogisticRegression(max_iter=2000, C=1.0).fit(X[tr], y[tr])
        pred[te] = m.predict_proba(X[te])[:, 1]
    return pred


HAND_SETS = {  # group in the test sample: (key file, answers file, column prefix)
    "handcheck": ("handcheck_key.parquet", "HandCheck_Answers.xlsx", "hand1"),    # set 1, development
    "handcheck2": ("handcheck2_key.parquet", "HandCheck2_Answers.xlsx", "hand2"),  # set 2, go/no-go
}


def read_hand_answers(fname):
    from common import DATA_DIR
    for p in [HANDCHECK / fname, DATA_DIR.parent / "HandCheck" / fname]:
        if p.exists():
            h = pd.read_excel(p, sheet_name="Answers", dtype=str)
            h = h[["hc_id"] + FIELDS].apply(lambda c: c.str.strip().str.lower() if c.name != "hc_id" else c)
            if h[FIELDS].notna().all(axis=1).sum() >= 1:
                return h[h[FIELDS].notna().all(axis=1)], p
    return None, None


def add_set2():
    """Add the 30 reports of hand check set 2 to the test sample (group handcheck2)."""
    s = pd.read_parquet(SAMPLE)
    if (s.group == "handcheck2").any():
        sys.exit("Set 2 is already in the test sample.")
    k = pd.read_parquet(LM / "handcheck2_key.parquet")[["hc_id", "ccn", "eventid", "tag"]]
    sel = pd.read_parquet(LM / "selection.parquet")
    grades = pd.read_parquet(OUT / "report_texts.parquet", columns=["ccn", "eventid", "tag", "sev"])
    add = k.merge(sel, on=["ccn", "eventid", "tag"]).merge(grades, on=["ccn", "eventid", "tag"], how="left")
    add = add[["ccn", "eventid", "tag", "state", "year", "sev", "text_hidden"]].assign(group="handcheck2")
    start = int(s.rid.str[1:].astype(int).max()) + 1
    add.insert(0, "rid", [f"r{start + i:05d}" for i in range(len(add))])
    pd.concat([s, add], ignore_index=True).to_parquet(SAMPLE, index=False)
    print(f"Added {len(add)} reports of set 2. Test sample now {len(s) + len(add):,} reports.")


def evaluate():
    s = pd.read_parquet(SAMPLE)
    s["harm"] = s.sev.isin(list("GHIJKL"))
    hands = {}
    for grp, (keyf, ansf, pre) in HAND_SETS.items():
        h, path = read_hand_answers(ansf)
        if h is not None and (LM / keyf).exists():
            hands[grp] = (pd.read_parquet(LM / keyf)[["hc_id", "ccn", "eventid", "tag"]], h, pre, path)
    rows, answers = [], {}
    for model in MODELS:
        done = load_done(model)
        if not done:
            continue
        a = pd.DataFrame([{"rid": k, **v["answer"]} for k, v in done.items()])
        answers[model] = a
        d = s.merge(a, on="rid")
        allruns = [json.loads(x) for x in (RUNS / f"{model}.jsonl").read_text(encoding="utf-8").splitlines()]
        failed_now = len(set(r["rid"] for r in allruns if not r.get("ok")) - set(done))
        cost = cost_of(model, list(done.values()))
        auc_part = d[d.group == "auc"]
        row = dict(model=model, model_id=sorted({v.get("model") for v in done.values()})[-1],
                   reports_ok=len(d), still_failing=failed_now, cost_test=round(cost, 2))
        if len(auc_part) >= 100:
            sc = fact_score(auc_part)
            row["auc_within_state"] = round(within_state_auc(auc_part, sc), 3)
            rng = np.random.default_rng(0)
            boots = []
            for _ in range(300):
                idx = rng.integers(0, len(auc_part), len(auc_part))
                boots.append(within_state_auc(auc_part.iloc[idx].reset_index(drop=True), sc[idx]))
            row["auc_ci_low"], row["auc_ci_high"] = [round(x, 3) for x in np.nanpercentile(boots, [2.5, 97.5])]
            per = cost_of(model, [done[r] for r in auc_part.rid])
            row["cost_full_selection"] = round(per / len(auc_part) * FULL_SELECTION, 1)
        t = d[d.group == "testset"]
        if len(t):
            row["testset_fracture_yes"] = round((t.fracture == "yes").mean(), 3)
            row["testset_fracture_unclear"] = round((t.fracture == "unclear").mean(), 3)
        n = d[d.group == "negative"]
        if len(n):
            row["negative_no_injury"] = round(((n.injury_type == "none") & (n.fracture != "yes")).mean(), 3)
        for grp, (hc_key, hand, pre, _) in hands.items():
            m = hc_key.merge(s[s.group == grp][["rid", "ccn", "eventid", "tag"]], on=["ccn", "eventid", "tag"])
            m = m.merge(a, on="rid").merge(hand, on="hc_id", suffixes=("", "_hand"))
            if len(m):
                for f in FIELDS:
                    row[f"{pre}_{f}"] = round((m[f] == m[f + "_hand"]).mean(), 3)
                key4 = ["fracture", "hospital", "death", "care_failure"]
                row[f"{pre}_reports_correct"] = int((m[key4].values == m[[k + "_hand" for k in key4]].values).all(axis=1).sum())
                row[f"{pre}_reports_checked"] = len(m)
                row[f"{pre}_field_accuracy"] = round(np.mean([(m[f] == m[f + "_hand"]).mean() for f in FIELDS]), 3)
        rows.append(row)
    if not rows:
        sys.exit("No model results yet. Run a model first.")
    res = pd.DataFrame(rows)

    # agreement between models, field by field, on reports all models answered
    agree = []
    ms = list(answers)
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            x = answers[ms[i]].merge(answers[ms[j]], on="rid", suffixes=("_a", "_b"))
            agree.append({"model_a": ms[i], "model_b": ms[j], "reports": len(x),
                          **{f: round((x[f + "_a"] == x[f + "_b"]).mean(), 3) for f in FIELDS}})
    agree = pd.DataFrame(agree)

    # reports where the models disagree on a key field (candidates for an extra look by hand)
    dis = pd.DataFrame()
    if len(ms) >= 2:
        w = s[["rid", "group", "tag", "state"]]
        for mname in ms:
            w = w.merge(answers[mname][["rid", "fracture", "care_failure", "hospital"]].add_suffix(f"_{mname}")
                        .rename(columns={f"rid_{mname}": "rid"}), on="rid", how="inner")
        key_cols = [c for c in w.columns if c.startswith(("fracture_", "care_failure_", "hospital_"))]
        nuniq = sum((w[[c for c in key_cols if c.startswith(k)]].nunique(axis=1) > 1).astype(int)
                    for k in ["fracture_", "care_failure_", "hospital_"])
        dis = w[nuniq > 0].assign(fields_disagree=nuniq[nuniq > 0])

    # decision rule (fixed before the test): cheapest model that passes both thresholds and is at most
    # 3 percentage points below the best model in hand check field accuracy
    pick = "not decided yet (needs AUC and hand check)"
    pre = "hand2" if "hand2_reports_correct" in res else "hand1"
    if f"{pre}_reports_correct" in res and "auc_within_state" in res:
        pick = "no model meets the rule (see section Go/no-go in the WS1 document)"
        n = res[f"{pre}_reports_checked"].max()
        need = int(np.ceil(27 / 30 * n))
        ok = res[(res.auc_within_state >= 0.8) & (res[f"{pre}_reports_correct"] >= need)]
        if len(ok):
            best = res[f"{pre}_field_accuracy"].max()
            ok = ok[ok[f"{pre}_field_accuracy"] >= best - 0.03]
            if len(ok):
                pick = ok.sort_values("cost_full_selection").iloc[0].model
        pick = f"{pick} (rule applied to {pre}: at least {need} of {int(n)} reports correct)"

    path = LM / "model_test_results.xlsx"
    with pd.ExcelWriter(path) as xw:
        res.to_excel(xw, sheet_name="Summary", index=False)
        agree.to_excel(xw, sheet_name="Agreement", index=False)
        dis.to_excel(xw, sheet_name="Disagreements", index=False)
    pd.set_option("display.width", 200)
    print(res.T.to_string(header=False))
    for grp, (_, _, hpre, hpath) in hands.items():
        print(f"Hand check {hpre}: {hpath}")
    print(f"Model by the decision rule: {pick}")
    print(f"Saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare", "add-set2", "run", "status", "cancel", "evaluate"])
    ap.add_argument("model", nargs="?", choices=list(MODELS))
    ap.add_argument("--limit", type=int, default=0, help="only this many reports (quick test)")
    ap.add_argument("--groups", default="", help="only these groups, e.g. handcheck,testset,negative")
    a = ap.parse_args()
    LM.mkdir(parents=True, exist_ok=True)
    if a.command == "prepare":
        return prepare()
    if a.command == "evaluate":
        return evaluate()
    if a.command == "add-set2":
        return add_set2()
    if not a.model:
        sys.exit("Name a model: haiku, sonnet, ds-flash or ds-pro")
    if not SAMPLE.exists():
        sys.exit("Run 'prepare' first.")
    if a.command == "status":
        return status_anthropic(a.model)
    if a.command == "cancel":
        return cancel_anthropic(a.model)
    s = todo(a.model, a.limit, [g for g in a.groups.split(",") if g])
    if s.empty:
        print("Nothing left to do for this model.")
        return
    print(f"{a.model}: {len(s):,} reports to send")
    if MODELS[a.model]["provider"] == "anthropic":
        run_anthropic(a.model, s, use_batch=not (a.limit and a.limit <= 20))
    else:
        run_deepseek(a.model, s)


if __name__ == "__main__":
    main()
