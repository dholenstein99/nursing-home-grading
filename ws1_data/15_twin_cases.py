"""Step 15: twin cases, the same harm graded differently in two states (package 9, examples for the report).

Pool: G1 falls with fracture (F689) whose cited failure is linked to the fracture (step 14, link = linked).
Each report is described by three short sentences the language model copied from it (the evidence of the
fact form and the injury and failure sentences of step 14). These are turned into text embeddings
(sentence-transformers, all-MiniLM-L6-v2) and every report graded G or higher is compared with every report
graded below G in another state with the same body part. The most similar pairs are candidates; the examples
for the report are picked by reading the full reports (grade sentences hidden), not by the score alone.

The pairs are illustrations. They are not used in any test.

Run from the repository root:
  python ws1_data/15_twin_cases.py          (needs: pip install sentence-transformers)

Output (WORK_DIR/twins/):
  twin_candidates.csv   top pairs with similarity, states, grades and the three sentences of each report
  twin_candidates.md    the same pairs with the full reports (grade sentences hidden), for reading
"""
import sys

import numpy as np
import pandas as pd

from common import WORK_DIR  # noqa: E402  (puts the repository root on the path)
from config import load_handover  # noqa: E402
from lm_common import hide_grade  # noqa: E402

OUT = WORK_DIR / "twins"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP = 40
MAX_PER_REPORT = 2


def pool():
    a = load_handover("analysis_sample", columns=["ccn", "eventid", "tag", "state", "inspection_date", "sev", "harm",
                                                  "same_harm_group", "fact_body_part", "fact_hospital",
                                                  "fact_evidence", "len", "text"])
    t = load_handover("time_order")
    a = a.merge(t, on=["ccn", "eventid", "tag"], how="inner")
    a = a[(a.same_harm_group == "G1") & (a.tag.astype(str) == "689") & (a.link == "linked")].reset_index(drop=True)
    a["desc"] = (a.fact_evidence.fillna("") + " " + a.injury.fillna("") + " " + a.failure.fillna("")).str.strip()
    return a


def pairs(a, emb):
    rows = []
    harm = a.index[a.harm.astype(bool)]
    mild = a.index[~a.harm.astype(bool)]
    sim = emb[harm] @ emb[mild].T
    for i, h in enumerate(harm):
        for j in np.argsort(-sim[i])[:10]:
            m = mild[j]
            if a.state[h] == a.state[m] or a.fact_body_part[h] != a.fact_body_part[m]:
                continue
            rows.append(dict(i_harm=h, i_mild=m, sim=float(sim[i, j])))
    p = pd.DataFrame(rows).sort_values("sim", ascending=False)
    keep, used = [], {}
    for r in p.itertuples():
        if used.get(r.i_harm, 0) < MAX_PER_REPORT and used.get(r.i_mild, 0) < MAX_PER_REPORT:
            keep.append(r)
            used[r.i_harm] = used.get(r.i_harm, 0) + 1
            used[r.i_mild] = used.get(r.i_mild, 0) + 1
        if len(keep) == TOP:
            break
    return pd.DataFrame(keep)


def main():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit("pip install sentence-transformers")
    a = pool()
    emb = SentenceTransformer(MODEL).encode(a.desc.tolist(), batch_size=64, normalize_embeddings=True,
                                            show_progress_bar=False)
    p = pairs(a, emb)
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["ccn", "eventid", "state", "inspection_date", "sev", "fact_body_part", "fact_hospital", "desc"]
    out = pd.concat([a.loc[p.i_harm, cols].add_prefix("harm_").reset_index(drop=True),
                     a.loc[p.i_mild, cols].add_prefix("mild_").reset_index(drop=True)], axis=1)
    out.insert(0, "similarity", p.sim.round(3).values)
    out.insert(0, "pair", [f"T{i + 1:02d}" for i in range(len(out))])
    out.to_csv(OUT / "twin_candidates.csv", index=False)
    with open(OUT / "twin_candidates.md", "w", encoding="utf-8") as fh:
        for k, r in enumerate(p.itertuples()):
            fh.write(f"# T{k + 1:02d}  similarity {r.sim:.3f}\n\n")
            for side, i in [("graded harm", r.i_harm), ("graded below harm", r.i_mild)]:
                x = a.loc[i]
                fh.write(f"## {side}: {x.state}, grade {x.sev}, {x.inspection_date}, ccn {x.ccn}, event {x.eventid}\n\n")
                fh.write(hide_grade(str(x.text))[0].replace("<BR/>", "\n") + "\n\n")
    print(f"Pool: {len(a):,} linked G1 falls with fracture ({int(a.harm.sum()):,} graded G or higher). "
          f"Saved {len(out)} candidate pairs to {OUT}")


if __name__ == "__main__":
    main()
