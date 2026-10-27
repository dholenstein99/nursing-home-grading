"""Score the second audit hand check (after 07_audit_check2.py and the hand check, 27 Oct 2026).

Reads the answers (AuditCheck2_Answers.xlsx) and, only now, the key (audit_key2.parquet). The set was reduced to
AD01-AD30 (a random subset: the 50 were shuffled before the ids were given); rows without an answer are left out.
Method as in the first check (ws1_data/13_audit_simulation.py, finish): p = share of yes among the flagged
citations, unclear counts as not upgraded; 95% Wilson interval; also p without the unclear cases; controls
(inspector graded G or higher) show how often the reader agreed with a harm grade.
Combined estimate: first check (11 of 30, p in audit_flags.parquet) plus this check.

Reader: Arslan Mubarak. Decisions were made on verbatim extracts of the reports (grade sentences hidden), prepared
by Claude; reasons and notes were partly drafted by Claude from the reader's reasoning and confirmed by the reader.

    python ws4_policies/08_audit_check2_score.py
Output: Teams 06 Workstreams/WS1 results/audit_check_2/audit_check2_result.csv
"""
import importlib.util
from pathlib import Path

import pandas as pd

from ws4_common import config

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ac2", HERE / "07_audit_check2.py")
ac2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(ac2)
spec = importlib.util.spec_from_file_location("fs", HERE / "06_fines_scenarios.py")
fs = importlib.util.module_from_spec(spec); spec.loader.exec_module(fs)
N_FIRST = 30


def main():
    ans = pd.read_excel(ac2.OUT_DIR / "AuditCheck2_Answers.xlsx", sheet_name="Answers", dtype=str)
    ans["harm_correct"] = ans["harm_correct"].fillna("").str.strip().str.lower()
    ans = ans[ans["harm_correct"] != ""]
    key = pd.read_parquet(ac2.OUT_DIR / "audit_key2.parquet")
    m = key.merge(ans[["hc_id", "harm_correct", "reason"]], on="hc_id", validate="one_to_one")
    fl, co = m[m["flagged"]], m[~m["flagged"]]

    k, n = int((fl.harm_correct == "yes").sum()), len(fl)
    n_dec = int(fl.harm_correct.isin(["yes", "no"]).sum())
    lo, hi = fs.wilson(k, n)
    p_first = float(config.load_handover("audit_flags", columns=["p"])["p"].iloc[0])
    k_first = round(p_first * N_FIRST)
    kc, nc = k + k_first, n + N_FIRST
    clo, chi = fs.wilson(kc, nc)
    res = pd.DataFrame([{
        "answered": len(m), "flagged": n, "yes": k, "no": int((fl.harm_correct == "no").sum()),
        "unclear": int((fl.harm_correct == "unclear").sum()), "p": k / n, "ci_low": lo, "ci_high": hi,
        "p_without_unclear": k / n_dec if n_dec else float("nan"),
        "controls": len(co), "controls_yes": int((co.harm_correct == "yes").sum()),
        "first_check_yes": k_first, "first_check_flagged": N_FIRST,
        "combined_yes": kc, "combined_flagged": nc, "combined_p": kc / nc, "combined_ci_low": clo, "combined_ci_high": chi,
    }]).round(3)
    res.to_csv(ac2.OUT_DIR / "audit_check2_result.csv", index=False)
    r = res.iloc[0]
    print(f"Answered {r.answered}: {r.flagged} flagged, {r.controls} controls")
    print(f"Flagged: yes {r.yes}, no {r.no}, unclear {r.unclear} -> p = {r.p:.3f} (95% CI {r.ci_low:.3f} to "
          f"{r.ci_high:.3f}); without unclear {r.p_without_unclear:.3f}")
    print(f"Controls (inspector graded G or higher): yes {r.controls_yes} of {r.controls}")
    print(f"Combined with the first check ({k_first} of {N_FIRST}): {kc} of {nc}, p = {r.combined_p:.3f} "
          f"(95% CI {r.combined_ci_low:.3f} to {r.combined_ci_high:.3f})")
    print("Reasons among flagged no/unclear:", fl.loc[fl.harm_correct != "yes", "reason"].value_counts().to_dict())
    print("Controls answered no/unclear, reasons:", co.loc[co.harm_correct != "yes", "reason"].value_counts().to_dict())


if __name__ == "__main__":
    main()
