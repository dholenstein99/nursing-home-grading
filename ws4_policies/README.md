# WS4 Consequences and policies

Code for WS4 Consequences and policies: fines for the same harm and the policy tests P1 to P4. Methods: section 3 of the WS4 workstream document in Teams (06 Workstreams). Owner: Arslan Mubarak (WS4).

| File | What it does |
|---|---|
| `ws4_common.py` | Shared paths (WS4 results folder) and the CMS guidance date with its source. |
| `01_state_table.py` | State table by state and year: governor party, inspection frequency, CMS guidance, sources. Writes `handover/state_table.parquet`. |
| `02_fines.py` | Fines for the same harm: share fined and amount when fined, by grade and by WS2 leniency third; bootstrap over homes. |
| `05_enforcement_gap.py` | Package 5 (after the professor meeting, exploratory): fines that never happen for lenient G1 cases, per state, per year and nationally (bootstrap over homes). enforcement_gap_full*.csv. |
| `06_fines_scenarios.py` | Package 6 (exploratory): extra fines per year under the audit (LM flag + human review, 200 draws) and the minimum grade, next to the package 5 gap; sensitivity at hit rates 0.25 and 0.50 (combined interval of both hand checks, 20 of 54). fines_scenarios_full*.csv. |
| `07_audit_check2.py` | Second audit hand check (26 Oct): blind sample of 40 flagged + 10 control G1 citations for a new reader; files in Teams 06 Workstreams/WS1 results/audit_check_2. |
| `08_audit_check2_score.py` | Scores the second audit hand check against the key (same method as WS1) and combines it with the first check. audit_check2_result.csv. |
| `04_policy_summary.py` | One table with every policy run (main and checks): policy_summary_full.csv, policy_verdicts_summary_full.csv. Also the raw share of lenient grades per policy group (descriptive, G1 and G2): policy_shares_full.csv. |
| `03_policies.py` | Policy tests P1 (CMS guidance), P2 (inspection frequency), P3 (governor party): spread between states, share of lenient grades, Black-share link. Method agreed 19 Oct 2026 (WS4 document, section 3). |

```
python ws4_policies/01_state_table.py
python ws4_policies/02_fines.py --data full                 # checks: --thirds 30plus, --window 30, --group G2
python ws4_policies/03_policies.py                          # test set; checks: --check window1y | allgaps | rule_only
```

- Data is loaded with `config.py`; WS2 and WS3 code is reused read only (nothing in their folders is changed).
- Figures and tables go to Teams `06 Workstreams/WS4_Consequences_and_Policies/WS4 results`, never into this repository.
