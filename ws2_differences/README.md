# WS2: Measuring the Differences

How differently do US states grade the same harm? This folder holds the WS2 analysis code.

- **G1 (main):** fracture caused by a care failure (F-tags 689, 686, 760).
- **G2 (secondary):** hospital stay caused by a care failure, no fracture.

## Files

| File | What it does |
|---|---|
| `00_example_load.py` | Example of loading the data with the project loaders. |
| `01_descriptive.py` | Descriptive tables: cases per state, shares, Wilson intervals. |
| `02_model.py` | Multilevel logistic model, state and report leniency, figure. |
| `stars_check1.py` | Star rating check 1: weights of the survey scores and stars rebuilt from the published weighted score (first version, without the abuse cap). |
| `stars_check2.py` | Star rating check 2: can the cycle-1 survey score be rebuilt from the citations? (63% exact, so not used) |
| `stars_scenarios.py` | 7a + 7b: today's health-inspection stars rebuilt, and the stars after the audit (200 draws). |

## How to run

Run from the repository root in an Anaconda Prompt. Set `DATA_DIR` in `config_local.py` first.

```
python ws2_differences/02_model.py --data test
python ws2_differences/02_model.py --data full
python ws2_differences/02_model.py --data full --group G2
python ws2_differences/02_model.py --data full --no-unclear
python ws2_differences/02_model.py --data full --rule-selected
python ws2_differences/02_model.py --data full --year-cat
python ws2_differences/02_model.py --data full --hip-only
python ws2_differences/02_model.py --data full --no-length
python ws2_differences/02_model.py --data full --period both
python ws2_differences/02_model.py --data full --period both --cutoff 2024-04-28 --window-end 2025-04-27
python ws2_differences/02_model.py --data full --period both --window-start 2024-04-28 --window-end 2026-04-27
python ws2_differences/02_model.py --data full --states-file thirds.csv --third often
python ws2_differences/02_model.py --data full --audit-file audit_flags.parquet --draws 30 --workers 3
python ws2_differences/02_model.py --data full --audit-file audit_flags.parquet --draws 20 --workers 3 --audit-p 0.25
```

`--data test` uses the test set. `--data full` uses `analysis_sample` (31,010 citations; G1 = 3,749 reports, G2 = 5,378).

## Model

`harm ~ F-tag + inspection type + log(report length) + year + (1 | state)`

Random-intercept logistic regression fitted by maximum likelihood (numerical integration over a normal grid).

- Reference F-tag: the most common tag.
- Year: one centred linear term (agreed with the team). `--year-cat` uses year dummies instead.
- Reported: SD of the state effect, ICC (latent scale), median odds ratio (MOR), LR test against no state effect.

## Leniency score

- **Positive = lenient** (confirmed by the team on 12 Oct).
- State score: percentage points relative to the average state.
- Report score: P(harm without the state effect) minus the actual outcome.
- `leniency_third`: thirds over all 51 states (17/17/17).
- `leniency_third_30plus`: thirds among states with at least 30 cases.

## Outputs

The main run (G1, full data, no extra flag) writes the handover files:

- `leniency_state_full`
- `leniency_report_full`

`--period both` also writes `period_comparison_<group>.csv` and `period_test_<group>.csv`.

Every run also writes, with a tag such as `full`, `full_G2`, `full_G1_nounclear`, `full_G1_ruleselected`, `full_G1_yearcat`:

- `state_table_<tag>.csv`
- `model_coefficients_<tag>.csv`
- `model_summary_<tag>.csv`
- `ranked_states_<tag>.png` (ranked figure)

Results go to `ws2_results` in the local work folder. Handover files go to the `handover` folder in `04 Dataset`.

## Checks

| Flag | Check |
|---|---|
| `--group G2` | Secondary sample |
| `--no-unclear` | Drop reports with unclear facts |
| `--rule-selected` | Only reports with `selected_by_rule = True` |
| `--year-cat` | Year as categories |
| `--period before/after/both` | WS4 policy P1: fit before / after the cutoff (default 28 Apr 2025). `both` fits both and compares the state SD (test on log(SD)) |
| `--cutoff DATE` | Cutoff for `--period`. Use 2024-04-28 for the placebo check, together with `--window-end 2025-04-27` so only data before the real guidance is used (version agreed with WS4) |
| `--window-start`, `--window-end` | Only inspections inside this window; either end can be used alone (e.g. one year before and after: 2024-04-28 to 2026-04-27) |
| `--hip-only` | Check: only citations whose injury is on the hip (body part from the language model; the script prints the column it uses and how many citations remain). Files get the suffix `_hiponly` |
| `--no-length` | Check: model without log(report length). Files get the suffix `_nolength` |
| `--states-file FILE.csv` | Fit the model on the listed states only (column `state`). With `--third X`, keep only rows where column `third` is X. Used for WS4 policy P2 (inspection-frequency thirds) |

| `--audit-file FILE.parquet` | Audit simulation (package 3, G1 only). Upgrades the flagged lenient citations to harm in each draw (`up_001`, `up_002`, ...), refits the model and reports how the state spread changes |
| `--draws N` | Number of audit draws to use (default 50) |
| `--audit-p P` | Sensitivity: ignore the file's draws and upgrade each flagged citation with probability P (0.25 and 0.50 = limits of the combined hand-check interval). File names get the suffix `_p025`, `_p050` |
| `--workers N` | Parallel fits for the audit run (default 3; use 1 on a weak laptop) |
| `--seed N` | Random seed for `--audit-p` |

Checks added on 7 Nov (as asked by Dominik): hip fractures only, without report length. Not run: per inspection type, per year, per CMS region.

`--period`, `--window-*`, `--states-file`, `--rule-selected` and `--group G2` can be combined. All of them write tables and a figure only, never hand-over files. State intervals for the SD and MOR use the model's own SE of log(SD).

## Audit simulation outputs

Written to `ws2_results`, never to the handover folder. With `--audit-p 0.25` the file names get the suffix `_p025` (0.5 gives `_p050`). Each draw starts from the fit of today's data; draws whose fit does not converge are left out of the summary with a warning.

- `spread_audit.csv`: one row per draw plus `today` and the rows `summary_mean`, `summary_ci_low_2.5`, `summary_ci_high_97.5`. Columns: state SD, MOR, range of state harm shares (30+ cases), p10/p90, Spearman rank agreement with today, `converged`.
- `state_leniency_audit.csv`: per state, leniency today vs mean over draws, and ranks.
- `spread_audit_partial.csv`: saved after every draw, safe to stop early.

The spread shrinks almost by construction (only lenient citations are upgraded). The result to report is what remains.

## Star ratings (7a, 7b)

```
python ws2_differences/stars_scenarios.py
python ws2_differences/stars_scenarios.py --audit-p 0.25
python ws2_differences/stars_scenarios.py --audit-p 0.5
```

Rules from the CMS Technical Users' Guide (September 2026):

- Weighted survey score = 0.75 x cycle 1 + 0.25 x cycle 2/3 (exact in all facilities).
- Health-inspection stars: ranked within each state by that score; best 10% = 5, next 23.3% each = 4, 3, 2, last 20% = 1; homes with an abuse icon are capped at 2 stars. Reproduces the published stars in 95.2% of facilities (100% within one star).
- Overall stars: health stars plus staffing and quality measure adjustments (+1 for 5 stars, -1 for 1 star, at most +1 if health is 1 star). Matches the published overall stars in 99.0%.
- Audit scenario: a flagged citation D / E / F becomes G / H / I (+16 / +27 / +29 points) times the weight of its survey: standard survey of cycle 1 = 3/4, cycle 2 = 1/4, older = 0; complaint and other surveys by age at 1 Aug 2026: up to 12 months = 3/4, 13 to 36 months = 1/4, older = 0. Revisit points are not changed.
- Why not rebuild the score from the citations alone: this matched the published cycle-1 score in only 63% of facilities (`stars_check2.py`).
- Outputs in `ws2_results`: `stars_scenarios_full.csv` (per facility), `stars_scenarios_summary.csv`, `stars_scenarios_log.txt` (with `_p025` / `_p050` for the sensitivity runs).

## Notes

- Do not edit anything in the Teams `04 Dataset` folder except your own handover files.
- Plan changes go in the change log at the end of `Analysis_Plan.docx`.
- Owner: Catarina Cardoso (WS2).
