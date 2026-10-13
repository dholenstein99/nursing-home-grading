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

## How to run

Run from the repository root in an Anaconda Prompt. Set `DATA_DIR` in `config_local.py` first.

```
python ws2_differences/02_model.py --data test
python ws2_differences/02_model.py --data full
python ws2_differences/02_model.py --data full --group G2
python ws2_differences/02_model.py --data full --no-unclear
python ws2_differences/02_model.py --data full --rule-selected
python ws2_differences/02_model.py --data full --year-cat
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

Planned: hip fractures only, per inspection type, per year, per CMS region, without report length, and before/after 28 Apr 2025 once the P1/P2 method is agreed with WS4.

## Notes

- Do not edit anything in the Teams `04 Dataset` folder except your own handover files.
- Plan changes go in the change log at the end of `Analysis_Plan.docx`.
- Owner: Catarina Cardoso (WS2).
