# WS3 Drivers

Code for WS3 Drivers: gradient boosting with SHAP (Model A) and the bias test (Model B). Methods: section 3 of the WS3 workstream document in Teams (06 Workstreams).

## Scripts (run from the repository root)

| Step | Command | Output |
| --- | --- | --- |
| 1 Coverage of the drivers | `python ws3_drivers/01_coverage.py` | `WS3_Drivers/WS3 results/coverage_test.csv` |
| 2 Model A (exploratory): gradient boosting, grouped 5-fold CV, AUC, SHAP | `python ws3_drivers/02_model_a.py` | `WS3_Drivers/WS3 results/model_a_auc_test.csv`, `model_a_shap_test.csv`, `model_a_drivers_test.png` |
| 3 Model B (confirmatory bias test) | `python ws3_drivers/03_model_b.py` | `04 Dataset/handover/bias_result_test.parquet`, `WS3_Drivers/WS3 results/model_b_test.csv` |
| 4 Check: Model B with the county share of Black residents (US Census ACS 5-year) | `python ws3_drivers/04_county_census.py` | `WS3_Drivers/WS3 results/acs_county_black_2024.csv`, `county_match_test.csv`, `model_b_county_test.csv` |
| 5 Figure: bias test and all checks in one picture (after the checks) | `python ws3_drivers/05_figure_bias.py --data full` | `WS3_Drivers/WS3 results/bias_checks_full.png`, `bias_checks_full.csv` |

### Package 4 "Explain the differences" (exploratory, added after the 23 Oct 2026 meeting)

Not part of the frozen analysis plan. These steps ask whether traits of the state system or of the inspection explain why states grade the same harm differently. They only add new scripts, options and output names; the frozen results (Model A main run, Model B) are unchanged. Full data only.

| Step | Command | Output |
| --- | --- | --- |
| E1 Model A with inspector workload: citations in the same inspection and month of inspection | `python ws3_drivers/02_model_a.py --data full --features workload` (also `--group G2`, `--check rule_only`, `--check no_unclear`) | `model_a_auc_full_workload.csv`, `model_a_shap_full_workload.csv`, `model_a_drivers_full_workload.png` |
| E2 State traits in the WS2 multilevel model (complaint share, inspection frequency, governor party, CMS region) | `python ws3_drivers/06_state_traits.py --data full` (also `--group G2`, `--check rule_only`, `--check no_unclear`) | `drivers_state_full.csv` |
| E2 checks of the region result | `... 06_state_traits.py --data full --exclude-states CA`, `--exclude-states NJ,NY`, `--region-placebo` | rows added to `drivers_state_full.csv` |
| E3 Variance at state and home level (state + home random intercepts) | `python ws3_drivers/07_variance_levels.py --data full` (also G2 and the checks) | `variance_levels_full.csv` |
| E4 Figure: state leniency grouped by CMS region, with the key numbers | `python ws3_drivers/08_figure_state.py --data full` | `drivers_state_full.png` |

Notes:
- A follow-up (revisit) feature was not available: `survey_type` has no follow-up category, and a flag built from inspection dates would be unreliable because CMS keeps only the three most recent standard inspections per home.
- 06 and 07 import the WS2 model from `ws2_differences/02_model.py` without changing it. 07 adds a home random intercept, nested in the state, fitted by maximum likelihood (WS2's state grid plus Gauss-Hermite quadrature for the home). No inspection level: in G1 only 9 inspections have 2+ reports.
- Region placebo: `leniency_state_full` has no standard error column, so SE = (ci_high − ci_low) / (2 × 1.96) from its 95% interval. This is an approximation (the interval is not exactly symmetric).
- Survey agency size was left out: no current public state-by-state source was found.
- Run time: 06 takes about 45 minutes per run (seven models), 07 about 11 minutes per run.

Model A now includes governor party (16 features), as the analysis plan says. The 10 Oct run had 15 features because WS4's `state_table` did not exist yet (AUC 0.627 then, 0.628 now).

Step 4 needs a free Census API key (https://api.census.gov/data/key_signup.html) in `config_local.py`: `CENSUS_KEY = "..."`. The county table is downloaded once and reused.

Add `--data full` to run on `analysis_sample.parquet` (primary sample G1).

**Everything at once:** `python ws3_drivers/run_all.py --data full` runs steps 1 to 4 and all checks of the analysis plan (step 9): other model settings for Model A (`--settings deeper|shallower`), and Model B only on reports without "unclear" facts (`--check no_unclear`), only on rule-selected reports (`--check rule_only`), without staffing and turnover (`--check no_staffing`), and on the secondary sample G2 (`--group G2`). Check runs write only result tables, never the hand-over file. With `--data full` it then runs the exploratory steps of package 4 (see below; several hours).

`ws3_common.py` holds the shared data preparation (driver columns, scaling, owner groups, inspection type, top-quarter definition, governor party from WS4's `state_table` once it exists). Choices the analysis plan leaves open are listed at the top of each script.

- Figures and tables go to Teams `06 Workstreams/WS3_Drivers/WS3 results` (created automatically), not into this repository.
- `bias_result_<test|full>.parquet` is the only file WS3 writes into `handover`. Tell the team when it is updated.
