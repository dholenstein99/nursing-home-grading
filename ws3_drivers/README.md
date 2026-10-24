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

Step 4 needs a free Census API key (https://api.census.gov/data/key_signup.html) in `config_local.py`: `CENSUS_KEY = "..."`. The county table is downloaded once and reused.

Add `--data full` to run on `analysis_sample.parquet` (primary sample G1).

**Everything at once:** `python ws3_drivers/run_all.py --data full` runs steps 1 to 4 and all checks of the analysis plan (step 9): other model settings for Model A (`--settings deeper|shallower`), and Model B only on reports without "unclear" facts (`--check no_unclear`), only on rule-selected reports (`--check rule_only`), without staffing and turnover (`--check no_staffing`), and on the secondary sample G2 (`--group G2`). Check runs write only result tables, never the hand-over file.

`ws3_common.py` holds the shared data preparation (driver columns, scaling, owner groups, inspection type, top-quarter definition, governor party from WS4's `state_table` once it exists). Choices the analysis plan leaves open are listed at the top of each script.

- Figures and tables go to Teams `06 Workstreams/WS3_Drivers/WS3 results` (created automatically), not into this repository.
- `bias_result_<test|full>.parquet` is the only file WS3 writes into `handover`. Tell the team when it is updated.
