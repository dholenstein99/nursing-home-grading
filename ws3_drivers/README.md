# WS3 Drivers

Code for WS3 Drivers: gradient boosting with SHAP (Model A) and the bias test (Model B). Methods: section 3 of the WS3 workstream document in Teams (06 Workstreams).

## Scripts (run from the repository root)

| Step | Command | Output |
| --- | --- | --- |
| 1 Coverage of the drivers | `python ws3_drivers/01_coverage.py` | `WS3_Drivers/WS3 results/coverage_test.csv` |
| 2 Model A (exploratory): gradient boosting, grouped 5-fold CV, AUC, SHAP | `python ws3_drivers/02_model_a.py` | `WS3_Drivers/WS3 results/model_a_auc_test.csv`, `model_a_shap_test.csv`, `model_a_drivers_test.png` |
| 3 Model B (confirmatory bias test) | `python ws3_drivers/03_model_b.py` | `04 Dataset/handover/bias_result_test.parquet`, `WS3_Drivers/WS3 results/model_b_test.csv` |

Add `--data full` to run on `analysis_sample.parquet` (from about 18 Oct; primary sample G1).

`ws3_common.py` holds the shared data preparation (driver columns, scaling, owner groups, inspection type, top-quarter definition, governor party from WS4's `state_table` once it exists). Choices the analysis plan leaves open are listed at the top of each script.

- Figures and tables go to Teams `06 Workstreams/WS3_Drivers/WS3 results` (created automatically), not into this repository.
- `bias_result_<test|full>.parquet` is the only file WS3 writes into `handover`. Tell the team when it is updated.
