# WS1 Data and language model

Builds the shared dataset and the test set from the CMS files of August 2026 and writes them into the Teams folder "04 Dataset" (`DATA_DIR`). Only needed if the dataset has to be rebuilt; everyone else just loads the files.

1. Download the CMS files into `WORK_DIR/raw` (links and file names: README.docx in "04 Dataset").
2. From the repository root: `python ws1_data/run_all.py` (a few minutes).
3. Results: `DATA_DIR/shared_dataset` and `DATA_DIR/test_set` (in Teams). Match rates (`WORK_DIR/logs`) and the column list (`WORK_DIR/COLUMNS.md`) stay on your computer; copy new match rates into README.docx and the column list into COLUMNS.xlsx in Teams.

Rules built into the scripts: facility numbers (CCN) cleaned in every file, broken CCNs repaired by name and state, every fine linked to one inspection only.
