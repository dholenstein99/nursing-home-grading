# Nursing home grading

Code for our MSc Business Analytics field lab (Nova SBE, Health Care, autumn 2026): do inspectors in different US states grade the same harm to nursing home residents the same way, what explains the differences, and which policies could reduce them?

**Code lives here. Data, results and documents live in Teams.**

| What | Where |
| --- | --- |
| Code | this repository, one folder per workstream |
| Data (parquet) | Teams `04 Dataset` (`test_set/`, `handover/`, `shared_dataset/`) |
| Figures, tables, notes | Teams `06 Workstreams/WS2 results` etc. (create it when you need it) |
| Methods, steps, checklist | your workstream document in Teams `06 Workstreams` |

## Setup (once, about 10 minutes)

1. **Get the code.** In VS Code: Ctrl+Shift+P > "Git: Clone" > "Clone from GitHub" > `nursing-home-grading` (signed in with your GitHub account; Git must be installed). GitHub Desktop works too.
2. **Sync the data.** In Teams, open the folder `04 Dataset` and click "Sync" (or "Add shortcut to My files"). It now appears in Windows Explorer.
3. **Set your paths.** Copy `config_local.example.py` to `config_local.py` and set `DATA_DIR` to the synced `04 Dataset` folder (copy the path from the Explorer address bar).
4. **Install packages.** Open PowerShell in the repository folder: `python -m pip install -r requirements.txt`
5. **Test.** `python ws2_differences/00_example_load.py` should print `(1983, 9)`.

## Loading data

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root
from config import load_testset, load

ts = load_testset()                      # test set: 1,983 falls with fracture (until about 18 Oct)
df = load_handover("analysis_sample")    # about 18,400 reports with language model facts (from about 18 Oct)
lev = load_handover("leniency_state_test")  # hand-over files of other workstreams
save_handover(my_df, "leniency_state_test") # save your own hand-over file under its fixed name
```

Hand-over files and their fixed names are listed in section 4 of each workstream document. `shared_dataset/` (citations, inspections, facilities, penalties_linked, report_texts) holds WS1's building blocks; only WS1, and WS4 for the inspection frequency, read it directly (`load("inspections")`). All files join on `ccn`. Every column is described in `COLUMNS.xlsx` in `04 Dataset`.

## Folders

| Folder | Workstream |
| --- | --- |
| `ws1_data/` | WS1 Data and language model: builds the dataset, later the language model run |
| `ws2_differences/` | WS2 Measuring the differences |
| `ws3_drivers/` | WS3 Drivers |
| `ws4_policies/` | WS4 Consequences and policies |

## Rules

- Work only in your own folder. Shared helpers go into `config.py` after a short message to the team.
- Never commit data: no parquet, csv or xlsx files (the `.gitignore` blocks them).
- Commit small steps with a clear message, for example "WS2: add multilevel model on test set". Pull before you start, push when you stop.
- Every number in the thesis must come from a script in this repository.
- Run analyses as the analysis plan says (section 3 of your workstream document); anything else is labelled exploratory.
- Code, comments and documentation in English.
