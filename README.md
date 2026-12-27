# Capstone: predicting 30-day readmission to target follow-up calls

**Question.** Given a diabetic patient's hospital record at discharge, can we predict who will be readmitted within 30 days? And is that good enough to choose which 10% of discharges get a nurse's follow-up call?

**Answer.** Yes, modestly. On the untouched test set the chosen model, gradient boosting, puts 23.8% of readmissions in its top 10%. That is 538 patients reached with 1,987 calls. Random calling would reach about 226, and the simple rule "call the patients with the most hospital stays last year" reaches 463. Both success thresholds set in advance are met. The full write-up is in report.md.

## Data and licence

| | |
|---|---|
| Dataset | Diabetes 130-US Hospitals for Years 1999-2008 (Strack et al., 2014) |
| Original source | UCI Machine Learning Repository, DOI 10.24432/C5230J |
| Licence | CC BY 4.0 (Creative Commons Attribution 4.0 International) |
| File used | diabetic_data.csv, 101,766 rows by 50 columns, about 19 MB |

**You do not need to download anything.** On first run, readmission.py fetches an unmodified copy of the UCI file from the Fairlearn project's GitHub repository and saves it as data/diabetic_data.csv. Later runs read the saved copy.

**If you are offline,** download the dataset zip from the UCI page for this dataset (id 296), unzip it, and put diabetic_data.csv in a folder called data inside this folder.

## Files

| File | What it is |
|---|---|
| capstone.ipynb | The whole analysis, top to bottom: question, data, split, baselines, models, test, error analysis, checks |
| readmission.py | Loading, cleaning and feature building. Fixed rules only; it learns nothing from the data |
| report.md | The report (7 sections) |
| defence_notes.md | Likely defence questions, and how to make live changes |
| figures/recall_by_budget.png | Written by the notebook |
| requirements.txt | Library versions it was tested with |

## How to run

Use Python 3.12 or 3.13. From this folder:

    python -m venv .venv
    .venv\Scripts\activate          (on Mac or Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    jupyter nbconvert --to notebook --execute --inplace capstone.ipynb

You can also open capstone.ipynb in VS Code or Jupyter and use Run All. Choose the .venv kernel.

**Runtime:** about 5 minutes on a 2-core laptop. Most of it is tuning and the 5-fold checks.

**Reproducibility:**
* All seeds are fixed at 42, so the numbers repeat exactly.
* There are no absolute paths.
* The notebook must be run from this folder, because it imports readmission.py from here.

## What to look at

| Notebook section | What it shows |
|---|---|
| 1 | The question and the success threshold, written before modelling |
| 3 | The patient-grouped 60/20/20 split. It checks that no patient appears in two parts |
| 4 | Baselines: always "no" (88.6% accurate, finds nobody), random calling, the clinician's rule |
| 5 | Tuning table, then a 5-fold check that picks the model before the test set is opened |
| 6 | The single test-set evaluation, and the pass or fail against the thresholds |
| 7 | Confusion matrix, the worst predictions, who gets missed, and performance by age, race, gender, insurance and discharge destination |
| 9 | What a row split would have leaked, and what happens when the strongest features are removed |
| 10 | The cleaning reproduces the cohort published by Strack et al. (2014): 69,990 against 69,984 stays, and HbA1c measured in 18.4% |

A \_\_pycache\_\_ folder appears after the first run. It is Python's cache of readmission.py, and .gitignore keeps it, and the downloaded data, out of git.
