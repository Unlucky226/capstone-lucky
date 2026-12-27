# Who should get a follow-up call after a diabetes hospital stay?

Capstone report. Every number here comes from capstone.ipynb, run top to bottom with fixed seeds.

## 1. The question and the decision

**Question.** Given what is in a diabetic patient's hospital record at discharge, can we predict who will be readmitted within 30 days? And is that prediction good enough to choose who gets a nurse's follow-up phone call?

**The decision it supports.** After discharge, a diabetes team phones patients to check medicines, symptoms and appointments. The team has capacity to call **one discharge in ten**. A model is useful if it puts more of the patients who would otherwise come back into that 10%.

**Metric: recall at a 10% budget.** This is the share of all 30-day readmissions found among the 10% of discharges the model ranks highest. It matches the decision exactly: the team has a fixed number of calls, and each call either reaches a patient at risk or does not.
* **Accuracy is useless here.** Predicting "nobody returns" is 88.6% accurate and finds no one.
* **ROC-AUC and PR-AUC are reported as well,** but they average over budgets the team does not have.

**Success threshold, written down before modelling.** The model is worth using only if both of these hold:
1. Its top 10% holds at least 20% of all readmissions, twice what random calling finds.
2. It beats a rule a clinician could apply with no model, "call the patients with the most hospital stays in the past year", by more than the fold-to-fold spread.

If the model fails the second test, the recommendation is the rule.

## 2. The data

| | |
|---|---|
| Name | Diabetes 130-US Hospitals for Years 1999-2008 (Strack et al., 2014) |
| Source | UCI Machine Learning Repository, DOI 10.24432/C5230J. Read from an unmodified copy in the Fairlearn project's GitHub repository |
| Licence | Creative Commons Attribution 4.0 (CC BY 4.0) |
| Size | 101,766 hospital stays, 71,518 patients, 50 columns |
| Target | readmitted: "<30" (11.2% of rows) is the positive class; ">30" and "NO" are negative |

**One row is one hospital stay**, not one patient. Here is one, with its 22 "No" medication columns left out: a Caucasian female aged 10-20, emergency admission, 3 days in hospital, 59 lab tests, 18 medications, no visits in the previous year, primary diagnosis ICD-9 276 (fluid and electrolyte disorder), HbA1c not measured, insulin dose raised, discharged home, readmitted after more than 30 days (a negative).

**What is wrong with it, and what was done:**

| Problem | Decision |
|---|---|
| Patients repeat: 23.5% of patients have more than one stay, up to 40, covering 46.2% of rows | Split by patient, so no person is in both training and test |
| 2,423 stays end in death or hospice | Removed: these patients cannot be readmitted, and a call is not the intervention for them |
| Weight is 96.9% missing | Dropped |
| Payer (39.6%) and medical specialty (49.1%) missing | Kept, with "missing" as its own category |
| HbA1c "None" (83%) and glucose "None" (95%) | Kept as "not measured": the test was not done, which is not the same as a missing value |
| About 700 distinct ICD-9 diagnosis codes | Grouped into 9 disease families, as in Strack et al. |
| 23 medication columns, mostly "No" | The 7 common ones kept, the rest summarised as two counts |
| No dates | A time-based split is impossible (see limitations) |
| 3 rows with gender "Unknown/Invalid" | Removed |

After cleaning: **99,340 stays from 69,987 patients**, 32 features, readmission rate 11.39%.

**External check of the cleaning.** Rebuilding the paper's own cohort (deaths and hospice removed, first stay per patient) gives:
* **69,990 stays**, against the paper's 69,984.
* **HbA1c measured in 18.4%**, the same as the paper.
* **The same direction for the HbA1c link:** measured 8.4% readmitted, not measured 9.1%. The gap is largest for a primary diabetes diagnosis (7.2% against 10.2%) and reversed for circulatory diagnoses (10.2% against 9.6%). This agrees with the paper's finding that the link depends on primary diagnosis.

## 3. Method

**Split, decided before any model was fitted.**
* Patients were assigned whole to train (59,605 stays), validation (19,868) or test (19,867), using a stratified group split. Each part has a readmission rate of 11.39%, and no patient appears in two parts.
* All tuning used validation.
* The test set was scored once, in one cell, after the model had been chosen.

**No leakage through preprocessing.** Everything that learns from data sits inside each model's scikit-learn Pipeline and is fitted on training rows only: one-hot categories, rare-category pooling (under 20 rows), the log transform and standardisation. The cleaning module learns nothing; it applies fixed rules.

**Leakage checked for.**
* **Repeat patients.** With a row split, 41.1% of validation stays belong to a patient also seen in training, and recall at 10% rises from 0.242 to 0.245. The inflation is small, because no feature identifies the patient, but grouping by patient is what deployment looks like.
* **Information from after discharge.** Every feature is something known at discharge. None comes from after it.

**Baselines first, then three models of increasing complexity:**

| Model | Settings tried on validation |
|---|---|
| Always "not readmitted" | none |
| Random calling | 200 random orders |
| Clinician's rule: prior inpatient stays, ties broken by emergency then outpatient visits | none, no training |
| Logistic regression | C in {0.001, 0.01, 0.03, 0.1, 0.3, 1} |
| Gradient-boosted trees (HistGradientBoosting) | 6 combinations of learning rate, leaf count and minimum leaf size. Early stopping on 10% of training |
| Neural network (two hidden layers, 64 and 32 units) | L2 penalty alpha in {0.0001, 0.01, 1}. Early stopping |

**Choosing a model.**
* Settings were chosen by validation recall at 10%, with ties broken by PR-AUC.
* The three tuned models were then re-scored on five patient-grouped folds of the training and validation rows. The family with the best mean was taken to the test set.
* A difference counts as "clear" only if the mean fold difference is bigger than its standard deviation and one model wins every fold.

All seeds are fixed at 42. The full run takes about 5 minutes on a 2-core machine.

## 4. Results

**Five-fold cross-validation** (training and validation rows only), recall at a 10% budget:

| Model | Mean | sd | Against the rule |
|---|---|---|---|
| Clinician's rule | 0.210 | 0.010 | |
| Logistic regression | 0.230 | 0.004 | +0.020, wins 5 of 5, clear |
| Neural network | 0.229 | 0.009 | +0.019, wins 5 of 5, clear |
| **Gradient boosting** | **0.242** | 0.005 | **+0.033, wins 5 of 5, clear** |

Boosting beat logistic regression on all 5 folds (by +0.013, sd 0.003). Its lead over the network was not shown (4 of 5 folds). **Boosting was chosen.**

**Test set, scored once.** 19,867 stays, 2,263 readmissions, 1,987 calls:

| Model | Recall at 10% | Readmissions found | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|
| Always "not readmitted" | 0.000 | 0 | 0.500 | 0.114 | 0.114 |
| Random calling | 0.100 | about 226 | 0.500 | 0.114 | |
| Clinician's rule | 0.205 | 463 | 0.612 | 0.187 | |
| Logistic regression | 0.234 | 529 | 0.663 | 0.215 | 0.097 |
| Neural network | 0.221 | 500 | 0.653 | 0.206 | 0.098 |
| **Gradient boosting (chosen)** | **0.238** | **538** | **0.666** | **0.225** | **0.096** |

![Share of readmissions found at each calling budget, test set](figures/recall_by_budget.png)

**Against the thresholds:**

| Test | Result | |
|---|---|---|
| At least 20% of readmissions in the top 10% | 23.8% | **Pass** |
| Beats the rule by more than the fold spread | +3.3 points against an sd of 1.1. That is 75 more readmissions reached with the same 1,987 calls | **Pass** |

**Is it good enough to use?**
* **For ranking a call list, yes, modestly.** 27.1% of the people called would have been readmitted, against a base rate of 11.4%.
* **The scores are well calibrated** (expected calibration error 0.005), so a score can be read as a probability.
* **But three in four readmissions are still not called.** ROC-AUC of 0.666 is a weak separator, and the model is not a diagnostic.
* **Logistic regression is almost as good** on test: 9 fewer readmissions found. It would be a reasonable simpler choice.

## 5. Error analysis

**Confusion at the operating point** (test set, top 10% called):

| | Not called | Called |
|---|---|---|
| Not readmitted | 16,155 | 1,449 |
| Readmitted within 30 days | 1,725 | 538 |

**The worst predictions, one by one.**
* **The most confident false alarms are of two kinds.**
  * Patients in their 30s with 13 or 14 prior inpatient stays, or 22 to 25 emergency visits. They did not return within 30 days, at least not to a hospital in this database. A readmission elsewhere would be invisible, so some of these may be real readmissions.
  * Patients transferred to another short-term hospital.
* **The most confident misses look ordinary:** no prior visits, 1 to 4 days in hospital, discharged home, HbA1c mostly not measured. Nothing in the record separates them from thousands of similar patients who did not return.

**Pattern 1: the model finds frequent attenders and misses first-timers.**
* Readmissions it caught had 3.2 prior-year inpatient stays on average; those it missed had 0.58.
* 59.7% of missed readmissions had no prior stay at all, against 18.2% of those caught.
* Prior inpatient stays are also the strongest feature. Shuffling them costs 8.5 points of recall at 10%, and discharge destination costs 6.0.
* On validation, removing all prior-visit counts drops the model to 0.203, the rule's level. So the rest of the record holds about as much signal as visit history alone, and the model wins by combining the two.

**Pattern 2: half the calls go to patients who are not going home.**
* 1,044 of the 1,987 calls (53%) go to patients discharged to a facility or elsewhere, though they are only 27% of stays.
* Rehabilitation-facility discharges are 400 stays with 27.5% readmitted. 74.5% of them get a call, and they account for 14.4% of all false alarms.
* A phone call to the patient is the wrong intervention for someone in a care facility. The model is right that these patients are high risk, but the question was framed for the wrong population.

**Subgroup performance (fairness finding).** Recall within each group is the share of that group's readmissions that get a call.

| Group | Readmissions | Readmission rate | Share called | Recall (se) | ROC-AUC within group |
|---|---|---|---|---|---|
| Age under 40 | 129 | 10.6% | 14.3% | 0.403 (0.043) | 0.724 |
| Age 40-59 | 533 | 10.0% | 9.8% | 0.278 (0.019) | 0.682 |
| Age 60-79 | 1,110 | 11.7% | 10.3% | 0.233 (0.013) | 0.658 |
| **Age 80+** | 491 | **12.9%** | **8.1%** | **0.161 (0.017)** | **0.621** |
| Female | 1,207 | 11.5% | 9.8% | 0.232 (0.012) | 0.664 |
| Male | 1,056 | 11.3% | 10.2% | 0.244 (0.013) | 0.667 |
| African American | 407 | 10.8% | 11.9% | 0.268 (0.022) | 0.668 |
| Caucasian | 1,731 | 11.7% | 9.8% | 0.235 (0.010) | 0.662 |

**The oldest patients are under-served.**
* They have the highest readmission rate, but get the fewest calls and the lowest recall. The gap to ages 60-79 is about 3 standard errors.
* Their scores are calibrated (12.2% predicted, 12.9% observed), so this is not bias in the scores. The ranking within the group is weaker, because their readmissions depend less on prior stays.
* A single hospital-wide list therefore routes calls away from people over 80.
* **The size of the gap depends on the split.** Re-running everything with seed 7 gave a new split. Over-80s again had the lowest recall, but the gap to ages 60-79 shrank to 0.200 against 0.229, about 1.3 standard errors. The direction is consistent; how big the gap is remains uncertain.

**The headline result is robust to the split.** With seed 7, boosting was chosen again and passed both thresholds: test recall 0.236 against the rule's 0.213, with a cross-validated sd of the difference of 0.008.

**Other groups.**
* Gender shows no meaningful gap.
* Hispanic, Other and missing-race groups have 34 to 43 readmissions each, too few to judge. Missing race, at 5.4%, is 2 out of 37.

## 6. Limitations

* **No dates.** The test set is drawn from the same 1999-2008 period as training, so it says nothing about drift. Practice has changed since then: for example, US penalties for readmissions began in 2012, after this data was collected. Performance on current patients is unknown.
* **Readmission only counts the same hospital network.** Patients readmitted elsewhere are labelled negative, so recall is measured against an incomplete target.
* **The outcome is observational.** A higher score means "came back more often without an intervention", not "will benefit from a call". Whether calls prevent readmissions needs a trial.
* **The 10% budget is an assumption.** Results at other budgets are in the figure. On the test set, the model finds more readmissions than the rule at every budget from 1% to 50%.
* **Payer is partly a hospital marker.** Whether payer is recorded depends on the hospital, so some signal may be site-specific and may not transfer to a new hospital.
* **"First encounter" uses the order of encounter IDs.** This is assumed to follow time, but the dataset does not state it.
* **Subgroups are small** for some races and for Medicaid, so those rates have wide uncertainty.
* **Only one test split.** It is large (2,263 readmissions), but the test recall still has a standard error of about 1 point.

## 7. With another month

1. **Restrict the population to patients discharged home**, with or without home health care. Retrain and re-rank, so that calls reach the people a call can help. Compare recall and readmissions reached per call with the current list.
2. **Fix the age gap.** Try budgets set per age band, or ranking within bands, and report the trade-off: how many readmissions overall are lost against how many more over-80s are reached.
3. **Validate by hospital.** The public file has no hospital ID, so this needs data access. Hold out whole sites to test whether the model transfers to a new hospital.
4. **A small deployed demo.** A page where a nurse enters a discharge and sees the score and its main drivers.
5. **Turn the HbA1c finding into a feature question.** Measuring HbA1c is associated with lower readmission for primary diabetes diagnoses. Check whether an interaction between primary diagnosis and HbA1c measurement improves the model, or only explains it.

## Reference

Strack B., DeShazo J. P., Gennings C., Olmo J. L., Ventura S., Cios K. J., Clore J. N. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. BioMed Research International, 2014, 781670.
