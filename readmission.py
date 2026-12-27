"""
Data loading, cleaning and feature construction for the readmission capstone.
Everything here is deterministic and learns nothing from the data: no imputation values, no scaling, no
category lists are fitted here. Anything that learns lives in the scikit-learn pipelines in the notebook,
fitted on training rows only.

    from readmission import load_raw, clean, make_features
"""
import os
import urllib.request

import pandas as pd

URL = "https://raw.githubusercontent.com/fairlearn/talks/main/2021_scipy_tutorial/data/diabetic_data.csv"
LOCAL = os.path.join("data", "diabetic_data.csv")

# discharge_disposition_id codes (from the dataset's IDs_mapping.csv, published with it on UCI)
DIED_OR_HOSPICE = {11: "expired", 13: "hospice / home", 14: "hospice / medical facility",
                   19: "expired at home", 20: "expired in a medical facility", 21: "expired, place unknown"}
DISCHARGE_GROUP = {1: "home", 6: "home with home health care", 3: "skilled nursing facility"}
DISCHARGE_NAMES = {1: "home", 2: "transferred to another short-term hospital", 3: "skilled nursing facility",
                   4: "intermediate care facility", 5: "another type of inpatient care", 6: "home with home health care",
                   7: "left against medical advice", 18: "not recorded (NULL)", 22: "rehabilitation facility",
                   23: "long-term care hospital", 25: "not mapped", 28: "psychiatric hospital"}

MEDICATIONS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
               "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose", "miglitol",
               "troglitazone", "tolazamide", "examide", "citoglipton", "insulin", "glyburide-metformin",
               "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]
COMMON_MEDS = ["metformin", "glipizide", "glyburide", "glimepiride", "pioglitazone", "rosiglitazone", "insulin"]


def load_raw():
    """The UCI file. Only '?' marks a missing value: 'None' in A1Cresult means 'not measured' and is kept."""
    if not os.path.exists(LOCAL):
        os.makedirs("data", exist_ok=True)
        urllib.request.urlretrieve(URL, LOCAL)          # saved byte for byte, unmodified
    raw = pd.read_csv(LOCAL, keep_default_na=False, na_values=["?"], low_memory=False)
    assert raw.shape == (101766, 50), f"unexpected file shape {raw.shape}: delete {LOCAL} and run again"
    return raw


def clean(raw):
    """Row-level cleaning. Returns the cleaned frame and a table of what each step removed and why."""
    log = []
    def step(name, keep, df, why):
        log.append({"step": name, "rows removed": int((~keep).sum()), "rows left": int(keep.sum()), "why": why})
        return df[keep].copy()

    df = raw.copy()
    df = step("died or discharged to hospice", ~df["discharge_disposition_id"].isin(DIED_OR_HOSPICE), df,
              "these patients cannot be readmitted, and a follow-up call is not the right intervention")
    df = step("gender unknown/invalid", df["gender"] != "Unknown/Invalid", df, "3 rows; not a usable value")
    df = df.reset_index(drop=True)
    return df, pd.DataFrame(log)


def icd9_group(code):
    """Strack et al. (2014) grouping of ICD-9 codes into the main disease families."""
    if pd.isna(code):
        return "missing"
    if str(code).startswith(("V", "E")):
        return "other"
    x = float(code)
    if 390 <= x <= 459 or int(x) == 785:
        return "circulatory"
    if 460 <= x <= 519 or int(x) == 786:
        return "respiratory"
    if 520 <= x <= 579 or int(x) == 787:
        return "digestive"
    if int(x) == 250:
        return "diabetes"
    if 800 <= x <= 999:
        return "injury"
    if 710 <= x <= 739:
        return "musculoskeletal"
    if 580 <= x <= 629 or int(x) == 788:
        return "genitourinary"
    if 140 <= x <= 239:
        return "neoplasms"
    return "other"


def make_features(df):
    """Encounter-level features, all known at discharge. Returns X (features), y (readmitted within 30 days),
    groups (patient id, so that one patient never sits on both sides of a split)."""
    X = pd.DataFrame(index=df.index)
    # demographics
    X["age"] = df["age"].str.extract(r"\[(\d+)-")[0].astype(float) + 5          # band midpoint, years
    X["gender"] = df["gender"]
    X["race"] = df["race"].fillna("missing")
    # the admission
    X["admission_type"] = df["admission_type_id"].astype(str)
    X["admission_source"] = df["admission_source_id"].astype(str)
    X["discharge_to"] = df["discharge_disposition_id"].astype(str)
    X["payer"] = df["payer_code"].fillna("missing")
    X["specialty"] = df["medical_specialty"].fillna("missing")
    for c in ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_diagnoses"]:
        X[c] = df[c].astype(float)
    # prior-year use of care
    for c in ["number_outpatient", "number_emergency", "number_inpatient"]:
        X[c] = df[c].astype(float)
    # diagnoses
    for c in ["diag_1", "diag_2", "diag_3"]:
        X[c + "_group"] = df[c].map(icd9_group)
    # lab tests: 'None' = not measured, which is information in itself
    X["A1C"] = df["A1Cresult"]
    X["glucose_serum"] = df["max_glu_serum"]
    # medications: the common ones individually, the rest summarised
    for m in COMMON_MEDS:
        X["med_" + m] = df[m]
    X["n_diabetes_meds"] = (df[MEDICATIONS] != "No").sum(axis=1).astype(float)
    X["n_dose_changes"] = df[MEDICATIONS].isin(["Up", "Down"]).sum(axis=1).astype(float)
    X["med_change"] = df["change"]
    X["on_diabetes_meds"] = df["diabetesMed"]
    y = (df["readmitted"] == "<30").astype(int)
    return X, y, df["patient_nbr"]


NUMERIC = ["age", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
           "number_diagnoses", "number_outpatient", "number_emergency", "number_inpatient",
           "n_diabetes_meds", "n_dose_changes"]
