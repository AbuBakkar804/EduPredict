"""
feature_engineering.py - derived features and the feature lists used by the models.

Derived features for the dropout dataset (all computed from existing columns):
  cu1_approval_rate     approved / enrolled units in the 1st semester (0 if nothing enrolled)
  cu2_approval_rate     same for the 2nd semester
  total_enrolled        cu1_enrolled + cu2_enrolled
  total_approved        cu1_approved + cu2_approved
  overall_approval_rate total_approved / total_enrolled
  avg_grade             mean of the semester grades that are > 0 (0-20 scale; 0 = no grade)
  grade_trend           cu2_grade - cu1_grade
  age_group             age bins used for filtering and charts (not a model input)

Two feature sets are defined for the dropout model:
  EARLY  - information available at enrolment (no university results yet).
           Useful as an early-warning model before the first semester ends.
  FULL   - EARLY + first-year curricular-unit results + derived academic features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Dropout dataset feature groups
# ----------------------------------------------------------------------------
NOMINAL_CODED = [  # integer codes with no order -> one-hot encoded
    "marital_status", "application_mode", "course", "previous_qualification",
    "nationality", "mother_qualification", "father_qualification",
    "mother_occupation", "father_occupation",
]
BINARY = [
    "daytime_attendance", "displaced", "educational_special_needs", "debtor",
    "tuition_fees_up_to_date", "gender", "scholarship_holder", "international",
]
NUMERIC_ENROLMENT = [
    "application_order", "previous_qualification_grade", "admission_grade",
    "age_at_enrollment", "unemployment_rate", "inflation_rate", "gdp",
]
CURRICULAR = [
    "cu1_credited", "cu1_enrolled", "cu1_evaluations", "cu1_approved", "cu1_grade",
    "cu1_without_evaluations", "cu2_credited", "cu2_enrolled", "cu2_evaluations",
    "cu2_approved", "cu2_grade", "cu2_without_evaluations",
]
ENGINEERED = [
    "cu1_approval_rate", "cu2_approval_rate", "total_enrolled", "total_approved",
    "overall_approval_rate", "avg_grade", "grade_trend",
]

EARLY_FEATURES = NOMINAL_CODED + BINARY + NUMERIC_ENROLMENT
FULL_FEATURES = EARLY_FEATURES + CURRICULAR + ENGINEERED

FEATURE_SETS = {
    "full": {
        "features": FULL_FEATURES,
        "title": "Full model (enrolment data + 1st-year results)",
        "short": "Full (after year 1)",
    },
    "early": {
        "features": EARLY_FEATURES,
        "title": "Early-warning model (enrolment data only)",
        "short": "Early warning (at enrolment)",
    },
}

AGE_BINS = [0, 19, 22, 26, 35, 200]
AGE_LABELS = ["17-19", "20-22", "23-26", "27-35", "36+"]


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    """num / den, with 0 where den == 0."""
    num = num.astype(float)
    den = den.astype(float)
    return pd.Series(np.where(den > 0, num / den.replace(0, np.nan), 0.0), index=num.index).fillna(0.0)


def add_dropout_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with the engineered features added."""
    out = df.copy()
    if all(c in out.columns for c in CURRICULAR):
        out["cu1_approval_rate"] = _safe_ratio(out["cu1_approved"], out["cu1_enrolled"]).clip(0, 1)
        out["cu2_approval_rate"] = _safe_ratio(out["cu2_approved"], out["cu2_enrolled"]).clip(0, 1)
        out["total_enrolled"] = out["cu1_enrolled"] + out["cu2_enrolled"]
        out["total_approved"] = out["cu1_approved"] + out["cu2_approved"]
        out["overall_approval_rate"] = _safe_ratio(out["total_approved"], out["total_enrolled"]).clip(0, 1)
        grades = out[["cu1_grade", "cu2_grade"]].astype(float).where(lambda g: g > 0)
        out["avg_grade"] = grades.mean(axis=1).fillna(0.0)
        out["grade_trend"] = out["cu2_grade"].astype(float) - out["cu1_grade"].astype(float)
    if "age_at_enrollment" in out.columns:
        out["age_group"] = pd.cut(out["age_at_enrollment"], bins=AGE_BINS, labels=AGE_LABELS).astype(str)
    return out


# ----------------------------------------------------------------------------
# Secondary dataset (Student Performance) feature groups
# ----------------------------------------------------------------------------
PERF_CATEGORICAL = [
    "subject", "school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob",
    "reason", "guardian", "schoolsup", "famsup", "paid", "activities", "nursery",
    "higher", "internet", "romantic",
]
PERF_NUMERIC = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
    "freetime", "goout", "Dalc", "Walc", "health", "absences",
]
PERF_PRIOR_GRADES = ["G1", "G2"]
PERF_TARGET = "G3"

PERF_FEATURE_SETS = {
    "with_prior": {
        "features": PERF_CATEGORICAL + PERF_NUMERIC + PERF_PRIOR_GRADES,
        "title": "With period grades G1 and G2",
    },
    "no_prior": {
        "features": PERF_CATEGORICAL + PERF_NUMERIC,
        "title": "Without period grades (background & habits only)",
    },
}


def add_performance_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derived columns for the secondary dataset (for analysis, not leaking into models)."""
    out = df.copy()
    if "G3" in out.columns:
        out["pass_fail"] = np.where(out["G3"] >= 10, "Pass", "Fail")
        out["grade_band"] = pd.cut(
            out["G3"], bins=[-1, 9, 13, 15, 20],
            labels=["Fail (0-9)", "Sufficient (10-13)", "Good (14-15)", "Excellent (16-20)"],
        ).astype(str)
    if {"Medu", "Fedu"} <= set(out.columns):
        out["parent_edu"] = out["Medu"] + out["Fedu"]
    if {"Dalc", "Walc"} <= set(out.columns):
        out["alcohol_index"] = (out["Dalc"] + out["Walc"]) / 2
    return out
