"""
preprocessing.py - cleaning, validation, outlier detection and the sklearn
preprocessing pipeline.

Cleaning steps (applied to the UCI data and to any uploaded CSV):
  1. Standardise column names (original UCI names -> short snake_case names).
  2. Check the schema: which expected columns are missing / unexpected.
  3. Convert columns to numbers where they should be numbers.
  4. Handle missing values: median for numeric columns, most frequent value
     for categorical columns (the UCI files have none, uploads might).
  5. Remove exact duplicate rows.
  6. Detect outliers with the IQR rule. Outliers are REPORTED, not deleted:
     in this data, extreme values (e.g. a 70-year-old student, 0 approved units)
     are real and informative, so dropping them would bias the model.

Encoding and scaling are NOT done here on the whole dataset. They are part of the
sklearn Pipeline (build_preprocessor) and are fitted on the training split only,
which prevents information from the test set leaking into training.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.codebook import DROPOUT_RENAME, decode, CODE_MAPS
from src import feature_engineering as fe

DROPOUT_REQUIRED = [c for c in DROPOUT_RENAME.values() if c != "target"]
PERFORMANCE_REQUIRED = [c for c in fe.PERF_CATEGORICAL if c != "subject"] + fe.PERF_NUMERIC


@dataclass
class CleaningReport:
    """What happened during cleaning - shown in the app and in reports."""
    rows_in: int = 0
    rows_out: int = 0
    duplicates_removed: int = 0
    missing_before: dict = field(default_factory=dict)
    imputed: dict = field(default_factory=dict)
    coerced_to_nan: dict = field(default_factory=dict)
    missing_columns: list = field(default_factory=list)
    extra_columns: list = field(default_factory=list)
    has_target: bool = False
    invalid_target_rows: int = 0

    def as_dict(self) -> dict:
        return self.__dict__.copy()


# ----------------------------------------------------------------------------
# Schema handling
# ----------------------------------------------------------------------------
def standardise_dropout_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Accept either the original UCI header or the project's snake_case header."""
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out.rename(columns={k: v for k, v in DROPOUT_RENAME.items() if k in out.columns})


def validate_schema(df: pd.DataFrame, kind: str = "dropout") -> dict:
    """
    Compare df's columns to what the trained model expects.
    Returns {"ok": bool, "missing": [...], "extra": [...], "has_target": bool}.
    """
    if kind == "dropout":
        cols = set(standardise_dropout_columns(df).columns)
        required, target = DROPOUT_REQUIRED, "target"
        known = set(required) | {"target"} | set(fe.ENGINEERED) | {"age_group"}
    elif kind == "performance":
        cols = set(df.columns)
        required, target = PERFORMANCE_REQUIRED, "G3"
        known = set(required) | {"subject", "G1", "G2", "G3"}
    else:
        raise ValueError("kind must be 'dropout' or 'performance'")
    missing = [c for c in required if c not in cols]
    extra = sorted(c for c in cols if c not in known)
    return {"ok": not missing, "missing": missing, "extra": extra, "has_target": target in cols}


def detect_dataset_kind(df: pd.DataFrame) -> str | None:
    """Guess whether an uploaded CSV is the dropout or the performance dataset."""
    d = validate_schema(df, "dropout")
    p = validate_schema(df, "performance")
    if len(d["missing"]) <= len(DROPOUT_REQUIRED) // 2 and len(d["missing"]) <= len(p["missing"]):
        return "dropout"
    if len(p["missing"]) <= len(PERFORMANCE_REQUIRED) // 2:
        return "performance"
    return None


# ----------------------------------------------------------------------------
# Cleaning
# ----------------------------------------------------------------------------
def _impute_in_place(df: pd.DataFrame, numeric: list, categorical: list, report: CleaningReport) -> None:
    for col in numeric:
        n = int(df[col].isna().sum())
        if n:
            value = df[col].median()
            df[col] = df[col].fillna(value)
            report.imputed[col] = f"{n} value(s) -> median {value:.3g}"
    for col in categorical:
        n = int(df[col].isna().sum())
        if n:
            value = df[col].mode(dropna=True).iloc[0] if df[col].notna().any() else "unknown"
            df[col] = df[col].fillna(value)
            report.imputed[col] = f"{n} value(s) -> most frequent '{value}'"


def clean_dropout(df_raw: pd.DataFrame, drop_duplicates: bool = True) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean a dropout-schema DataFrame. Missing required columns are reported, not invented."""
    report = CleaningReport(rows_in=len(df_raw))
    df = standardise_dropout_columns(df_raw)
    schema = validate_schema(df, "dropout")
    report.missing_columns, report.extra_columns, report.has_target = (
        schema["missing"], schema["extra"], schema["has_target"])

    present = [c for c in DROPOUT_REQUIRED if c in df.columns]
    report.missing_before = {c: int(v) for c, v in df[present].isna().sum().items() if v}
    for col in present:
        before = df[col].isna().sum()
        df[col] = pd.to_numeric(df[col], errors="coerce")
        bad = int(df[col].isna().sum() - before)
        if bad:
            report.coerced_to_nan[col] = bad

    categorical = [c for c in fe.NOMINAL_CODED + fe.BINARY if c in present]
    numeric = [c for c in present if c not in categorical]
    _impute_in_place(df, numeric, categorical, report)
    for col in categorical:
        df[col] = df[col].round().astype(int)

    if report.has_target:
        df["target"] = df["target"].astype(str).str.strip().str.capitalize()
        valid = df["target"].isin(["Dropout", "Enrolled", "Graduate"])
        report.invalid_target_rows = int((~valid).sum())
        df = df[valid]

    if drop_duplicates:
        n = len(df)
        df = df.drop_duplicates()
        report.duplicates_removed = n - len(df)

    df = fe.add_dropout_features(df).reset_index(drop=True)
    report.rows_out = len(df)
    return df, report


def clean_performance(df_raw: pd.DataFrame, drop_duplicates: bool = True) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean a Student-Performance-schema DataFrame."""
    report = CleaningReport(rows_in=len(df_raw))
    df = df_raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    schema = validate_schema(df, "performance")
    report.missing_columns, report.extra_columns, report.has_target = (
        schema["missing"], schema["extra"], schema["has_target"])
    if "subject" not in df.columns:
        df.insert(0, "subject", "Unknown")

    numeric = [c for c in fe.PERF_NUMERIC + ["G1", "G2", "G3"] if c in df.columns]
    categorical = [c for c in fe.PERF_CATEGORICAL if c in df.columns]
    report.missing_before = {c: int(v) for c, v in df[numeric + categorical].isna().sum().items() if v}
    for col in numeric:
        before = df[col].isna().sum()
        df[col] = pd.to_numeric(df[col], errors="coerce")
        bad = int(df[col].isna().sum() - before)
        if bad:
            report.coerced_to_nan[col] = bad
    for col in categorical:
        df[col] = df[col].astype("string").str.strip().astype(object).where(df[col].notna(), np.nan)
    _impute_in_place(df, [c for c in numeric if c not in ("G1", "G2", "G3")], categorical, report)
    for g in ("G1", "G2", "G3"):  # never impute the grades themselves
        if g in df.columns:
            df = df[df[g].notna()]

    if drop_duplicates:
        n = len(df)
        df = df.drop_duplicates()
        report.duplicates_removed = n - len(df)
    df = fe.add_performance_features(df).reset_index(drop=True)
    report.rows_out = len(df)
    return df, report


# ----------------------------------------------------------------------------
# Outliers
# ----------------------------------------------------------------------------
def detect_outliers_iqr(df: pd.DataFrame, columns: list[str], k: float = 1.5) -> pd.DataFrame:
    """
    IQR rule: a value is an outlier if it lies below Q1 - k*IQR or above Q3 + k*IQR.
    Returns one row per column with the bounds and the number/percentage of outliers.
    """
    rows = []
    for col in columns:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        n_out = int(((s < lo) | (s > hi)).sum())
        rows.append({"feature": col, "Q1": q1, "Q3": q3, "IQR": iqr, "lower_bound": lo,
                     "upper_bound": hi, "outliers": n_out, "outlier_pct": 100 * n_out / len(s)})
    return pd.DataFrame(rows).sort_values("outliers", ascending=False).reset_index(drop=True)


def outlier_mask(df: pd.DataFrame, columns: list[str], k: float = 1.5) -> pd.Series:
    """Boolean Series: True where a row has at least one IQR outlier in `columns`."""
    mask = pd.Series(False, index=df.index)
    for col in columns:
        s = pd.to_numeric(df[col], errors="coerce")
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        mask |= (s < q1 - k * iqr) | (s > q3 + k * iqr)
    return mask


# ----------------------------------------------------------------------------
# sklearn preprocessing pipeline
# ----------------------------------------------------------------------------
def build_preprocessor(numeric: list[str], categorical: list[str], scale: bool = True) -> ColumnTransformer:
    """
    numeric     -> median imputation (+ standard scaling when scale=True)
    categorical -> most-frequent imputation + one-hot encoding.
                   Categories seen fewer than 10 times in training are grouped
                   into one 'infrequent' column; unseen categories are ignored.
    Scaling matters for Logistic Regression; tree models do not need it but are
    not harmed by it, so one preprocessor is shared by all models.
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                                 sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", Pipeline(num_steps), numeric), ("cat", cat_pipe, categorical)],
        verbose_feature_names_out=True,
    )


def split_feature_types_dropout(features: list[str]) -> tuple[list[str], list[str]]:
    categorical = [f for f in features if f in fe.NOMINAL_CODED]
    numeric = [f for f in features if f not in categorical]
    return numeric, categorical


def split_feature_types_performance(features: list[str]) -> tuple[list[str], list[str]]:
    categorical = [f for f in features if f in fe.PERF_CATEGORICAL]
    numeric = [f for f in features if f not in categorical]
    return numeric, categorical


def decoded_dropout(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of df with integer codes replaced by readable labels (for display/export)."""
    out = df.copy()
    for col in CODE_MAPS:
        if col in out.columns:
            out[col] = out[col].map(lambda v, c=col: decode(c, v))
    return out
