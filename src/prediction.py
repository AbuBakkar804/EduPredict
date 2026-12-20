"""
prediction.py - using the saved models.

A "model bundle" is the dict saved by train_models.py:
  pipeline   fitted sklearn Pipeline (preprocessing + model)
  classes    class order of predict_proba, e.g. ['Dropout', 'Enrolled', 'Graduate']
  features   list of input columns the pipeline expects
  algorithm, version, trained_at, test_metrics, train_reference (background data)

Risk category is derived from the estimated probability of Dropout with
configurable thresholds:
  p < low_max -> Low,  low_max <= p < medium_max -> Medium,  p >= medium_max -> High
A probability is an estimate from historical patterns - NOT a certainty about a person.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import config
from src import feature_engineering as fe

MODEL_PATHS = {
    "full": config.DROPOUT_MODEL_PATH,
    "early": config.DROPOUT_EARLY_MODEL_PATH,
    "grades_with_prior": config.PERFORMANCE_MODEL_PATH,
    "grades_no_prior": config.PERFORMANCE_NO_PRIOR_MODEL_PATH,
}

DISCLAIMER = (
    "These are statistical estimates learned from historical records of one Portuguese higher-education "
    "institution. They describe patterns, not certainties about an individual student, and must never be "
    "the sole basis for any decision about a student. Use them to start a supportive conversation."
)

INTERVENTIONS = {
    "High": [
        "Arrange academic counselling with the student as soon as possible.",
        "Assess eligibility for financial assistance (check tuition-fee and debtor status).",
        "Schedule individual meetings with the course coordinator / teachers.",
        "Offer structured study support (tutoring, study groups, learning-skills workshops).",
    ],
    "Medium": [
        "Place the student on regular academic monitoring (e.g. monthly check-ins).",
        "Agree a short performance-improvement plan with clear, reachable goals.",
        "Review attendance records if your institution collects them (this dataset does not contain attendance).",
    ],
    "Low": [
        "Continue regular academic monitoring.",
    ],
}


class ModelNotTrainedError(FileNotFoundError):
    pass


def model_exists(kind: str = "full") -> bool:
    return Path(MODEL_PATHS[kind]).exists()


@lru_cache(maxsize=8)
def _load_cached(path: str, mtime: float) -> dict:
    return joblib.load(path)


def load_bundle(kind: str = "full") -> dict:
    """Load a saved model bundle ('full', 'early', 'grades_with_prior', 'grades_no_prior')."""
    path = Path(MODEL_PATHS[kind])
    if not path.exists():
        raise ModelNotTrainedError(
            f"Model file {path.name} not found. Train the models first:  python -m src.train_models")
    return _load_cached(str(path), path.stat().st_mtime)


# ----------------------------------------------------------------------------
# Risk logic
# ----------------------------------------------------------------------------
def risk_category(p_dropout: float, thresholds: dict | None = None) -> str:
    t = thresholds or config.DEFAULT_RISK_THRESHOLDS
    if p_dropout >= t["medium_max"]:
        return "High"
    if p_dropout >= t["low_max"]:
        return "Medium"
    return "Low"


def validate_thresholds(low_max: float, medium_max: float) -> dict:
    if not (0.0 < low_max < medium_max < 1.0):
        raise ValueError("Thresholds must satisfy 0 < Low/Medium boundary < Medium/High boundary < 1.")
    return {"low_max": float(low_max), "medium_max": float(medium_max)}


# ----------------------------------------------------------------------------
# Dropout predictions
# ----------------------------------------------------------------------------
def prepare_input(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Add engineered features and keep exactly the columns the model expects."""
    data = fe.add_dropout_features(df)
    missing = [f for f in bundle["features"] if f not in data.columns]
    if missing:
        raise ValueError(f"Input is missing columns required by the model: {missing}")
    ref = bundle["train_reference"]
    out = data[bundle["features"]].copy()
    for col in out.columns:
        try:
            out[col] = out[col].astype(ref[col].dtype)
        except (ValueError, TypeError):
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def predict_dropout(df: pd.DataFrame, bundle: dict, thresholds: dict | None = None) -> pd.DataFrame:
    """Return one row per input row: class probabilities, predicted status and risk category."""
    X = prepare_input(df, bundle)
    proba = bundle["pipeline"].predict_proba(X)
    classes = bundle["classes"]
    out = pd.DataFrame(proba, columns=[f"p_{c.lower()}" for c in classes], index=df.index)
    out["predicted_status"] = [classes[i] for i in proba.argmax(axis=1)]
    out["risk_category"] = [risk_category(p, thresholds) for p in out["p_dropout"]]
    return out


def dropout_class_index(bundle: dict) -> int:
    return bundle["classes"].index(config.POSITIVE_CLASS)


# ----------------------------------------------------------------------------
# Grade predictions (secondary dataset)
# ----------------------------------------------------------------------------
def predict_grade(df: pd.DataFrame, bundle: dict) -> np.ndarray:
    missing = [f for f in bundle["features"] if f not in df.columns]
    if missing:
        raise ValueError(f"Input is missing columns required by the grade model: {missing}")
    return np.clip(bundle["pipeline"].predict(df[bundle["features"]]), 0, 20)


def load_oof_predictions(kind: str = "full") -> pd.DataFrame | None:
    """Out-of-fold probabilities for every dataset student (honest, not in-sample)."""
    path = config.DROPOUT_OOF_CSV if kind == "full" else config.DROPOUT_OOF_EARLY_CSV
    if path.exists():
        return pd.read_csv(path)
    return None
