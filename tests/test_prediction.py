"""Tests for the saved models, risk logic, explanations, clustering and reports."""
import json

import numpy as np
import pandas as pd
import pytest

import config
from src import clustering as cl, explainability, prediction, report_generator as rg

pytestmark = pytest.mark.skipif(not config.DROPOUT_MODEL_PATH.exists(),
                                reason="models not trained - run python -m src.train_models")


@pytest.fixture(scope="module")
def full():
    return prediction.load_bundle("full")


def test_risk_category_thresholds():
    t = {"low_max": 0.3, "medium_max": 0.6}
    assert prediction.risk_category(0.1, t) == "Low"
    assert prediction.risk_category(0.3, t) == "Medium"
    assert prediction.risk_category(0.59, t) == "Medium"
    assert prediction.risk_category(0.6, t) == "High"
    with pytest.raises(ValueError):
        prediction.validate_thresholds(0.7, 0.5)


def test_bundle_contents(full):
    assert full["classes"] == ["Dropout", "Enrolled", "Graduate"]
    assert full["algorithm"] in {"Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "XGBoost"}
    assert len(full["features"]) == len(set(full["features"]))


def test_predictions_are_probabilities(full, dropout_df):
    out = prediction.predict_dropout(dropout_df.head(50), full)
    p = out[["p_dropout", "p_enrolled", "p_graduate"]]
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-6)
    assert ((p >= 0) & (p <= 1)).all().all()
    assert set(out["risk_category"]) <= {"Low", "Medium", "High"}
    assert set(out["predicted_status"]) <= set(full["classes"])


def test_early_model_needs_no_curricular_data(dropout_df):
    early = prediction.load_bundle("early")
    row = dropout_df.head(1).drop(columns=[c for c in dropout_df.columns if c.startswith("cu")])
    out = prediction.predict_dropout(row, early)
    assert len(out) == 1


def test_missing_columns_raise(full, dropout_df):
    with pytest.raises(ValueError):
        prediction.predict_dropout(dropout_df.head(3).drop(columns=["admission_grade"]), full)


def test_model_beats_baseline():
    m = json.loads(config.DROPOUT_METRICS_PATH.read_text())
    fs = m["feature_sets"]["full"]
    best = fs["results"][fs["selected_model"]]
    base = fs["results"]["Baseline (majority class)"]
    assert best["dropout_f1"] > 0.6 > base["dropout_f1"]
    assert best["accuracy"] > base["accuracy"]


def test_selected_model_is_best_by_cv_criterion():
    m = json.loads(config.DROPOUT_METRICS_PATH.read_text())
    for fs in m["feature_sets"].values():
        cands = {n: r for n, r in fs["results"].items() if not r["is_baseline"]}
        best_cv = max(round(r["cv_dropout_f1"], 3) for r in cands.values())
        assert round(cands[fs["selected_model"]]["cv_dropout_f1"], 3) == best_cv


def test_oof_predictions_cover_every_student(dropout_df):
    oof = prediction.load_oof_predictions("full")
    assert len(oof) == len(dropout_df)
    assert (oof["actual_status"].values == dropout_df["target"].values).all()


def test_single_explanation(full, dropout_df):
    X = prediction.prepare_input(dropout_df.head(1), full)
    table, method = explainability.explain_single(full["pipeline"], X, full["train_reference"].head(200),
                                                  prediction.dropout_class_index(full))
    assert len(table) == len(full["features"])
    assert table["contribution"].abs().is_monotonic_decreasing


def test_grade_model(performance_df):
    b = prediction.load_bundle("grades_with_prior")
    g = prediction.predict_grade(performance_df.head(20), b)
    assert ((g >= 0) & (g <= 20)).all()


def test_clustering_labels_follow_statistics(dropout_df):
    r = cl.fit_clusters(dropout_df, 3)
    prof = r["profile"]
    assert prof["composite_z"].is_monotonic_decreasing
    assert prof.index[0] == "High Performing Students"
    assert prof["students"].sum() == len(dropout_df)


def test_pdf_reports(full):
    a = {"student_id": "STU-TEST-0001", "created_at": "2026-01-01T10:00:00", "model_kind": "full",
         "model_algorithm": full["algorithm"], "model_version": full["version"], "predicted_status": "Dropout",
         "probabilities": {"Dropout": 0.7, "Enrolled": 0.2, "Graduate": 0.1}, "risk_category": "High",
         "thresholds": config.DEFAULT_RISK_THRESHOLDS, "interventions": prediction.INTERVENTIONS["High"],
         "top_factors": [{"feature": "tuition_fees_up_to_date", "value": 0, "contribution": 0.2}],
         "inputs": {"course": 9500, "admission_grade": 120.0, "cu1_grade": None}}
    pdf = rg.assessment_pdf(a)
    assert pdf[:4] == b"%PDF" and len(pdf) > 2000
    m = json.loads(config.DROPOUT_METRICS_PATH.read_text())
    assert rg.model_comparison_pdf(m)[:4] == b"%PDF"
    xl = rg.to_excel_bytes({"a": pd.DataFrame({"x": [1, 2]})})
    assert xl[:2] == b"PK"
