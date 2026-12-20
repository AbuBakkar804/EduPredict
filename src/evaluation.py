"""
evaluation.py - every metric used to judge the models.

Classification (dropout model)
  accuracy, balanced accuracy, macro precision/recall/F1, weighted F1,
  per-class precision/recall/F1 (classification report), confusion matrix,
  one-vs-rest ROC-AUC and ROC curves.
  Special attention: recall and F1 of the 'Dropout' class, because missing a
  student who will drop out (false negative) is the costliest error here.

Regression (grade model)
  RMSE, MAE, R², plus pass/fail accuracy when the predicted grade is turned
  into Pass (>= 10) / Fail.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix,
    f1_score, make_scorer, mean_absolute_error, mean_squared_error, precision_score,
    r2_score, recall_score, roc_auc_score, roc_curve,
)


def dropout_f1_scorer(dropout_index: int):
    """Scorer = F1 of the Dropout class only (used for tuning and model selection)."""
    def _f1(y_true, y_pred):
        return f1_score(y_true, y_pred, labels=[dropout_index], average="macro", zero_division=0)
    return make_scorer(_f1)


def _downsample_curve(fpr, tpr, max_points: int = 120):
    if len(fpr) <= max_points:
        return fpr.tolist(), tpr.tolist()
    idx = np.unique(np.linspace(0, len(fpr) - 1, max_points).astype(int))
    return fpr[idx].tolist(), tpr[idx].tolist()


def classification_metrics(y_true, y_pred, y_proba, class_names: list[str],
                           positive: str = "Dropout") -> dict:
    """All classification metrics as a JSON-serialisable dict. Labels are integer-encoded."""
    labels = list(range(len(class_names)))
    pos = class_names.index(positive)
    report = classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                   output_dict=True, zero_division=0)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "dropout_precision": report[positive]["precision"],
        "dropout_recall": report[positive]["recall"],
        "dropout_f1": report[positive]["f1-score"],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": report,
        "class_names": class_names,
    }
    if y_proba is not None:
        y_true = np.asarray(y_true)
        out["roc_auc_ovr_macro"] = roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
        out["roc_auc_dropout"] = roc_auc_score((y_true == pos).astype(int), y_proba[:, pos])
        curves = {}
        for i, name in enumerate(class_names):
            fpr, tpr, _ = roc_curve((y_true == i).astype(int), y_proba[:, i])
            f, t = _downsample_curve(fpr, tpr)
            curves[name] = {"fpr": f, "tpr": t,
                            "auc": roc_auc_score((y_true == i).astype(int), y_proba[:, i])}
        out["roc_curves"] = curves
    return out


def regression_metrics(y_true, y_pred, pass_mark: float = 10.0) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pass_fail_accuracy": float(np.mean((y_true >= pass_mark) == (y_pred >= pass_mark))),
    }


def metrics_table(results: dict, keys: list[str]) -> list[dict]:
    """Flatten {model_name: {metric: value}} into rows for a DataFrame."""
    rows = []
    for name, res in results.items():
        row = {"model": name}
        for k in keys:
            row[k] = res.get(k)
        rows.append(row)
    return rows
