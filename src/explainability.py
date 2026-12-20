"""
explainability.py - why does the model predict what it predicts?

Four complementary views (they answer different questions):

1. Model feature importance  - how much each feature is used inside the model
   (impurity decrease for tree models, |coefficient| for Logistic Regression).
   One-hot columns are summed back to the original feature (e.g. all course_* columns -> course).
2. Permutation importance    - how much the Dropout-F1 on the TEST set drops when
   one feature's values are shuffled. Model-agnostic and measured on unseen data.
3. SHAP values               - for each student, how much each feature pushed the
   estimated probability of Dropout up or down compared with an average student.
   Computed in probability units with SHAP's model-agnostic Permutation explainer,
   so the numbers are directly readable ("+0.12 = twelve percentage points").
4. Correlation               - plain statistical association in the data.

None of these prove causation. A feature can be highly predictive because it is
a symptom (e.g. few approved units) rather than a cause of dropping out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

try:
    import shap  # optional
    SHAP_AVAILABLE = True
except Exception:  # pragma: no cover - depends on environment
    shap = None
    SHAP_AVAILABLE = False


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def map_transformed_to_original(transformed_names, original_features) -> list[str]:
    """'num__admission_grade' -> 'admission_grade'; 'cat__course_9500' -> 'course'."""
    by_length = sorted(original_features, key=len, reverse=True)
    mapped = []
    for name in transformed_names:
        base = name.split("__", 1)[1] if "__" in name else name
        match = next((f for f in by_length if base == f or base.startswith(f + "_")), base)
        mapped.append(match)
    return mapped


def _cast_like(X: np.ndarray, template: pd.DataFrame) -> pd.DataFrame:
    """Rebuild a DataFrame with the training dtypes (SHAP passes plain arrays)."""
    df = pd.DataFrame(X, columns=template.columns)
    for col in template.columns:
        try:
            df[col] = df[col].astype(template[col].dtype)
        except (ValueError, TypeError):
            pass
    return df


def proba_function(pipeline, features, class_index, template: pd.DataFrame):
    """f(X) -> P(class) for an array X with columns = features."""
    def f(X):
        return pipeline.predict_proba(_cast_like(np.asarray(X), template[features]))[:, class_index]
    return f


# ----------------------------------------------------------------------------
# 1. Model-based importance
# ----------------------------------------------------------------------------
def model_feature_importance(pipeline, features: list[str]) -> pd.DataFrame:
    pre = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    names = pre.get_feature_names_out()
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
        method = "Impurity / gain importance"
    elif hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_, dtype=float)).mean(axis=0) if model.coef_.ndim > 1 \
            else np.abs(model.coef_)
        method = "Mean |coefficient| (standardised features)"
    else:
        return pd.DataFrame(columns=["feature", "importance", "method"])
    df = pd.DataFrame({"feature": map_transformed_to_original(names, features), "importance": values})
    df = df.groupby("feature", as_index=False)["importance"].sum()
    df["importance"] = df["importance"] / df["importance"].sum()
    df["method"] = method
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------
# 2. Permutation importance (on the test set)
# ----------------------------------------------------------------------------
def permutation_importance_table(pipeline, X_test, y_test, scorer, n_repeats: int = 5,
                                 random_state: int = 42) -> pd.DataFrame:
    result = permutation_importance(pipeline, X_test, y_test, scoring=scorer,
                                    n_repeats=n_repeats, random_state=random_state, n_jobs=1)
    return (pd.DataFrame({"feature": X_test.columns, "importance_mean": result.importances_mean,
                          "importance_std": result.importances_std})
            .sort_values("importance_mean", ascending=False).reset_index(drop=True))


# ----------------------------------------------------------------------------
# 3. SHAP (probability of Dropout)
# ----------------------------------------------------------------------------
def shap_dropout_values(pipeline, X_explain: pd.DataFrame, background: pd.DataFrame,
                        class_index: int, max_background: int = 60, seed: int = 42):
    """
    SHAP values for P(Dropout) on the original features.
    Returns (values [n, features], base_value) or (None, None) if SHAP is unavailable.
    """
    if not SHAP_AVAILABLE:
        return None, None
    features = list(X_explain.columns)
    bg = background[features].sample(min(max_background, len(background)), random_state=seed)
    f = proba_function(pipeline, features, class_index, background)
    masker = shap.maskers.Independent(bg.to_numpy(dtype=float), max_samples=max_background)
    explainer = shap.explainers.Permutation(f, masker, seed=seed)
    exp = explainer(X_explain[features].to_numpy(dtype=float), max_evals=2 * len(features) + 1, silent=True)
    base = float(np.mean(exp.base_values))
    return np.asarray(exp.values, dtype=float), base


def occlusion_contributions(pipeline, row: pd.DataFrame, background: pd.DataFrame,
                            class_index: int) -> pd.DataFrame:
    """
    Fallback explanation when SHAP is not installed:
    replace one feature at a time with the typical value (median / most frequent)
    and record how much P(Dropout) changes.
    """
    features = list(row.columns)
    base_p = float(pipeline.predict_proba(row)[0, class_index])
    rows = []
    for col in features:
        test = row.copy()
        s = background[col]
        typical = s.mode().iloc[0] if s.dtype.kind in "iub" and s.nunique() < 50 else s.median()
        test[col] = typical
        p = float(pipeline.predict_proba(test.astype(row.dtypes.to_dict()))[0, class_index])
        rows.append({"feature": col, "contribution": base_p - p})
    return pd.DataFrame(rows)


def explain_single(pipeline, row: pd.DataFrame, background: pd.DataFrame, class_index: int) -> tuple[pd.DataFrame, str]:
    """
    Explain one prediction. Returns (table, method).
    table columns: feature, value, contribution (in probability points; + raises dropout risk).
    """
    method = "SHAP (permutation explainer, probability of Dropout)"
    try:
        values, _ = shap_dropout_values(pipeline, row, background, class_index, max_background=40)
    except Exception:
        values = None
    if values is not None:
        table = pd.DataFrame({"feature": row.columns, "contribution": values[0]})
    else:
        method = "Occlusion (replace each feature by a typical value)"
        table = occlusion_contributions(pipeline, row, background, class_index)
    table["value"] = [row.iloc[0][f] for f in table["feature"]]
    table["abs"] = table["contribution"].abs()
    return table.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True), method


def correlation_with_dropout(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Point-biserial correlation (Pearson with a 0/1 target) between each numeric feature and Dropout."""
    y = (df["target"] == "Dropout").astype(int)
    rows = []
    for f in features:
        if pd.api.types.is_numeric_dtype(df[f]) and df[f].nunique() > 1:
            rows.append({"feature": f, "correlation": float(np.corrcoef(df[f].astype(float), y)[0, 1])})
    out = pd.DataFrame(rows)
    out["abs"] = out["correlation"].abs()
    return out.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)
