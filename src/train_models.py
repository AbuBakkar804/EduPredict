"""
train_models.py - trains, tunes, evaluates, compares and saves all models.

Run from the project root:
    python -m src.train_models          # full training (several minutes)
    python -m src.train_models --fast   # quick run for testing (fewer search iterations)

What happens
------------
DROPOUT (UCI #697, 3 classes: Dropout / Enrolled / Graduate)
  For each feature set ("full" and "early"):
    1. Stratified 80/20 train/test split (same split for every model).
    2. For each algorithm (Logistic Regression, Decision Tree, Random Forest,
       Gradient Boosting, XGBoost if installed):
         Pipeline = preprocessing (impute -> scale -> one-hot) + model
         RandomizedSearchCV with 5-fold stratified CV on the TRAINING split,
         optimising the F1-score of the Dropout class.
         Class imbalance: class_weight="balanced" or balanced sample weights.
    3. Evaluate every tuned model once on the untouched TEST split.
    4. Select the best model by CROSS-VALIDATED Dropout F1 (tie-break: CV macro F1).
       Selection never looks at the test set, so the test score stays an honest estimate.
  Extras for the selected "full" model: out-of-fold probabilities for every
  student (used by the dashboard), permutation importance and SHAP values.

GRADES (UCI #320, regression of final grade G3)
  Ridge, Random Forest, Gradient Boosting (+ XGBoost) with and without the
  period grades G1/G2, selected by cross-validated RMSE.

Everything is saved in models/ and a markdown summary in reports/.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import (KFold, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

import config
from src import data_loader, evaluation, explainability
from src import feature_engineering as fe
from src import preprocessing as pp

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGB_AVAILABLE = True
except Exception:  # pragma: no cover
    XGB_AVAILABLE = False


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# Model zoo + hyper-parameter search spaces
# ----------------------------------------------------------------------------
def classifier_specs(use_xgb: bool = True) -> dict:
    rs = config.RANDOM_STATE
    specs = {
        "Logistic Regression": {
            "model": LogisticRegression(max_iter=3000, class_weight="balanced", random_state=rs),
            "params": {"model__C": loguniform(1e-2, 1e1)},
            "n_iter": 8, "sample_weight": False,
        },
        "Decision Tree": {
            "model": DecisionTreeClassifier(class_weight="balanced", random_state=rs),
            "params": {"model__max_depth": randint(3, 15), "model__min_samples_leaf": randint(5, 60),
                       "model__criterion": ["gini", "entropy"]},
            "n_iter": 15, "sample_weight": False,
        },
        "Random Forest": {
            "model": RandomForestClassifier(class_weight="balanced_subsample", random_state=rs, n_jobs=1),
            "params": {"model__n_estimators": randint(150, 400), "model__max_depth": [None, 10, 16, 24],
                       "model__min_samples_leaf": randint(1, 8), "model__max_features": ["sqrt", 0.3, 0.5]},
            "n_iter": 8, "sample_weight": False,
        },
        "Gradient Boosting": {
            "model": GradientBoostingClassifier(random_state=rs),
            "params": {"model__n_estimators": randint(100, 300), "model__learning_rate": loguniform(0.02, 0.2),
                       "model__max_depth": randint(2, 5), "model__subsample": uniform(0.7, 0.3)},
            "n_iter": 6, "sample_weight": True,
        },
    }
    if use_xgb and XGB_AVAILABLE:
        specs["XGBoost"] = {
            "model": XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
                                   random_state=rs, n_jobs=1, verbosity=0),
            "params": {"model__n_estimators": randint(150, 450), "model__learning_rate": loguniform(0.02, 0.2),
                       "model__max_depth": randint(2, 7), "model__subsample": uniform(0.7, 0.3),
                       "model__colsample_bytree": uniform(0.5, 0.5), "model__min_child_weight": randint(1, 8)},
            "n_iter": 10, "sample_weight": True,
        }
    return specs


def regressor_specs(use_xgb: bool = True) -> dict:
    rs = config.RANDOM_STATE
    specs = {
        "Ridge Regression": {"model": Ridge(), "params": {"model__alpha": loguniform(1e-2, 1e2)}, "n_iter": 8},
        "Random Forest": {
            "model": RandomForestRegressor(random_state=rs, n_jobs=1),
            "params": {"model__n_estimators": randint(150, 400), "model__max_depth": [None, 6, 10, 16],
                       "model__min_samples_leaf": randint(1, 10), "model__max_features": ["sqrt", 0.3, 0.6, 1.0]},
            "n_iter": 8,
        },
        "Gradient Boosting": {
            "model": GradientBoostingRegressor(random_state=rs),
            "params": {"model__n_estimators": randint(100, 400), "model__learning_rate": loguniform(0.02, 0.2),
                       "model__max_depth": randint(2, 5), "model__subsample": uniform(0.7, 0.3)},
            "n_iter": 8,
        },
    }
    if use_xgb and XGB_AVAILABLE:
        specs["XGBoost"] = {
            "model": XGBRegressor(tree_method="hist", random_state=rs, n_jobs=1, verbosity=0),
            "params": {"model__n_estimators": randint(150, 450), "model__learning_rate": loguniform(0.02, 0.2),
                       "model__max_depth": randint(2, 6), "model__subsample": uniform(0.7, 0.3),
                       "model__colsample_bytree": uniform(0.5, 0.5)},
            "n_iter": 8,
        }
    return specs


# ----------------------------------------------------------------------------
# Dropout models
# ----------------------------------------------------------------------------
def train_dropout(df: pd.DataFrame, fast: bool, use_xgb: bool, n_jobs: int) -> dict:
    encoder = LabelEncoder().fit(config.TARGET_CLASSES)
    classes = list(encoder.classes_)                 # ['Dropout', 'Enrolled', 'Graduate']
    pos = classes.index(config.POSITIVE_CLASS)
    y_all = encoder.transform(df["target"])
    scorer = evaluation.dropout_f1_scorer(pos)
    scoring = {"dropout_f1": scorer, "f1_macro": "f1_macro", "accuracy": "accuracy"}
    folds = 3 if fast else config.CV_FOLDS
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=config.RANDOM_STATE)

    idx_train, idx_test = train_test_split(np.arange(len(df)), test_size=config.TEST_SIZE,
                                           stratify=y_all, random_state=config.RANDOM_STATE)
    output = {"classes": classes, "positive_class": config.POSITIVE_CLASS,
              "split": {"train": int(len(idx_train)), "test": int(len(idx_test)), "cv_folds": folds},
              "feature_sets": {}}

    for fs_key, fs in fe.FEATURE_SETS.items():
        features = fs["features"]
        numeric, categorical = pp.split_feature_types_dropout(features)
        X = df[features]
        X_tr, X_te, y_tr, y_te = X.iloc[idx_train], X.iloc[idx_test], y_all[idx_train], y_all[idx_test]
        w_tr = compute_sample_weight("balanced", y_tr)
        log(f"=== Dropout / {fs['title']}  ({len(features)} features)")

        results, fitted = {}, {}
        # Baseline: always predicts the most frequent class (context for the other scores)
        dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
        base = evaluation.classification_metrics(y_te, dummy.predict(X_te), dummy.predict_proba(X_te), classes)
        base.update({"cv_dropout_f1": 0.0, "cv_dropout_f1_std": 0.0, "cv_f1_macro": None,
                     "best_params": {}, "train_seconds": 0.0, "is_baseline": True})
        results["Baseline (majority class)"] = base

        for name, spec in classifier_specs(use_xgb).items():
            t0 = time.time()
            pipe = Pipeline([("preprocess", pp.build_preprocessor(numeric, categorical)), ("model", spec["model"])])
            search = RandomizedSearchCV(pipe, spec["params"], n_iter=2 if fast else spec["n_iter"],
                                        scoring=scoring, refit="dropout_f1", cv=cv, n_jobs=n_jobs,
                                        random_state=config.RANDOM_STATE, error_score="raise")
            fit_params = {"model__sample_weight": w_tr} if spec["sample_weight"] else {}
            search.fit(X_tr, y_tr, **fit_params)
            best = search.best_estimator_
            m = evaluation.classification_metrics(y_te, best.predict(X_te), best.predict_proba(X_te), classes)
            i = search.best_index_
            m.update({
                "cv_dropout_f1": float(search.cv_results_["mean_test_dropout_f1"][i]),
                "cv_dropout_f1_std": float(search.cv_results_["std_test_dropout_f1"][i]),
                "cv_f1_macro": float(search.cv_results_["mean_test_f1_macro"][i]),
                "cv_accuracy": float(search.cv_results_["mean_test_accuracy"][i]),
                "best_params": {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                                for k, v in search.best_params_.items()},
                "train_seconds": round(time.time() - t0, 1), "is_baseline": False,
                "uses_sample_weight": spec["sample_weight"],
            })
            results[name], fitted[name] = m, best
            log(f"  {name:20s} CV dropout-F1 {m['cv_dropout_f1']:.3f} | test dropout-F1 {m['dropout_f1']:.3f} "
                f"recall {m['dropout_recall']:.3f} acc {m['accuracy']:.3f} ({m['train_seconds']}s)")

        candidates = [n for n in fitted]
        best_name = max(candidates, key=lambda n: (round(results[n]["cv_dropout_f1"], 3), results[n]["cv_f1_macro"]))
        log(f"  -> selected: {best_name}")
        best_pipe = fitted[best_name]

        bundle = {
            "pipeline": best_pipe, "classes": classes, "features": features, "feature_set": fs_key,
            "feature_set_title": fs["title"], "algorithm": best_name,
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "version": f"{config.APP_VERSION}-{fs_key}-{datetime.now():%Y%m%d}",
            "test_metrics": {k: results[best_name][k] for k in
                             ("accuracy", "f1_macro", "dropout_recall", "dropout_f1", "dropout_precision",
                              "roc_auc_ovr_macro")},
            "train_reference": X_tr.reset_index(drop=True),   # background data for explanations
            "uses_sample_weight": results[best_name]["uses_sample_weight"],
        }
        path = config.DROPOUT_MODEL_PATH if fs_key == "full" else config.DROPOUT_EARLY_MODEL_PATH
        joblib.dump(bundle, path, compress=3)
        log(f"  saved {path.name}")
        if fs_key == "full":
            joblib.dump(best_pipe.named_steps["preprocess"], config.PREPROCESSOR_PATH, compress=3)

        # ---- Explainability for the selected model ----
        log("  computing feature importance, permutation importance and SHAP ...")
        expl = {"model_importance": explainability.model_feature_importance(best_pipe, features)}
        expl["permutation_importance"] = explainability.permutation_importance_table(
            best_pipe, X_te, y_te, scorer, n_repeats=3 if fast else 5)
        shap_n = 60 if fast else 250
        X_shap = X_te.sample(min(shap_n, len(X_te)), random_state=config.RANDOM_STATE)
        values, base_value = explainability.shap_dropout_values(best_pipe, X_shap, X_tr, pos)
        expl["shap"] = None if values is None else {
            "values": values, "X": X_shap.reset_index(drop=True), "base_value": base_value}
        expl["algorithm"] = best_name

        # ---- Out-of-fold probabilities for every student ----
        #      Each student is scored by a model trained on the other folds, so the dashboard
        #      never shows a prediction for a student the model has already seen.
        log("  computing out-of-fold probabilities for all students ...")
        oof_params = {"model__sample_weight": compute_sample_weight("balanced", y_all)} \
            if results[best_name]["uses_sample_weight"] else {}
        oof = cross_val_predict(clone(best_pipe), X, y_all, cv=cv, method="predict_proba",
                                n_jobs=n_jobs, params=oof_params)
        oof_df = pd.DataFrame(oof, columns=[f"p_{c.lower()}" for c in classes])
        oof_df.insert(0, "row_id", np.arange(len(df)))
        oof_df["predicted_status"] = [classes[i] for i in oof.argmax(axis=1)]
        oof_df["actual_status"] = df["target"].values
        oof_df["in_test_split"] = np.isin(np.arange(len(df)), idx_test)
        oof_path = config.DROPOUT_OOF_CSV if fs_key == "full" else config.DROPOUT_OOF_EARLY_CSV
        oof_df.to_csv(oof_path, index=False)

        output["feature_sets"][fs_key] = {
            "title": fs["title"], "features": features, "results": results,
            "selected_model": best_name, "explain": expl,
        }
    return output


# ----------------------------------------------------------------------------
# Grade (regression) models
# ----------------------------------------------------------------------------
def train_performance(df: pd.DataFrame, fast: bool, use_xgb: bool, n_jobs: int) -> dict:
    y = df[fe.PERF_TARGET].astype(float).values
    folds = 3 if fast else config.CV_FOLDS
    cv = KFold(n_splits=folds, shuffle=True, random_state=config.RANDOM_STATE)
    idx_train, idx_test = train_test_split(np.arange(len(df)), test_size=config.TEST_SIZE,
                                           stratify=df["pass_fail"], random_state=config.RANDOM_STATE)
    output = {"split": {"train": int(len(idx_train)), "test": int(len(idx_test)), "cv_folds": folds},
              "feature_sets": {}}
    for fs_key, fs in fe.PERF_FEATURE_SETS.items():
        features = fs["features"]
        numeric, categorical = pp.split_feature_types_performance(features)
        X = df[features]
        X_tr, X_te, y_tr, y_te = X.iloc[idx_train], X.iloc[idx_test], y[idx_train], y[idx_test]
        log(f"=== Grades / {fs['title']}")
        results, fitted = {}, {}
        dummy = DummyRegressor().fit(X_tr, y_tr)
        results["Baseline (mean grade)"] = {**evaluation.regression_metrics(y_te, dummy.predict(X_te)),
                                            "cv_rmse": None, "best_params": {}, "is_baseline": True}
        for name, spec in regressor_specs(use_xgb).items():
            t0 = time.time()
            pipe = Pipeline([("preprocess", pp.build_preprocessor(numeric, categorical)), ("model", spec["model"])])
            search = RandomizedSearchCV(pipe, spec["params"], n_iter=2 if fast else spec["n_iter"],
                                        scoring="neg_root_mean_squared_error", cv=cv, n_jobs=n_jobs,
                                        random_state=config.RANDOM_STATE)
            search.fit(X_tr, y_tr)
            best = search.best_estimator_
            m = evaluation.regression_metrics(y_te, best.predict(X_te))
            m.update({"cv_rmse": float(-search.best_score_),
                      "best_params": {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                                      for k, v in search.best_params_.items()},
                      "train_seconds": round(time.time() - t0, 1), "is_baseline": False})
            results[name], fitted[name] = m, best
            log(f"  {name:20s} CV RMSE {m['cv_rmse']:.3f} | test RMSE {m['rmse']:.3f} R² {m['r2']:.3f}")
        best_name = min(fitted, key=lambda n: results[n]["cv_rmse"])
        log(f"  -> selected: {best_name}")
        bundle = {"pipeline": fitted[best_name], "features": features, "feature_set": fs_key,
                  "feature_set_title": fs["title"], "algorithm": best_name,
                  "trained_at": datetime.now().isoformat(timespec="seconds"),
                  "version": f"{config.APP_VERSION}-grades-{fs_key}-{datetime.now():%Y%m%d}",
                  "test_metrics": {k: results[best_name][k] for k in ("rmse", "mae", "r2", "pass_fail_accuracy")},
                  "train_reference": X_tr.reset_index(drop=True)}
        path = config.PERFORMANCE_MODEL_PATH if fs_key == "with_prior" else config.PERFORMANCE_NO_PRIOR_MODEL_PATH
        joblib.dump(bundle, path, compress=3)
        imp = explainability.model_feature_importance(fitted[best_name], features)
        output["feature_sets"][fs_key] = {"title": fs["title"], "features": features, "results": results,
                                          "selected_model": best_name,
                                          "importance": imp.to_dict(orient="records")}
    return output


# ----------------------------------------------------------------------------
# Reports
# ----------------------------------------------------------------------------
def _json_ready(obj):
    if isinstance(obj, dict):
        return {k: _json_ready(v) for k, v in obj.items() if k != "explain"}
    if isinstance(obj, (list, tuple)):
        return [_json_ready(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def write_markdown_summary(drop: dict, perf: dict, registry: dict) -> None:
    lines = [f"# {config.APP_NAME} – model training summary", "",
             f"Generated automatically by `src/train_models.py` on {registry['training_date']}.",
             "All numbers below were computed by the code on the real UCI data; nothing is typed in by hand.", "",
             f"Dropout data: {registry['dropout']['dataset_rows']} students, "
             f"train {drop['split']['train']} / test {drop['split']['test']}, {drop['split']['cv_folds']}-fold CV.", ""]
    for fs_key, fs in drop["feature_sets"].items():
        lines += [f"## Dropout – {fs['title']}", "",
                  "| Model | CV Dropout F1 | Test Dropout F1 | Test Dropout Recall | Test Dropout Precision | Test Accuracy | Test Macro F1 | ROC-AUC (OvR) |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, r in fs["results"].items():
            mark = " **(selected)**" if name == fs["selected_model"] else ""
            lines.append(f"| {name}{mark} | {r['cv_dropout_f1']:.3f} | {r['dropout_f1']:.3f} | {r['dropout_recall']:.3f} | "
                         f"{r['dropout_precision']:.3f} | {r['accuracy']:.3f} | {r['f1_macro']:.3f} | "
                         f"{r.get('roc_auc_ovr_macro', float('nan')):.3f} |")
        lines.append("")
    for fs_key, fs in perf["feature_sets"].items():
        lines += [f"## Final grade (G3) – {fs['title']}", "",
                  "| Model | CV RMSE | Test RMSE | Test MAE | Test R² | Pass/Fail accuracy |", "|---|---|---|---|---|---|"]
        for name, r in fs["results"].items():
            mark = " **(selected)**" if name == fs["selected_model"] else ""
            cv = "–" if r["cv_rmse"] is None else f"{r['cv_rmse']:.3f}"
            lines.append(f"| {name}{mark} | {cv} | {r['rmse']:.3f} | {r['mae']:.3f} | {r['r2']:.3f} | {r['pass_fail_accuracy']:.3f} |")
        lines.append("")
    lines += ["## Selection criterion", "",
              "Dropout: highest mean cross-validated F1-score of the Dropout class on the training split "
              "(tie-break: CV macro F1). Grades: lowest cross-validated RMSE. The test split is only used "
              "to report final performance, never to choose a model."]
    (config.REPORTS_DIR / "model_training_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main(fast: bool = False, use_xgb: bool = True, n_jobs: int = -1) -> None:
    t_start = time.time()
    log("Loading and cleaning the dropout dataset ...")
    drop_df, drop_report = pp.clean_dropout(data_loader.load_dropout_raw())
    drop_df.to_csv(config.DROPOUT_PROCESSED_CSV, index=False)
    log(f"  {drop_df.shape[0]} rows x {drop_df.shape[1]} columns (duplicates removed: {drop_report.duplicates_removed})")

    log("Loading and cleaning the student performance dataset ...")
    perf_df, perf_report = pp.clean_performance(data_loader.load_performance_raw("both"))
    perf_df.to_csv(config.PERFORMANCE_PROCESSED_CSV, index=False)
    log(f"  {perf_df.shape[0]} rows x {perf_df.shape[1]} columns")

    drop = train_dropout(drop_df, fast, use_xgb, n_jobs)
    perf = train_performance(perf_df, fast, use_xgb, n_jobs)

    explain = {k: v["explain"] for k, v in drop["feature_sets"].items()}
    joblib.dump(explain, config.EXPLAIN_PATH, compress=3)

    for fs in drop["feature_sets"].values():
        fs.pop("explain", None)
    config.DROPOUT_METRICS_PATH.write_text(json.dumps(_json_ready(drop), indent=2), encoding="utf-8")
    config.PERFORMANCE_METRICS_PATH.write_text(json.dumps(_json_ready(perf), indent=2), encoding="utf-8")

    import importlib.metadata as md
    def _ver(pkg):
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return "not installed"

    registry = {
        "app_version": config.APP_VERSION,
        "training_date": datetime.now().isoformat(timespec="seconds"),
        "fast_mode": fast,
        "training_minutes": round((time.time() - t_start) / 60, 1),
        "environment": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                        "pandas": pd.__version__, "numpy": np.__version__, "xgboost": _ver("xgboost"),
                        "shap": _ver("shap")},
        "selection_criterion": "Highest cross-validated F1 of the Dropout class (tie-break: CV macro F1)",
        "dropout": {"dataset_rows": int(len(drop_df)), "cleaning": drop_report.as_dict(),
                    "models": {k: {"algorithm": v["selected_model"], "n_features": len(v["features"]),
                                   "features": v["features"]} for k, v in drop["feature_sets"].items()}},
        "performance": {"dataset_rows": int(len(perf_df)), "cleaning": perf_report.as_dict(),
                        "models": {k: {"algorithm": v["selected_model"], "features": v["features"]}
                                   for k, v in perf["feature_sets"].items()}},
    }
    config.MODEL_REGISTRY_PATH.write_text(json.dumps(_json_ready(registry), indent=2), encoding="utf-8")
    write_markdown_summary(drop, perf, registry)
    log(f"Done in {registry['training_minutes']} min. Artefacts in {config.MODELS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train EduPredict models")
    parser.add_argument("--fast", action="store_true", help="quick run with fewer search iterations")
    parser.add_argument("--no-xgb", action="store_true", help="skip XGBoost even if installed")
    parser.add_argument("--jobs", type=int, default=-1, help="parallel jobs for CV (-1 = all cores)")
    args = parser.parse_args()
    main(fast=args.fast, use_xgb=not args.no_xgb, n_jobs=args.jobs)
