"""Tests for data loading, cleaning, validation, outliers and feature engineering."""
import numpy as np
import pandas as pd

from src import data_loader, feature_engineering as fe, preprocessing as pp


def test_dropout_dataset_shape_and_target(dropout_df):
    assert len(dropout_df) == 4424
    assert set(dropout_df["target"]) == {"Dropout", "Enrolled", "Graduate"}
    assert dropout_df["target"].value_counts()["Dropout"] == 1421


def test_original_tab_in_header_is_stripped():
    raw = data_loader.load_dropout_raw()
    assert "Daytime/evening attendance" in raw.columns


def test_performance_dataset_has_both_subjects(performance_df):
    assert len(performance_df) == 395 + 649
    assert set(performance_df["subject"]) == {"Mathematics", "Portuguese"}
    assert performance_df["G3"].between(0, 20).all()


def test_schema_validation_detects_missing_columns(dropout_df):
    ok = pp.validate_schema(dropout_df, "dropout")
    assert ok["ok"] and ok["has_target"]
    broken = pp.validate_schema(dropout_df.drop(columns=["admission_grade", "course"]), "dropout")
    assert not broken["ok"]
    assert set(broken["missing"]) == {"admission_grade", "course"}


def test_detect_dataset_kind(dropout_df, performance_df):
    assert pp.detect_dataset_kind(dropout_df) == "dropout"
    assert pp.detect_dataset_kind(performance_df) == "performance"
    assert pp.detect_dataset_kind(pd.DataFrame({"a": [1], "b": [2]})) is None


def test_cleaning_imputes_missing_and_removes_duplicates(dropout_df):
    raw = data_loader.load_dropout_raw().head(50).copy()
    raw = pd.concat([raw, raw.head(3)], ignore_index=True)          # 3 duplicates
    raw.loc[10, "Admission grade"] = np.nan
    raw.loc[11, "Course"] = np.nan
    raw["Age at enrollment"] = raw["Age at enrollment"].astype(object)
    raw.loc[12, "Age at enrollment"] = "unknown"                     # non-numeric -> NaN -> imputed
    clean, rep = pp.clean_dropout(raw)
    assert rep.duplicates_removed == 3
    assert clean[pp.DROPOUT_REQUIRED].isna().sum().sum() == 0
    assert "admission_grade" in rep.imputed and "course" in rep.imputed
    assert rep.coerced_to_nan.get("age_at_enrollment") == 1


def test_invalid_target_rows_are_removed():
    raw = data_loader.load_dropout_raw().head(10).copy()
    raw.loc[0, "Target"] = "Unknown"
    clean, rep = pp.clean_dropout(raw)
    assert rep.invalid_target_rows == 1 and len(clean) == 9


def test_engineered_features(dropout_df):
    d = dropout_df
    assert d["cu1_approval_rate"].between(0, 1).all()
    assert d["overall_approval_rate"].between(0, 1).all()
    row = d[d["cu1_enrolled"] > 0].iloc[0]
    assert np.isclose(row["cu1_approval_rate"], row["cu1_approved"] / row["cu1_enrolled"])
    zero = d[d["total_enrolled"] == 0]
    assert (zero["overall_approval_rate"] == 0).all()                # no division by zero
    assert set(d["age_group"]) <= set(fe.AGE_LABELS)


def test_feature_sets_do_not_leak_target():
    for fs in fe.FEATURE_SETS.values():
        assert "target" not in fs["features"]
    assert not set(fe.EARLY_FEATURES) & set(fe.CURRICULAR)
    assert "G3" not in fe.PERF_FEATURE_SETS["with_prior"]["features"]


def test_outlier_report(dropout_df):
    rep = pp.detect_outliers_iqr(dropout_df, ["age_at_enrollment", "admission_grade"])
    assert set(rep["feature"]) == {"age_at_enrollment", "admission_grade"}
    assert (rep["outliers"] >= 0).all()
    mask = pp.outlier_mask(dropout_df, ["age_at_enrollment"])
    assert mask.sum() == rep.set_index("feature").loc["age_at_enrollment", "outliers"]


def test_preprocessor_handles_unseen_category(dropout_df):
    num, cat = pp.split_feature_types_dropout(fe.EARLY_FEATURES)
    pre = pp.build_preprocessor(num, cat).fit(dropout_df[fe.EARLY_FEATURES])
    unseen = dropout_df[fe.EARLY_FEATURES].head(2).copy()
    unseen["course"] = 12345
    out = pre.transform(unseen)
    assert out.shape[0] == 2 and np.isfinite(out).all()


def test_uploaded_csv_separator_detection(tmp_path, dropout_df):
    p = tmp_path / "x.csv"
    dropout_df.head(5).to_csv(p, sep=";", index=False)
    assert data_loader.read_uploaded_csv(p).shape == (5, dropout_df.shape[1])
    dropout_df.head(5).to_csv(p, sep=",", index=False)
    assert data_loader.read_uploaded_csv(p).shape == (5, dropout_df.shape[1])
