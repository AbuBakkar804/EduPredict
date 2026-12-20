"""Tests for the SQLite layer: validation, CRUD, IDs, assessments and settings."""
import pytest

from src import database as db


@pytest.fixture()
def record(dropout_df):
    return {k: dropout_df.iloc[0][k] for k in db.STUDENT_FIELDS}


def test_add_get_update_delete(tmp_db, record):
    sid = db.add_student(record, "Group A #1", "note", db_path=tmp_db)
    assert sid.startswith("STU-")
    rec = db.get_student(sid, db_path=tmp_db)
    assert rec["record_source"] == "user_demo" and rec["reference"] == "Group A #1"
    changed = dict(record, admission_grade=150.0)
    db.update_student(sid, changed, db_path=tmp_db)
    assert db.get_student(sid, db_path=tmp_db)["admission_grade"] == 150.0
    assert db.delete_student(sid, db_path=tmp_db)
    assert db.get_student(sid, db_path=tmp_db) is None


def test_ids_are_unique_and_never_reused(tmp_db, record):
    a = db.add_student(record, db_path=tmp_db)
    db.delete_student(a, db_path=tmp_db)
    b = db.add_student(record, db_path=tmp_db)
    assert a != b


def test_validation_errors(record, tmp_db):
    with pytest.raises(db.ValidationError):
        db.add_student(dict(record, age_at_enrollment=5), db_path=tmp_db)
    with pytest.raises(db.ValidationError):
        db.add_student(dict(record, gender=3), db_path=tmp_db)
    with pytest.raises(db.ValidationError):
        db.add_student(dict(record, cu1_enrolled=2, cu1_approved=5), db_path=tmp_db)
    with pytest.raises(db.ValidationError):
        db.add_student(dict(record, admission_grade="abc"), db_path=tmp_db)
    with pytest.raises(KeyError):
        db.update_student("STU-0000-9999", record, db_path=tmp_db)


def test_early_stage_student_without_results(record, tmp_db):
    early = {k: v for k, v in record.items() if not k.startswith("cu")}
    sid = db.add_student(early, require_curricular=False, db_path=tmp_db)
    assert db.get_student(sid, db_path=tmp_db)["cu1_grade"] is None
    with pytest.raises(db.ValidationError):
        db.add_student(early, db_path=tmp_db)


def test_search_and_assessments(record, tmp_db):
    sid = db.add_student(record, "findme", db_path=tmp_db)
    db.add_student(record, "other", db_path=tmp_db)
    assert len(db.list_students("findme", db_path=tmp_db)) == 1
    aid = db.save_assessment(student_id=sid, model_kind="full", model_algorithm="XGBoost", model_version="t",
                             predicted_status="Dropout", probabilities={"Dropout": .7, "Enrolled": .2, "Graduate": .1},
                             risk="High", thresholds={"low_max": .3, "medium_max": .6},
                             top_factors=[{"feature": "debtor", "value": 1, "contribution": .1}],
                             interventions=["x"], inputs=record, db_path=tmp_db)
    a = db.get_assessment(aid, db_path=tmp_db)
    assert a["risk_category"] == "High" and a["top_factors"][0]["feature"] == "debtor"
    assert len(db.list_assessments(risk=["High"], db_path=tmp_db)) == 1
    assert len(db.list_assessments(risk=["Low"], db_path=tmp_db)) == 0
    listed = db.list_students(db_path=tmp_db).set_index("student_id")
    assert listed.loc[sid, "latest_risk"] == "High"
    db.delete_student(sid, db_path=tmp_db)
    assert len(db.list_assessments(db_path=tmp_db)) == 0


def test_settings_roundtrip(tmp_db):
    assert db.get_thresholds(tmp_db) == {"low_max": 0.30, "medium_max": 0.60}
    db.set_thresholds({"low_max": 0.2, "medium_max": 0.5}, tmp_db)
    assert db.get_thresholds(tmp_db)["low_max"] == 0.2
