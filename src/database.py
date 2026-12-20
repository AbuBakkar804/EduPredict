"""
database.py - SQLite storage for user-created student records and assessments.

Tables
------
students      one row per student added through the app (demonstration records).
              Only academic/enrolment fields are stored - no names, phone numbers,
              addresses or ID-card numbers. An optional free-text "reference" lets a
              teacher write an internal code, e.g. "Group B - #12".
assessments   every prediction made in the app (prediction history / monitoring).
settings      key-value settings such as the risk thresholds and the ID counter.

Records in this database are always labelled record_source = 'user_demo' so they
can never be confused with rows of the UCI datasets (which are never written here).
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

import config

# Columns stored for each student (all are model inputs; codes follow the UCI codebook)
STUDENT_FIELDS = [
    "marital_status", "application_mode", "application_order", "course", "daytime_attendance",
    "previous_qualification", "previous_qualification_grade", "nationality",
    "mother_qualification", "father_qualification", "mother_occupation", "father_occupation",
    "admission_grade", "displaced", "educational_special_needs", "debtor",
    "tuition_fees_up_to_date", "gender", "scholarship_holder", "age_at_enrollment", "international",
    "cu1_credited", "cu1_enrolled", "cu1_evaluations", "cu1_approved", "cu1_grade", "cu1_without_evaluations",
    "cu2_credited", "cu2_enrolled", "cu2_evaluations", "cu2_approved", "cu2_grade", "cu2_without_evaluations",
    "unemployment_rate", "inflation_rate", "gdp",
]
CURRICULAR_FIELDS = {f for f in STUDENT_FIELDS if f.startswith("cu")}  # NULL = not known yet (early stage)
REAL_FIELDS = {"previous_qualification_grade", "admission_grade", "cu1_grade", "cu2_grade",
               "unemployment_rate", "inflation_rate", "gdp"}

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS students (
    student_id     TEXT PRIMARY KEY,
    reference      TEXT,
    record_source  TEXT NOT NULL DEFAULT 'user_demo',
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    notes          TEXT,
    {", ".join(f"{f} {'REAL' if f in REAL_FIELDS else 'INTEGER'}{'' if f in CURRICULAR_FIELDS else ' NOT NULL'}"
               for f in STUDENT_FIELDS)}
);
CREATE TABLE IF NOT EXISTS assessments (
    assessment_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id       TEXT REFERENCES students(student_id) ON DELETE SET NULL,
    created_at       TEXT NOT NULL,
    model_kind       TEXT NOT NULL,
    model_algorithm  TEXT NOT NULL,
    model_version    TEXT NOT NULL,
    predicted_status TEXT NOT NULL,
    p_dropout        REAL NOT NULL,
    p_enrolled       REAL NOT NULL,
    p_graduate       REAL NOT NULL,
    risk_category    TEXT NOT NULL CHECK (risk_category IN ('Low','Medium','High')),
    thresholds       TEXT NOT NULL,
    top_factors      TEXT,
    interventions    TEXT,
    inputs           TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_assess_student ON assessments(student_id);
CREATE INDEX IF NOT EXISTS idx_assess_risk ON assessments(risk_category);
"""

# Validation rules: field -> (min, max). Ranges cover the values seen in the UCI data with some margin.
RANGES = {
    "application_order": (0, 9), "previous_qualification_grade": (0, 200), "admission_grade": (0, 200),
    "age_at_enrollment": (15, 80),
    "unemployment_rate": (0, 50), "inflation_rate": (-10, 30), "gdp": (-20, 20),
    **{f"cu{s}_{k}": (0, 60) for s in (1, 2) for k in ("credited", "enrolled", "evaluations", "approved",
                                                         "without_evaluations")},
    "cu1_grade": (0, 20), "cu2_grade": (0, 20),
}
BINARY_FIELDS = {"daytime_attendance", "displaced", "educational_special_needs", "debtor",
                 "tuition_fees_up_to_date", "gender", "scholarship_holder", "international"}


class ValidationError(ValueError):
    pass


def validate_student(record: dict, require_curricular: bool = True) -> dict:
    """
    Check types and ranges. Returns a cleaned copy; raises ValidationError listing every problem.
    require_curricular=False allows the first-year results to be empty (student assessed at enrolment).
    """
    errors, clean = [], {}
    has_any_curricular = any(record.get(f) not in (None, "") for f in CURRICULAR_FIELDS)
    for f in STUDENT_FIELDS:
        if f not in record or record[f] is None or record[f] == "":
            if f in CURRICULAR_FIELDS and not require_curricular and not has_any_curricular:
                clean[f] = None
                continue
            errors.append(f"'{f}' is required.")
            continue
        try:
            value = float(record[f]) if f in REAL_FIELDS else int(round(float(record[f])))
        except (TypeError, ValueError):
            errors.append(f"'{f}' must be a number (got {record[f]!r}).")
            continue
        if f in BINARY_FIELDS and value not in (0, 1):
            errors.append(f"'{f}' must be 0 or 1.")
        if f in RANGES:
            lo, hi = RANGES[f]
            if not lo <= value <= hi:
                errors.append(f"'{f}' must be between {lo} and {hi} (got {value}).")
        clean[f] = value
    for s in (1, 2):
        try:
            if clean[f"cu{s}_approved"] is None:
                continue
            if clean[f"cu{s}_approved"] > clean[f"cu{s}_enrolled"]:
                errors.append(f"Semester {s}: approved units cannot exceed enrolled units.")
            if clean[f"cu{s}_approved"] == 0 and clean[f"cu{s}_grade"] > 0:
                errors.append(f"Semester {s}: grade must be 0 when no units were approved "
                              "(in the dataset the grade is the average of approved units).")
        except KeyError:
            pass
    if errors:
        raise ValidationError("\n".join(errors))
    return clean


# ----------------------------------------------------------------------------
# Connection helpers
# ----------------------------------------------------------------------------
def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def connect(db_path: Path | str | None = None):
    path = Path(db_path or config.DATABASE_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path=None) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)


# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
def get_setting(key: str, default=None, db_path=None):
    init_db(db_path)
    with connect(db_path) as conn:
        row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return json.loads(row["value"]) if row else default


def set_setting(key: str, value, db_path=None) -> None:
    init_db(db_path)
    with connect(db_path) as conn:
        conn.execute("INSERT INTO settings(key, value) VALUES(?, ?) "
                     "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, json.dumps(value)))


def get_thresholds(db_path=None) -> dict:
    return get_setting("risk_thresholds", dict(config.DEFAULT_RISK_THRESHOLDS), db_path)


def set_thresholds(thresholds: dict, db_path=None) -> None:
    set_setting("risk_thresholds", thresholds, db_path)


# ----------------------------------------------------------------------------
# Students CRUD
# ----------------------------------------------------------------------------
def _next_student_id(conn) -> str:
    """IDs look like STU-2026-0001. The counter never reuses a number, even after deletions."""
    year = datetime.now().year
    key = f"id_counter_{year}"
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    n = (json.loads(row["value"]) if row else 0) + 1
    conn.execute("INSERT INTO settings(key, value) VALUES(?, ?) "
                 "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, json.dumps(n)))
    return f"STU-{year}-{n:04d}"


def add_student(record: dict, reference: str = "", notes: str = "", require_curricular: bool = True,
                db_path=None) -> str:
    clean = validate_student(record, require_curricular)
    reference = (reference or "").strip()[:60]
    notes = (notes or "").strip()[:500]
    init_db(db_path)
    with connect(db_path) as conn:
        sid = _next_student_id(conn)
        cols = ["student_id", "reference", "record_source", "created_at", "updated_at", "notes"] + STUDENT_FIELDS
        vals = [sid, reference, "user_demo", _now(), _now(), notes] + [clean[f] for f in STUDENT_FIELDS]
        conn.execute(f"INSERT INTO students({', '.join(cols)}) VALUES({', '.join('?' * len(cols))})", vals)
    return sid


def get_student(student_id: str, db_path=None) -> dict | None:
    init_db(db_path)
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM students WHERE student_id = ?", (student_id,)).fetchone()
    return dict(row) if row else None


def update_student(student_id: str, record: dict, reference: str | None = None, notes: str | None = None,
                   require_curricular: bool = True, db_path=None) -> None:
    clean = validate_student(record, require_curricular)
    if get_student(student_id, db_path) is None:
        raise KeyError(f"Student {student_id} does not exist.")
    sets = {f: clean[f] for f in STUDENT_FIELDS}
    if reference is not None:
        sets["reference"] = reference.strip()[:60]
    if notes is not None:
        sets["notes"] = notes.strip()[:500]
    sets["updated_at"] = _now()
    with connect(db_path) as conn:
        conn.execute(f"UPDATE students SET {', '.join(f'{k} = ?' for k in sets)} WHERE student_id = ?",
                     list(sets.values()) + [student_id])


def delete_student(student_id: str, delete_assessments: bool = True, db_path=None) -> bool:
    init_db(db_path)
    with connect(db_path) as conn:
        if delete_assessments:
            conn.execute("DELETE FROM assessments WHERE student_id = ?", (student_id,))
        cur = conn.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
    return cur.rowcount > 0


def list_students(search: str = "", db_path=None) -> pd.DataFrame:
    """All students with their latest assessment (risk category), optionally filtered by a search text."""
    init_db(db_path)
    query = """
        SELECT s.*, a.risk_category AS latest_risk, a.p_dropout AS latest_p_dropout,
               a.predicted_status AS latest_status, a.created_at AS latest_assessed_at
        FROM students s
        LEFT JOIN assessments a ON a.assessment_id = (
            SELECT MAX(assessment_id) FROM assessments WHERE student_id = s.student_id)
    """
    params: list = []
    if search:
        query += " WHERE s.student_id LIKE ? OR s.reference LIKE ? OR s.notes LIKE ?"
        params = [f"%{search}%"] * 3
    query += " ORDER BY s.created_at DESC"
    with connect(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


# ----------------------------------------------------------------------------
# Assessments
# ----------------------------------------------------------------------------
def save_assessment(*, student_id: str | None, model_kind: str, model_algorithm: str, model_version: str,
                    predicted_status: str, probabilities: dict, risk: str, thresholds: dict,
                    top_factors: list, interventions: list, inputs: dict, db_path=None) -> int:
    init_db(db_path)
    with connect(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO assessments(student_id, created_at, model_kind, model_algorithm, model_version,
               predicted_status, p_dropout, p_enrolled, p_graduate, risk_category, thresholds, top_factors,
               interventions, inputs) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (student_id, _now(), model_kind, model_algorithm, model_version, predicted_status,
             float(probabilities["Dropout"]), float(probabilities["Enrolled"]), float(probabilities["Graduate"]),
             risk, json.dumps(thresholds), json.dumps(top_factors, default=str), json.dumps(interventions),
             json.dumps(inputs, default=float)))
        return int(cur.lastrowid)


def list_assessments(student_id: str | None = None, risk: list[str] | None = None, db_path=None) -> pd.DataFrame:
    init_db(db_path)
    query, params, where = "SELECT * FROM assessments", [], []
    if student_id:
        where.append("student_id = ?")
        params.append(student_id)
    if risk:
        where.append(f"risk_category IN ({', '.join('?' * len(risk))})")
        params += risk
    if where:
        query += " WHERE " + " AND ".join(where)
    query += " ORDER BY assessment_id DESC"
    with connect(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def get_assessment(assessment_id: int, db_path=None) -> dict | None:
    init_db(db_path)
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM assessments WHERE assessment_id = ?", (assessment_id,)).fetchone()
    if not row:
        return None
    rec = dict(row)
    for k in ("thresholds", "top_factors", "interventions", "inputs"):
        rec[k] = json.loads(rec[k]) if rec[k] else None
    return rec


def delete_assessment(assessment_id: int, db_path=None) -> bool:
    init_db(db_path)
    with connect(db_path) as conn:
        return conn.execute("DELETE FROM assessments WHERE assessment_id = ?", (assessment_id,)).rowcount > 0
