# Testing Documentation

## 1. Strategy

| Level | Tool | What is tested |
|---|---|---|
| Unit | pytest | loading, cleaning, validation, feature engineering, outliers, risk logic, DB operations, report generation |
| Model | pytest | bundle contents, probability validity, early model without results, selection rule, baseline comparison, OOF coverage |
| Integration / UI | `streamlit.testing.v1.AppTest` | every page renders without exceptions; the assessment form predicts end-to-end |
| Manual | browser | visual layout, charts, downloads, uploads (see §4) |

Run: `pip install -r requirements-dev.txt` then `pytest` from the project root.

## 2. Automated test results

Run on 2026-12-20 with Python 3.13 / pytest 9.1: **43 passed, 0 failed** (≈14 s).

| File | Tests | Covers |
|---|---|---|
| `tests/test_preprocessing.py` | 12 | dataset shape & target counts; header tab stripping; both subjects loaded; schema validation; dataset-type detection; imputation, coercion and duplicate removal; invalid target removal; engineered features incl. division by zero; no target leakage in feature sets; IQR outliers; unseen categories; `,`/`;` upload detection |
| `tests/test_database.py` | 6 | add/get/update/delete; IDs never reused; validation errors (age, binary, approved > enrolled, non-numeric, unknown ID); early-stage records; search, assessments, risk filter, cascade delete; settings round-trip |
| `tests/test_prediction.py` | 12 | threshold logic and validation; bundle format; probabilities sum to 1; early model; missing-column error; model beats baseline; selected = best CV; OOF covers all students; single explanation; grade model range; cluster naming follows statistics; PDF/Excel generation |
| `tests/test_app_pages.py` | 13 | 11 pages + `app.py` render; assessment predict flow |

## 3. Test cases for the main requirements

| ID | Requirement | Steps | Expected | Result |
|---|---|---|---|---|
| TC-01 | Load data | start app | dashboard shows 4,424 students | Pass |
| TC-02 | Filters | select Gender = Female, Status = Dropout | all KPIs/charts recompute; no errors | Pass |
| TC-03 | Empty filter result | choose a combination with no students | warning "No students match" | Pass |
| TC-04 | Assessment – full model | press Predict with defaults | status, 3 probabilities, risk, factors, actions | Pass |
| TC-05 | Assessment – early model | switch model, Predict | curricular fields hidden; prediction shown | Pass |
| TC-06 | Validation | approved (30) > enrolled (6) | error listing the problem; no prediction | Pass |
| TC-07 | Save assessment + new student | tick checkbox, Save | success with STU-YYYY-NNNN ID | Pass |
| TC-08 | Student CRUD | add, update, delete (with confirmation) | DB changes reflected | Pass |
| TC-09 | Risk filter | filter students by High | only High shown | Pass |
| TC-10 | Batch prediction | UCI data, early model | risk distribution + list + CSV | Pass |
| TC-11 | Upload with wrong schema | upload CSV lacking columns | schema-mismatch warning | Pass (unit-tested `validate_schema`) |
| TC-12 | Thresholds | move sidebar slider | categories change on all pages; saved in DB | Pass |
| TC-13 | Clustering | change k to 4 | new labels, profiles, plots | Pass |
| TC-14 | SHAP | tick native SHAP plot | matplotlib summary plot | Pass |
| TC-15 | PDF reports | download assessment, comparison, dataset PDFs | valid PDFs open | Pass (rendered and inspected) |
| TC-16 | Excel export | download workbook | valid .xlsx | Pass |
| TC-17 | Missing models | delete `models/*.pkl`, open a model page | message with training command | Pass (`require_models`) |
| TC-18 | Grade predictor | Predict final grade | two predictions with typical error | Pass |

## 4. Manual checks performed

- All 11 pages opened in Chrome at 1500 px width; charts checked for overlapping labels and legends.
- PDF reports rendered to images and inspected (layout, tables, characters).
- CSV upload paths: Streamlit's file uploader cannot be driven by AppTest, so the upload logic
  (`read_uploaded_csv`, `validate_schema`, `clean_dropout`) is covered by unit tests and was exercised manually.

## 5. Known limitations of testing

No load testing; no cross-browser matrix; uploaded-file UI paths tested manually; metric values depend on library
versions (tests check relationships, e.g. "beats baseline", not exact numbers).
