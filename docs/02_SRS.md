# Software Requirements Specification (SRS)

**System:** EduPredict – Student Intelligence & Academic Risk Analytics · Version 1.0

## 1. Introduction

### 1.1 Purpose
This document specifies the functional and non-functional requirements of EduPredict, a web application that
analyses student performance, predicts dropout risk and explains the factors associated with academic outcomes.

### 1.2 Intended users
| User | Needs |
|---|---|
| Teacher / course coordinator | Assess individual students, see suggested support actions, download a report |
| Academic administrator | Institution-level dashboard, cohort risk lists, exports |
| Data analyst / examiner | Model comparison, metrics, explainability, monitoring |

### 1.3 Definitions
*Risk category* – Low / Medium / High, derived from the estimated probability of Dropout using configurable thresholds.
*Out-of-fold (OOF) estimate* – a prediction for a dataset student made by a model that did not see that student in training.
*Demonstration record* – a student record created by a user in the app (stored in SQLite, labelled `user_demo`).

## 2. Overall description

### 2.1 Product perspective
Stand-alone Streamlit application, local or on Streamlit Community Cloud. Data: two UCI datasets (CSV inside zips).
Models: scikit-learn/XGBoost pipelines saved with Joblib. Storage: SQLite file.

### 2.2 Constraints
- Python 3.11–3.13; packages pinned in `requirements.txt`.
- No personal identifiers are stored.
- Models are trained offline by `src/train_models.py`; the app never retrains automatically.

### 2.3 Assumptions
Users have the UCI zips in `data/raw/` or internet access for the first download.

## 3. Functional requirements

| ID | Requirement | Page / module |
|---|---|---|
| FR-01 | Load both UCI datasets, downloading them if missing | `data_loader` |
| FR-02 | Validate schema, convert types, impute missing values, remove duplicates, report outliers | `preprocessing` |
| FR-03 | Show dataset information: rows, dtypes, missing values, statistics, outliers, sample rows | Data Management |
| FR-04 | Accept CSV uploads (',' or ';'), detect dataset type, warn on schema mismatch | Data Management, Dropout Risk Prediction, ML Models |
| FR-05 | Download processed datasets (CSV, labelled CSV, Excel) | Data Management |
| FR-06 | Dashboard KPIs: total, graduated, at risk, dropouts, average performance, graduation rate | Overview Dashboard |
| FR-07 | Dashboard charts (10) that update with filters on gender, course, age group, status, scholarship | Overview Dashboard |
| FR-08 | Performance analysis: grades, averages, high/low performers, group comparison, periods/semesters, unusual patterns, written insights | Student Performance Analysis |
| FR-09 | Train and compare 5 classifiers with tuning, stratified split, class balancing | `train_models` |
| FR-10 | Report accuracy, precision, recall, F1, confusion matrix, ROC-AUC, classification report | Machine Learning Models |
| FR-11 | Select the best model by CV Dropout-F1 and explain the criterion | Machine Learning Models |
| FR-12 | Persist models and metrics with Joblib/JSON | `models/` |
| FR-13 | Individual assessment form with validated inputs from the dataset's features; early or full model | Individual Student Assessment |
| FR-14 | Output predicted status, class probabilities, dropout probability, risk category, influential factors, interventions, disclaimer | Individual Student Assessment |
| FR-15 | Configurable risk thresholds, persisted | Sidebar, `database.settings` |
| FR-16 | Batch scoring of the dataset (OOF) or an uploaded CSV; risk list with filters and download | Dropout Risk Prediction |
| FR-17 | K-Means with scaling, elbow, silhouette, suggested k, PCA plot, profiles, labels from statistics | Student Clustering |
| FR-18 | Feature importance, permutation importance, SHAP summary, individual explanation, correlation | Factors Affecting Performance |
| FR-19 | SQLite CRUD for students, unique IDs, search, risk filter, assessment history | Student Management |
| FR-20 | PDF assessment report, model comparison report, dataset summary report; CSV and Excel exports | Reports & Export |
| FR-21 | Model monitoring: version, training date, dataset size, features, metrics, prediction history, limitations | Machine Learning Models → Monitoring |
| FR-22 | Grade prediction for the secondary dataset (with / without prior grades) | Student Performance Analysis |

## 4. Non-functional requirements

| ID | Category | Requirement |
|---|---|---|
| NFR-01 | Usability | Sidebar navigation; consistent navy/white/blue design; every chart titled and labelled |
| NFR-02 | Performance | Pages load in a few seconds after the first visit (cached data/models) |
| NFR-03 | Reliability | Clear error messages for missing models/data, invalid input and schema mismatch; no crashes |
| NFR-04 | Correctness | No hard-coded statistics or metrics; everything computed from data |
| NFR-05 | Privacy | No names/contacts/ID numbers stored; dataset rows never written to the DB; telemetry disabled |
| NFR-06 | Portability | Relative paths; runs in VS Code terminal and on Streamlit Community Cloud |
| NFR-07 | Maintainability | Modular `src/` package, one page per file, central `config.py`, docstrings |
| NFR-08 | Testability | pytest suite including headless page tests |
| NFR-09 | Ethics | Disclaimers on every prediction; interventions labelled as recommendations |

## 5. Data requirements

**students** – `student_id` (PK, `STU-YYYY-NNNN`), `reference`, `record_source`, timestamps, `notes`, 36 model fields
(first-year fields nullable).
**assessments** – `assessment_id` (PK), `student_id` (FK, nullable for ad-hoc), model kind/algorithm/version,
predicted status, three probabilities, risk category (CHECK constraint), thresholds, factors, interventions, inputs (JSON).
**settings** – key/value (risk thresholds, ID counters).

## 6. Validation rules

Binary fields ∈ {0,1}; age 15–80; grades 0–200 (admission/previous) and 0–20 (semester); unit counts 0–60;
approved ≤ enrolled; semester grade must be 0 when no unit was approved (as in the dataset); macro indicators in plausible ranges.

## 7. Acceptance criteria

All pages render without exceptions; predictions use trained models; database CRUD works; PDFs open; CSV uploads are
validated; the automated test suite passes.
