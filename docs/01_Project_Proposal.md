# Project Proposal

**Title:** Student Performance Analytics & Dropout Prediction System (EduPredict – Student Intelligence & Academic Risk Analytics)
**Course:** Data Science – 5th-semester semester project
**Student:** Ahmad Wali · BS Computer Science · Section DS · Department of Computer Science · UET Mardan

---

## 1. Background

Student dropout is one of the most costly problems in higher education. A student who leaves loses time and money,
and the institution loses funding and reputation. In most universities dropout is noticed only after the student has
stopped attending, when support can no longer help. Institutions already collect data that could reveal risk much
earlier: admission grades, financial status, and first-semester results.

## 2. Problem statement

Academic staff do not have a simple, evidence-based tool that (a) summarises student performance, (b) estimates
which students are at risk of dropping out early enough to act, and (c) explains which factors are associated with
that risk.

## 3. Objectives

1. Build cleaning and analysis pipelines for two real public datasets (UCI #697 and UCI #320).
2. Train and compare five classification algorithms (Logistic Regression, Decision Tree, Random Forest, Gradient
   Boosting, XGBoost) to predict *Dropout / Enrolled / Graduate*, with emphasis on recall and F1 for *Dropout*.
3. Provide an **early-warning** model (enrolment data only) and a **full** model (with first-year results).
4. Segment students with K-Means clustering and interpret the clusters from their statistics.
5. Explain predictions with feature importance, permutation importance and SHAP, distinguishing correlation,
   predictive importance and causation.
6. Deliver an interactive Streamlit platform with dashboard, assessment form, SQLite record management and PDF/CSV/Excel reports.

## 4. Scope

**In scope:** analytics and decision support for teachers/administrators; demonstration student records; model
evaluation and monitoring information; exports.
**Out of scope:** automatic decisions about students; storage of personal identity data; integration with a real
student-information system; live retraining from production data.

## 5. Data

| Dataset | Source | Size | Target |
|---|---|---|---|
| Predict Students' Dropout and Academic Success | UCI #697 (Realinho et al., 2021) | 4,424 × 37 | Dropout / Enrolled / Graduate |
| Student Performance | UCI #320 (Cortez, 2008) | 395 + 649 records × 33 | Final grade G3 (0–20) |

Both are licensed CC BY 4.0. They contain different students and schemas, so they are processed separately.

## 6. Methodology (summary)

CRISP-DM style: data understanding (EDA notebook) → preparation (validation, imputation, duplicate removal,
outlier reporting, feature engineering) → modelling (sklearn pipelines, stratified 80/20 split, randomized search
with 5-fold stratified CV, class balancing) → evaluation (accuracy, precision, recall, F1, confusion matrix, ROC-AUC,
selection by cross-validated Dropout-F1) → deployment (Streamlit + SQLite + ReportLab).

## 7. Tools

Python, Pandas, NumPy, scikit-learn, XGBoost, SHAP, Plotly, Matplotlib, Seaborn, Streamlit, SQLite, Joblib,
ReportLab, openpyxl, pytest.

## 8. Expected outcomes

- A working web application with 11 pages.
- Trained, saved and documented models with honestly reported metrics.
- An EDA notebook, documentation set, automated tests, and deployment instructions.

## 9. Plan

| Phase | Work |
|---|---|
| 1 | Architecture, dataset acquisition |
| 2 | Preprocessing, EDA |
| 3 | Model training and evaluation |
| 4 | Clustering and explainability |
| 5 | Streamlit pages |
| 6 | SQLite integration |
| 7 | PDF/CSV/Excel reports |
| 8 | Testing and debugging |
| 9 | Documentation and deployment |

## 10. Ethical considerations

Predictions are estimates, not facts about individuals. The system is designed to trigger **support**, never
punishment; sensitive attributes are handled transparently; no identifying personal data is stored.
