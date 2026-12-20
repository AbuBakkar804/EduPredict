# Final Project Report

## Student Performance Analytics & Dropout Prediction System
### EduPredict – Student Intelligence & Academic Risk Analytics

**Student:** Ahmad Wali · BS Computer Science · Section DS, Department of Computer Science, University of Engineering and
Technology, Mardan · **Course:** Data Science (5th semester)

---

## Abstract

EduPredict is a web-based analytics platform that helps academic staff understand student performance and identify
students at risk of dropping out. It uses two public UCI datasets: 4,424 higher-education students from a Portuguese
polytechnic (outcome: Dropout / Enrolled / Graduate) and 1,044 secondary-school records (final grade 0–20). Five
classification algorithms were tuned with 5-fold stratified cross-validation and compared with a focus on the
Dropout class. The selected Gradient Boosting model reaches a test-set Dropout recall of 0.711, Dropout F1 of 0.747,
accuracy of 0.746 and one-vs-rest ROC-AUC of 0.885 (majority baseline: accuracy 0.499, Dropout F1 0). An early-warning
model using only enrolment information reaches a Dropout F1 of 0.617. K-Means clustering identifies an
"Academically At-Risk" group (20% of students, 82% observed dropout), and permutation importance and SHAP show that
tuition-fee status, first-year approval rates and age are the most influential predictors. The Streamlit application
provides a filterable dashboard, individual assessments with explanations, SQLite record management, model monitoring
and PDF/CSV/Excel reports.

## 1. Introduction

Early identification of students who may leave allows timely academic and financial support. The aim of this project
was to build a complete, honest and explainable data-science system – from raw public data to a deployable
application – rather than a single model in a notebook.

## 2. Objectives

1. Clean and analyse two real datasets with separate pipelines.
2. Predict Dropout / Enrolled / Graduate with probabilities; compare five algorithms.
3. Choose the model by a clearly justified criterion that prioritises detecting dropouts.
4. Cluster students and interpret clusters from statistics.
5. Explain predictions while separating correlation, predictive importance and causation.
6. Provide record management, monitoring and reports in a professional interface.

## 3. Literature and related work (brief)

Realinho et al. (2022, *Data*, 7(11), 146) introduced the dropout dataset and reported that first-semester academic
results and financial variables are strong predictors. Cortez & Silva (2008) showed that secondary-school final grades
are predicted well when earlier period grades are available and poorly without them. Lundberg & Lee (2017) proposed
SHAP values for model-agnostic explanations. This project reproduces these qualitative findings on the same data.

## 4. Data

See `docs/04_Dataset_Description.md`. Key facts: no missing values, no duplicates; target imbalance 49.9 / 32.1 / 17.9%;
676 students approved no unit in year 1 (80.8% of them dropped out); dropout is 86.6% when tuition fees are not up to
date vs 24.7% otherwise.

## 5. Methodology

See `docs/05_ML_Methodology.md`. Summary: stratified 80/20 split; preprocessing inside sklearn pipelines; balanced class
weights; randomized hyper-parameter search with 5-fold stratified CV optimising Dropout-F1; evaluation on the held-out
test set; selection by CV Dropout-F1; out-of-fold predictions for every student; SHAP (probability scale) and
permutation importance; K-Means with elbow, silhouette and PCA.

## 6. System design

- **Architecture:** modular `src/` package (loader, preprocessing, feature engineering, training, evaluation,
  prediction, explainability, clustering, database, reports, UI helpers) and 11 Streamlit pages.
- **Database:** SQLite tables `students`, `assessments`, `settings` with validation, unique non-reused IDs and
  parameterised queries.
- **Reports:** ReportLab PDFs for assessments, model comparison and dataset summaries; CSV and Excel exports.

Details: `docs/03_Technical_Documentation.md`.

## 7. Results

### 7.1 Dropout models (test set, 885 students)

| Model | CV Dropout F1 | Dropout F1 | Dropout Recall | Accuracy | ROC-AUC |
|---|---|---|---|---|---|
| Baseline (majority) | – | 0.000 | 0.000 | 0.499 | 0.500 |
| Logistic Regression | 0.782 | 0.743 | 0.694 | 0.728 | 0.884 |
| Decision Tree | 0.771 | 0.757 | 0.687 | 0.713 | 0.853 |
| Random Forest | 0.787 | 0.788 | 0.768 | 0.779 | 0.890 |
| **Gradient Boosting (selected)** | **0.803** | 0.747 | 0.711 | 0.746 | 0.885 |
| XGBoost | 0.799 | 0.753 | 0.708 | 0.736 | 0.884 |

Gradient Boosting was selected by the pre-registered rule (best CV Dropout-F1). Random Forest performed better on this
particular test split; the CV differences among the ensembles are within about one to two standard deviations, so they
are statistically close. The selection was not changed after seeing the test results, to keep the test estimate unbiased.

Early-warning model (enrolment data only): XGBoost, Dropout F1 0.617, recall 0.602, ROC-AUC 0.761.

### 7.2 Risk categories (out-of-fold, thresholds 30% / 60%)
1,130 students are High risk; 88.6% of them actually dropped out, and the High category contains 70.4% of all
dropouts. 234 students who were still enrolled are Medium or High risk.

### 7.3 Grade models (UCI #320)
With G1/G2: XGBoost RMSE 1.41, R² 0.87. Without: RMSE 3.28, R² 0.28 (baseline RMSE 3.85).

### 7.4 Clustering
k = 3 suggested (silhouette 0.338): High Performing (33.1%, dropout 14.8%), Average Performing (46.7%, 22.7%),
Academically At-Risk (20.2%, 82.2%).

### 7.5 Explainability
Top features by permutation importance and SHAP: tuition fees up to date, 2nd-semester approval rate, overall
approval rate, age at enrolment, course. Correlations: overall approval rate r = −0.65, tuition fees up to date
r = −0.43, age r = +0.25.

Screenshots of every module are in `docs/screenshots/`.

## 8. Testing

43 automated tests (unit, model, database, headless page tests) pass; manual browser checks covered layout, uploads,
active-dataset switching and PDFs. See `docs/06_Testing_Documentation.md`.

## 9. Discussion

- **Accuracy is not enough:** the "always Graduate" baseline reaches 49.9% accuracy while detecting zero dropouts.
- **The Enrolled class is hard** (recall 0.58): these students are mid-way and resemble both other groups.
- **Timing trade-off:** the full model is more accurate but needs a year of results; the early model warns earlier
  with lower accuracy. Both are offered.
- **Fee status is the strongest single signal**, but it is not proven to be a cause: unpaid fees may reflect hardship
  that causes dropout, or a decision to leave that has already been made.

## 10. Ethical considerations

Predictions are estimates and must not be the sole basis for decisions. Sensitive attributes (gender, age, nationality,
marital status) are model inputs; the system therefore labels every prediction with a disclaimer and frames outputs as
support recommendations. No personal identifiers are stored, and user-created records are labelled as demonstrations.

## 11. Limitations

One institution; historical data; uncalibrated, class-balanced probabilities; no causal analysis; no live outcome
monitoring; secondary dataset contains repeated students across subjects; ephemeral storage on Streamlit Cloud.

## 12. Future work

Probability calibration (Platt/isotonic) and threshold optimisation by intervention cost; fairness audit across
gender/age groups; semester-by-semester models; causal methods for fee-support policies; authentication and roles;
PostgreSQL storage; integration with a student-information system; drift monitoring with new cohorts.

## 13. Conclusion

EduPredict delivers a complete, tested and documented analytics platform built on real data. It predicts dropout with
a recall of about 0.71 on unseen students, explains its predictions, and presents the results in a form academic staff
can use – while being explicit about uncertainty and the limits of what the data can show.

## References

1. Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). Predict Students' Dropout and Academic Success [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89
2. Realinho, V., Machado, J., Baptista, L., & Martins, M. V. (2022). Predicting Student Dropout and Academic Success. *Data*, 7(11), 146.
3. Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T
4. Cortez, P., & Silva, A. (2008). Using Data Mining to Predict Secondary School Student Performance. *Proc. 5th FUBUTEC*, 5–12.
5. Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS 30*.
6. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
7. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD '16*.
8. Breiman, L. (2001). Random Forests. *Machine Learning*, 45, 5–32.
