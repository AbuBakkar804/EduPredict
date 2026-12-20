# Viva Preparation Guide

This guide explains how every part of EduPredict works and how to answer the questions an examiner is likely to ask.
Open the file mentioned in each section while you read it.

---

## Part A – The project in 60 seconds

> "EduPredict is a Streamlit platform that analyses student performance and estimates dropout risk. It uses the UCI
> dropout dataset (4,424 Portuguese higher-education students, three outcomes) and the UCI student performance dataset
> (secondary-school grades), each with its own pipeline. I compared five classifiers with 5-fold stratified
> cross-validation and selected Gradient Boosting by the cross-validated F1-score of the Dropout class. On unseen
> students it detects 71% of dropouts with 79% precision. It also has an early-warning model that uses only enrolment
> data, K-Means clustering, SHAP explanations, SQLite record management and PDF reports. Every number in the app is
> computed from the data, and every prediction is labelled as an estimate, not a decision."

---

## Part B – Module by module

### `config.py`
Holds every path, URL, threshold and colour. Paths are built from `Path(__file__)`, so the project runs from any folder
and on Streamlit Cloud. *Why?* One place to change settings; no hard-coded paths in other files.

### `src/data_loader.py`
1. Checks `data/raw/` for the UCI zip; if missing, downloads it with `urllib`.
2. Extracts it **recursively** – the Student Performance zip contains another zip (`student.zip`).
3. Reads CSVs with `sep=";"` and strips header whitespace (one original header ends with a tab).
4. `read_uploaded_csv()` detects `,` vs `;` by counting them in the first line.

### `src/codebook.py`
The dataset stores categories as integers (Course 9500 = Nursing). This file renames columns to snake_case and maps
codes to labels (`decode`, `label`, `fmt_value`).

### `src/preprocessing.py`
- `validate_schema()` lists missing and unexpected columns → used for the upload warning.
- `clean_dropout()` → rename → numeric coercion (bad text becomes NaN and is reported) → impute (median / most
  frequent) → normalise target labels and drop unknown ones → remove duplicates → add engineered features.
- `detect_outliers_iqr()` → Q1 − 1.5·IQR / Q3 + 1.5·IQR. **Outliers are reported, not removed**, because they are
  real students (mature students, zero grades) and often the most at risk.
- `build_preprocessor()` → `ColumnTransformer`: numeric = median impute + `StandardScaler`; codes = most-frequent
  impute + `OneHotEncoder(min_frequency=10, handle_unknown="infrequent_if_exist")`.
  *Why inside the pipeline?* It is fitted on training data only, so test information never leaks into scaling or
  encoding, and the same transformation is automatically applied at prediction time.

### `src/feature_engineering.py`
Approval rates (approved ÷ enrolled, 0 if nothing enrolled), totals, average grade of graded semesters, grade trend,
age group. Defines the **early** (24 features) and **full** (43 features) sets.
*Why approval rate?* Students take different numbers of units; a rate is comparable across course loads.

### `src/train_models.py` (run with `python -m src.train_models`)
For each feature set:
1. Stratified 80/20 split (keeps the 50/32/18 class proportions in both parts).
2. For each algorithm, a `Pipeline(preprocess → model)` inside `RandomizedSearchCV` with 5-fold stratified CV,
   scoring = Dropout-F1.
3. Class imbalance: `class_weight="balanced"` or balanced `sample_weight` for boosting.
4. Test-set evaluation of every tuned model, plus a majority-class baseline.
5. Selection: best CV Dropout-F1 (tie-break CV macro-F1).
6. Saves the bundle (`pipeline`, classes, features, algorithm, version, metrics, background data) with Joblib.
7. Explainability (permutation importance, SHAP) and **out-of-fold predictions** for all students.
Then trains the grade regressors and writes `models/*.json` and `reports/model_training_summary.md`.

### `src/evaluation.py`
All metric calculations, including per-class ROC curves (one-vs-rest) and a custom scorer for Dropout-F1.

### `src/prediction.py`
Loads bundles (cached), recomputes engineered features, enforces the expected columns and dtypes, returns
probabilities, predicted status and risk category. `risk_category(p)` applies the thresholds; `INTERVENTIONS`
holds the recommendation lists and `DISCLAIMER` the responsible-use text.

### `src/explainability.py`
- Built-in importance (summed over one-hot columns – biased towards many-category features).
- Permutation importance on the **test set**.
- SHAP with the **Permutation explainer on P(Dropout)**: model-agnostic, and in probability units, so "+0.12" means
  12 percentage points. Fallback when SHAP is missing: occlusion (replace a feature by its typical value).

### `src/clustering.py`
Standardise 6 academic features → K-Means for k = 2…10 → elbow (inertia) and silhouette → suggest best silhouette
in 3–6 → PCA to 2-D → name clusters by ranking the mean standardised centroid. The dropout rate per cluster is a check
afterwards; the target is never used to cluster.

### `src/database.py`
SQLite tables `students`, `assessments`, `settings`. Validation before every write (ranges, 0/1 fields, approved ≤
enrolled, grade = 0 if nothing approved). IDs `STU-YYYY-NNNN` from a counter in `settings`, so numbers are never
reused. Parameterised queries prevent SQL injection. No names/contacts stored.

### `src/report_generator.py`
ReportLab "platypus" builds PDFs from flowables (paragraphs, tables, a bar chart); a header/footer function draws the
navy band and page numbers. Excel via `pandas.ExcelWriter(openpyxl)`.

### `src/ui.py`, `src/forms.py`, `app.py`, `pages/`
`app.py` sets the page, CSS, database and `st.navigation`. `ui.py` holds the Plotly theme, cached loaders
(`st.cache_data` / `st.cache_resource` keyed by file modification time), KPI cards, threshold settings and
`risk_scores()`. `forms.py` renders the same student form on two pages. Each page file is only UI code.

---

## Part C – Likely questions and good answers

**Why didn't you merge the two datasets?**
They describe different students (university vs secondary school), different countries' systems, different columns and
different targets. There is no common key. Merging would create meaningless rows.

**Why three classes instead of dropout vs not-dropout?**
The dataset defines three outcomes and "Enrolled" is genuinely different (still studying). Keeping it avoids
mislabelling. Risk is still read from P(Dropout), which is what matters for intervention.

**Why is accuracy not your main metric?**
The always-Graduate baseline gets 49.9% accuracy and finds no dropouts. We care about catching dropouts (recall) without
flagging everyone (precision), so the Dropout-class F1 is the criterion.

**Why select on cross-validation and not on the test set?**
If I choose the model with the best test score, the test score is no longer an unbiased estimate – I have used it to
make a decision. CV on the training split is for choosing; the test split is for reporting.

**But Random Forest did better on the test set – isn't that a mistake?**
It did (0.788 vs 0.747 Dropout-F1). The CV scores of the ensembles differ by about one to two standard deviations, so
they are statistically close and the test split (885 students) is one noisy sample. I kept the pre-defined rule and
report the discrepancy instead of changing the choice after seeing test results.

**What is stratified splitting?**
Splitting so that each part keeps the original class proportions (≈50/32/18). Without it, a random split could leave
too few Enrolled students in a fold.

**How did you handle class imbalance?**
Balanced class weights (each class contributes equally to the loss) and balanced sample weights for Gradient
Boosting/XGBoost, which have no `class_weight` option for multi-class.

**What is data leakage and how did you avoid it?**
Using information during training that would not be available at prediction time, or test data influencing training.
Avoided by: preprocessing inside the pipeline (fit on training folds only), the target never used as a feature or for
clustering, and out-of-fold predictions for the dashboard instead of in-sample predictions.

**What are out-of-fold predictions?**
The data is split into 5 folds; each fold is predicted by a model trained on the other 4. Every student gets a
prediction from a model that never saw them.

**Explain precision, recall, F1.**
Precision = of the students flagged as Dropout, how many really dropped out. Recall = of the real dropouts, how many
were flagged. F1 = 2·P·R / (P + R), high only if both are high.

**What does ROC-AUC mean here?**
For each class vs the rest, the probability that a random positive student gets a higher score than a random
negative one. 0.5 = chance, 1 = perfect. Macro average over the three classes ≈ 0.885.

**Why is the Enrolled class hardest?**
Those students are mid-way: some will graduate, some will drop out, so their features overlap with both classes.

**Why two models (early and full)?**
Timing. At enrolment there are no grades; the early model can flag students immediately but is less accurate
(F1 ≈ 0.62). After the first year the full model is much better (≈ 0.75).

**How do Random Forest and Gradient Boosting differ?**
RF builds many deep trees independently on bootstrap samples and averages them (reduces variance). GB builds shallow
trees sequentially, each correcting the previous errors (reduces bias), controlled by learning rate and number of trees.
XGBoost is an optimised, regularised gradient-boosting implementation.

**Why scale features?**
Logistic Regression's regularisation and optimisation depend on feature scale; K-Means uses Euclidean distance. Trees do
not need scaling but are not harmed.

**What is SHAP?**
A method from cooperative game theory (Shapley values) that splits a prediction into contributions of each feature so
that base value + sum of contributions = prediction. I compute it on P(Dropout), so contributions are in probability points.

**Difference between permutation importance and SHAP?**
Permutation importance is global: how much the model's score drops when one feature is shuffled. SHAP is local (per
student) and can be averaged for a global view. They agree here on the top features.

**Does unpaid tuition cause dropout?**
The data cannot show that. It is strongly associated and predictive, but it could be a symptom (students who have
decided to leave stop paying) or a sign of financial hardship. Proving cause needs experiments or causal methods.

**How did you choose k for K-Means?**
Elbow method and silhouette for k = 2…10. k = 2 has the highest silhouette but only separates students with/without
graded units, so I take the best silhouette in 3–6, which is k = 3 (0.338). The user can change k.

**How are cluster names decided?**
Not by hand: each cluster's centroid is averaged in standard deviations; clusters are ranked by that score and named
from "High Performing" to "Academically At-Risk". The observed dropout rates (14.8% → 82.2%) confirm the ranking.

**How are risk thresholds chosen?**
Defaults 30% / 60% on P(Dropout), editable in the sidebar and saved in SQLite. They are policy choices: lower thresholds
catch more dropouts but flag more students who would stay. The Dropout Risk Prediction page shows this trade-off.

**Are the probabilities exact chances?**
No. The models were trained with balanced class weights, which shifts probabilities upward for minority classes. They
rank students well (AUC ≈ 0.89) but are not calibrated frequencies. Calibration is listed as future work.

**What happens with a CSV with wrong columns?**
`validate_schema()` lists missing columns and the app shows a schema-mismatch warning and does not predict.

**How is privacy protected?**
No names, contact details or ID numbers are stored; dataset rows are never written to the database; user records are
labelled as demonstrations; Streamlit telemetry is off.

**What would you improve?**
Probability calibration, a fairness audit across gender/age, semester-wise models, authentication, a hosted database,
and validation on another institution's data.

---

## Part D – Live demo script (5 minutes)

1. **Dashboard** → filter Course = Nursing, then Status = Dropout; point at KPIs and correlation heatmap.
2. **Individual Assessment** → Predict with defaults; change *Tuition fees up to date* to *No* and 1st/2nd semester
   approved units to 1; Predict again; show the risk jump and the SHAP factor chart; download the PDF.
3. **Machine Learning Models** → comparison table, selection explanation, confusion matrix, monitoring tab.
4. **Clustering** → elbow/silhouette, k = 3 vs k = 4, cluster descriptions.
5. **Factors** → permutation vs SHAP, correlation-vs-causation box.
6. **Student Management** → add a student, show the generated ID, assessment history.

## Part E – Commands to remember

```bash
pip install -r requirements.txt
streamlit run app.py
python -m src.train_models        # retrain (≈5–10 min)
pytest                            # 43 tests
```
