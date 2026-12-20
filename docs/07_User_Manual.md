# User Manual

## Starting the application
```bash
streamlit run app.py
```
Your browser opens at http://localhost:8501. Use the **sidebar** to move between pages. The **⚙️ Risk thresholds**
box in the sidebar sets the Low/Medium/High boundaries used everywhere (saved automatically).

---

## 1. Overview Dashboard
- Use the **Filters** row (gender, course, age group, academic status, scholarship). Leave a filter empty to include everyone.
- KPI cards and all charts recalculate for the filtered students.
- *Students at Risk* = students still **Enrolled** whose estimated dropout risk is Medium or High.

## 2. Student Performance Analysis
- **Secondary school grades** tab: choose a subject, compare groups with the *Group students by* selector, review
  period progression (G1→G2→G3), absences, top performers and unusual patterns.
- **Higher-education semesters** tab: semester grades and approval rates by outcome, outliers, unusual patterns.
- **Final-grade predictor** tab: fill in the form and press *Predict final grade*.

## 3. Dropout Risk Prediction
1. Choose the model (full or early-warning).
2. Choose *UCI dataset* or *Upload a CSV file* (download the template first if needed).
3. Review the risk distribution and the outcome-by-risk chart.
4. Filter the risk list (default: High + Medium among students still enrolled) and **Download** it.

## 4. Individual Student Assessment
1. Pick the model: **Full** (student has first-year results) or **Early-warning** (new student).
2. *Start from*: a typical student or a saved student.
3. Fill in the form. Codes are shown with labels, e.g. *Nursing [9500]*.
4. Press **🎯 Predict**. You get the predicted status, the three probabilities, the dropout probability with risk
   category and gauge, the most influential factors, and suggested support actions.
5. Optionally tick *Also create a new student record*, add a reference, and press **💾 Save assessment**.
6. Press **📄 Download PDF report** for a printable report.

Validation messages appear if values are impossible (e.g. more approved than enrolled units).

## 5. Machine Learning Models
- **Model comparison**: metric table and chart for every algorithm; explanation of the selection criterion.
- **Confusion matrix & ROC**: pick any model to inspect.
- **Grade models**: regression results for the secondary dataset.
- **Model monitoring**: model versions, training date, dataset size, features, prediction history, schema checker, limitations.

## 6. Student Clustering
Choose features, read the elbow and silhouette charts, adjust **k** with the slider, then inspect the PCA plot,
cluster sizes, outcomes per cluster, centroid heatmap and the automatic description of each cluster.

## 7. Factors Affecting Performance
Read the warning about correlation vs causation first. Tabs: top features (permutation and built-in), SHAP summary
(tick the box for the native SHAP plot), individual explanation (move the slider through test students), correlation
and group statistics.

## 8. Student Management
- **View & search**: search by ID/reference/notes; filter by latest risk; export CSV.
- **Add student**: choose the stage (with or without results) and fill the form. A unique ID such as `STU-2026-0001` is created.
- **Update student**: select, edit, *Save changes*.
- **Delete student**: select, tick the confirmation, *Delete student* (also deletes its assessments).
- **Assessment history**: filter, open an assessment, download its PDF, or delete it.

Do **not** type names, phone numbers or ID numbers into *Reference* or *Notes*.

## 9. Data Management
Inspect both datasets (types, statistics, outliers), download processed data (CSV, labelled CSV, Excel), and upload a
CSV. A valid dropout CSV with a Target column can be made the **active dataset** for the analytics pages; switch back
any time.

Ready-made example files: `data/sample/sample_upload_dropout.csv` and `data/sample/sample_upload_performance.csv`.

## 10. Reports & Export
Assessment PDF, model comparison PDF/CSV/Excel, dataset summary PDF/CSV/Excel, cohort risk list, and student/assessment exports.

## 11. About Project
Purpose, datasets and citations, architecture diagram, technology stack, responsible-use notes.

---

## Troubleshooting
| Message | Fix |
|---|---|
| "models have not been trained yet" | `python -m src.train_models` |
| "saved model could not be loaded" | `pip install -r requirements.txt` (pinned versions) or retrain |
| "dataset could not be loaded" | put both UCI zips in `data/raw/` or connect to the internet once |
| Schema mismatch warning on upload | the CSV is missing required columns; compare with the template |
