"""About Project - purpose, data, architecture, methods, ethics and credits."""
import streamlit as st

import config
from src import ui

ui.page_header("About Project", config.PROJECT_TITLE, f"v{config.APP_VERSION}")
registry = ui.load_json(config.MODEL_REGISTRY_PATH)

c1, c2 = st.columns([1.3, 1])
with c1:
    st.markdown(f"""
### Problem statement
Universities lose many students in the first years of study. Dropout is usually noticed only after it happens,
when support can no longer help. Teachers and administrators need an **early, evidence-based signal** of which
students may be struggling, and an understanding of **which factors go with academic success**.

### Objectives
1. Analyse real student records to describe performance and outcomes.
2. Predict each student's likely outcome (**Dropout / Enrolled / Graduate**) with the probability of each.
3. Compare five classification algorithms with honest validation, focusing on detecting dropouts.
4. Group students with similar academic profiles (K-Means).
5. Explain predictions (feature importance, permutation importance, SHAP) without claiming causation.
6. Provide record management, assessment history and professional reports.

### Scope
Decision **support** for academic staff. The system does not make decisions about students, does not store
personal identity data, and is trained on public research data from one Portuguese institution.
""")
with c2:
    st.markdown("### Datasets")
    for info in (config.DROPOUT_DATASET, config.PERFORMANCE_DATASET):
        st.markdown(f"**[{info['name']}]({info['page_url']})** (UCI #{info['uci_id']}, {info['license']})")
        st.caption(info["citation"])
    st.markdown("""
The two datasets have **different students, schemas and targets** and are processed by **separate pipelines**:
- **#697** – 4,424 higher-education students, 36 features → 3-class outcome.
- **#320** – 1,044 secondary-school records (Maths + Portuguese) → final grade G3 (0–20).
""")
    if registry:
        st.markdown(f"**Models trained:** {registry['training_date']} · full model "
                    f"**{registry['dropout']['models']['full']['algorithm']}**, early model "
                    f"**{registry['dropout']['models']['early']['algorithm']}**")

ui.section("System architecture")
st.graphviz_chart("""
digraph G {
  rankdir=TB; ranksep=0.35; nodesep=0.3; bgcolor="transparent"; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11,
  color="#0B1F3A", fillcolor="#EEF3FB"]; edge [color="#5B6472"];
  uci [label="UCI datasets\\n(#697, #320)", fillcolor="#DBEAFE"];
  up  [label="CSV upload", fillcolor="#DBEAFE"];
  load [label="data_loader\\ndownload · extract · read"];
  prep [label="preprocessing\\nvalidate · clean · outliers"];
  fe [label="feature_engineering\\napproval rates · avg grade"];
  train [label="train_models\\n5 algorithms · CV tuning\\nselection by Dropout-F1"];
  models [label="models/*.pkl\\n+ metrics JSON", shape=cylinder, fillcolor="#FFFFFF"];
  xai [label="explainability\\nimportance · permutation · SHAP"];
  clus [label="clustering\\nK-Means · silhouette · PCA"];
  pred [label="prediction\\nprobabilities · risk category"];
  db [label="SQLite\\nstudents · assessments", shape=cylinder, fillcolor="#FFFFFF"];
  ui [label="Streamlit UI\\n11 pages", fillcolor="#0B1F3A", fontcolor="white"];
  rep [label="report_generator\\nPDF · CSV · Excel"];
  uci -> load; up -> prep; load -> prep -> fe -> train -> models;
  train -> xai; models -> pred; fe -> clus; pred -> ui; xai -> ui; clus -> ui; db -> ui; ui -> db; ui -> rep;
}
""", width="content")

c1, c2 = st.columns(2)
with c1:
    ui.section("Technology stack")
    st.markdown("""
| Layer | Tools |
|---|---|
| Language | Python 3.11+ |
| Interface | Streamlit (multipage, custom CSS) |
| Data | Pandas, NumPy |
| Charts | Plotly (interactive), Matplotlib/Seaborn (notebook, SHAP plot) |
| ML | scikit-learn, XGBoost (optional) |
| Explainability | SHAP, permutation importance |
| Storage | SQLite, Joblib |
| Reports | ReportLab (PDF), openpyxl (Excel) |
""")
with c2:
    ui.section("Responsible use")
    st.markdown("""
- Predictions are **estimates from historical patterns**, never certainties about a person.
- They must **never** be the sole basis for decisions such as exclusion, grading or funding.
- Inputs include sensitive attributes (gender, age, nationality). Use results only to **offer support**.
- Correlation ≠ causation: important features are associated with outcomes, not proven causes.
- No names, contacts or ID numbers are stored; database records are labelled as demonstration data.
""")
    ui.section("Developed by")
    st.markdown("Ahmad Wali · BS Computer Science · Section DS, Department of Computer Science, "
                "University of Engineering and Technology, Mardan · 5th-semester Data Science project")
