"""
app.py - EduPredict entry point.

Run:  streamlit run app.py

This file only sets up the page, the styling, the database and the sidebar
navigation. Each page lives in its own file inside pages/.
"""
import streamlit as st

import config
from src import database, ui

st.set_page_config(page_title=config.APP_FULL_NAME, page_icon="🎓", layout="wide",
                   initial_sidebar_state="expanded")
ui.load_css()

try:
    database.init_db()
except Exception as exc:  # e.g. read-only file system
    st.sidebar.warning(f"Database unavailable: {exc}")

st.logo(str(config.ASSETS_DIR / "logo.svg"), size="large")

pages = {
    "Analytics": [
        st.Page("pages/dashboard.py", title="Overview Dashboard", icon="📊", default=True),
        st.Page("pages/performance.py", title="Student Performance Analysis", icon="📈"),
    ],
    "Prediction": [
        st.Page("pages/dropout_prediction.py", title="Dropout Risk Prediction", icon="🎯"),
        st.Page("pages/student_assessment.py", title="Individual Student Assessment", icon="🧑‍🎓"),
        st.Page("pages/model_comparison.py", title="Machine Learning Models", icon="🤖"),
    ],
    "Insights": [
        st.Page("pages/clustering.py", title="Student Clustering", icon="🧩"),
        st.Page("pages/explainability.py", title="Factors Affecting Performance", icon="🔍"),
    ],
    "Management": [
        st.Page("pages/student_management.py", title="Student Management", icon="🗂️"),
        st.Page("pages/data_management.py", title="Data Management", icon="💾"),
        st.Page("pages/reports.py", title="Reports & Export", icon="📄"),
        st.Page("pages/about.py", title="About Project", icon="ℹ️"),
    ],
}
nav = st.navigation(pages)
ui.threshold_settings_sidebar()
st.sidebar.markdown(
    f"<div class='ep-side-foot'><b>{config.APP_TAGLINE}</b><br/>v{config.APP_VERSION} · Data: UCI ML Repository (CC BY 4.0)<br/>"
    "Predictions are estimates, not decisions.</div>", unsafe_allow_html=True)
nav.run()
