"""Reports & Export - PDF reports, CSV and Excel exports."""
from datetime import datetime

import pandas as pd
import streamlit as st

import config
from src import database, report_generator as rg, ui
from src import feature_engineering as fe
from src.feature_engineering import FEATURE_SETS

ui.page_header("Reports & Export", "Download presentation-ready PDF reports and data exports", "PDF · CSV · Excel")
stamp = datetime.now().strftime("%Y%m%d")
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

c1, c2 = st.columns(2)
with c1:
    with st.container(border=True):
        st.markdown("#### 🧑‍🎓 Individual assessment report (PDF)")
        st.caption("Project name, student ID, inputs, predicted status, probabilities, risk category, model, "
                   "influential factors, interventions and prediction date.")
        hist = database.list_assessments()
        options = []
        if st.session_state.get("last_assessment"):
            options.append("Latest assessment in this session")
        options += [f"#{r.assessment_id} · {r.student_id or 'ad-hoc'} · {r.created_at} · {r.risk_category}"
                    for r in hist.itertuples()]
        if not options:
            st.info("No assessments yet – create one on the Individual Student Assessment page.")
        else:
            choice = st.selectbox("Assessment", options, key="rep_assess")
            if choice.startswith("Latest"):
                a = st.session_state["last_assessment"]
            else:
                rec = database.get_assessment(int(choice.split(" · ")[0][1:]))
                a = {**rec, "probabilities": {"Dropout": rec["p_dropout"], "Enrolled": rec["p_enrolled"],
                                              "Graduate": rec["p_graduate"]},
                     "model_title": FEATURE_SETS.get(rec["model_kind"], {}).get("title", rec["model_kind"]),
                     "explain_method": "Factors as computed at the time of the assessment."}
            st.download_button("📄 Download assessment PDF", rg.assessment_pdf(a),
                               f"edupredict_assessment_{a.get('student_id') or 'adhoc'}.pdf", "application/pdf",
                               type="primary", width="stretch")

with c2:
    with st.container(border=True):
        st.markdown("#### 🤖 Model comparison report")
        st.caption("All algorithms, both feature sets, CV and test metrics, confusion matrices, tuned parameters "
                   "and the selection criterion.")
        metrics = ui.load_json(config.DROPOUT_METRICS_PATH)
        registry = ui.load_json(config.MODEL_REGISTRY_PATH)
        if not metrics:
            st.info("Train the models first: `python -m src.train_models`")
        else:
            st.download_button("📄 Download PDF", rg.model_comparison_pdf(metrics, registry),
                               f"edupredict_model_comparison_{stamp}.pdf", "application/pdf", type="primary",
                               width="stretch")
            table = rg.model_comparison_table(metrics)
            cc1, cc2 = st.columns(2)
            cc1.download_button("CSV", rg.to_csv_bytes(table), f"model_comparison_{stamp}.csv", "text/csv",
                                width="stretch")
            perf = ui.load_json(config.PERFORMANCE_METRICS_PATH)
            sheets = {"dropout_models": table}
            if perf:
                sheets["grade_models"] = pd.DataFrame([{"feature_set": fs["title"], "model": n,
                                                        "selected": n == fs["selected_model"], **{k: r[k] for k in (
                                                            "cv_rmse", "rmse", "mae", "r2", "pass_fail_accuracy")}}
                                                       for fs in perf["feature_sets"].values()
                                                       for n, r in fs["results"].items()])
            xl = rg.to_excel_bytes(sheets)
            if xl:
                cc2.download_button("Excel", xl, f"model_comparison_{stamp}.xlsx", XLSX, width="stretch")

c1, c2 = st.columns(2)
with c1:
    with st.container(border=True):
        st.markdown("#### 📚 Dataset summary report")
        which = st.radio("Dataset", ["Dropout (UCI #697)", "Student Performance (UCI #320)"], horizontal=True,
                         key="rep_ds")
        if which.startswith("Dropout"):
            df, _ = ui.require_data()
            pdf = rg.dataset_summary_pdf(df, config.DROPOUT_DATASET["name"], "target", config.DROPOUT_DATASET["citation"],
                                         fe.NUMERIC_ENROLMENT + ["cu1_approved", "cu1_grade", "cu2_approved", "cu2_grade",
                                                                 "overall_approval_rate"])
        else:
            df, _ = ui.load_performance_uci()
            pdf = rg.dataset_summary_pdf(df, config.PERFORMANCE_DATASET["name"], "pass_fail",
                                         config.PERFORMANCE_DATASET["citation"], fe.PERF_NUMERIC + ["G1", "G2", "G3"])
        st.download_button("📄 Download PDF", pdf, f"dataset_summary_{stamp}.pdf", "application/pdf", type="primary",
                           width="stretch")
        cc1, cc2 = st.columns(2)
        cc1.download_button("Summary CSV", rg.to_csv_bytes(df.describe(include="all").T.reset_index()),
                            f"dataset_summary_{stamp}.csv", "text/csv", width="stretch")
        xl = rg.to_excel_bytes({"data": df, "summary": df.describe().T.reset_index()})
        if xl:
            cc2.download_button("Data + summary (Excel)", xl, f"dataset_{stamp}.xlsx", XLSX, width="stretch")

with c2:
    with st.container(border=True):
        st.markdown("#### 🎯 Cohort risk list & student records")
        df, _ = ui.require_data()
        scores = ui.risk_scores(df, True)
        if scores is None:
            st.info("Train the models to enable the risk list.")
        else:
            out = pd.concat([df[["course", "age_at_enrollment", "gender", "admission_grade", "target"]],
                             scores[["p_dropout", "p_enrolled", "p_graduate", "predicted_status", "risk_category"]]],
                            axis=1)
            st.download_button("⬇️ Dataset risk list (CSV, out-of-fold estimates)", rg.to_csv_bytes(out),
                               f"risk_list_{stamp}.csv", "text/csv", type="primary", width="stretch")
        students = database.list_students()
        hist = database.list_assessments()
        st.caption(f"Database: {len(students)} students, {len(hist)} assessments")
        cc1, cc2 = st.columns(2)
        cc1.download_button("Students (CSV)", rg.to_csv_bytes(students), "students.csv", "text/csv",
                            disabled=students.empty, width="stretch")
        xl = rg.to_excel_bytes({"students": students, "assessments": hist})
        if xl:
            cc2.download_button("Students + assessments (Excel)", xl, "students_assessments.xlsx", XLSX,
                                disabled=students.empty and hist.empty, width="stretch")
