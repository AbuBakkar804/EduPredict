"""Student Management - SQLite CRUD for demonstration student records and their assessments."""
import pandas as pd
import streamlit as st

import config
from src import database, forms, report_generator as rg, ui
from src.codebook import decode
from src.feature_engineering import FEATURE_SETS

ui.page_header("Student Management", "Add, view, search, update and delete student records stored in SQLite",
               "Demonstration records")
ui.insight("Records here are <b>user-created demonstration records</b> (labelled <code>user_demo</code>), kept separate "
           "from the 4,424 UCI dataset rows, which are never written to the database. Only academic and enrolment "
           "fields are stored – <b>no names, contact details or ID numbers</b>. Use the optional reference for an "
           "internal code.")
dataset, _ = ui.require_data()

tab_view, tab_add, tab_edit, tab_del, tab_hist = st.tabs(["📋 View & search", "➕ Add student", "✏️ Update student",
                                                          "🗑️ Delete student", "🕘 Assessment history"])

with tab_view:
    c1, c2 = st.columns([2, 1.3])
    q = c1.text_input("Search by student ID, reference or notes", key="sm_search")
    risk = c2.multiselect("Filter by latest risk category", ui.RISK_ORDER + ["Not assessed"], key="sm_risk")
    students = database.list_students(q)
    if risk:
        lr = students["latest_risk"].fillna("Not assessed")
        students = students[lr.isin(risk)]
    ui.kpi_cards([
        {"label": "Students shown", "value": f"{len(students):,}", "accent": config.NAVY},
        {"label": "◆ High risk", "value": f"{int((students['latest_risk'] == 'High').sum())}",
         "accent": config.RISK_COLORS["High"]},
        {"label": "▲ Medium risk", "value": f"{int((students['latest_risk'] == 'Medium').sum())}",
         "accent": config.RISK_COLORS["Medium"]},
        {"label": "● Low risk", "value": f"{int((students['latest_risk'] == 'Low').sum())}",
         "accent": config.RISK_COLORS["Low"]},
        {"label": "Not assessed", "value": f"{int(students['latest_risk'].isna().sum())}", "accent": "#9AA4B2"},
    ])
    if students.empty:
        st.info("No students match. Add one in the **Add student** tab or save an assessment with "
                "'create a new student record' ticked.")
    else:
        show = students[["student_id", "reference", "record_source", "course", "age_at_enrollment", "gender",
                         "admission_grade", "latest_status", "latest_p_dropout", "latest_risk", "latest_assessed_at",
                         "created_at", "updated_at"]].copy()
        show["course"] = show["course"].map(lambda v: decode("course", v))
        show["gender"] = show["gender"].map(lambda v: decode("gender", v))
        st.dataframe(show, hide_index=True, width="stretch",
                     column_config={"latest_p_dropout": st.column_config.ProgressColumn(
                         "Latest P(dropout)", min_value=0, max_value=1, format="%.2f")})
        st.download_button("⬇️ Export students (CSV)", rg.to_csv_bytes(students), "edupredict_students.csv", "text/csv")

with tab_add:
    stage = st.radio("Student stage", ["full", "early"], horizontal=True, key="sm_add_stage",
                     format_func=lambda k: "After first year (with results)" if k == "full" else
                     "At enrolment (no results yet)")
    with st.form("add_student", clear_on_submit=False):
        ref = st.text_input("Reference (optional, no personal data – e.g. 'Group B #12')", max_chars=60)
        notes = st.text_area("Notes (optional)", max_chars=500, height=70)
        vals = forms.student_form_fields(dataset, forms.typical_student(dataset), include_curricular=(stage == "full"),
                                         key=f"add_{stage}")
        ok = st.form_submit_button("Add student", type="primary")
    if ok:
        try:
            sid = database.add_student(vals, ref, notes, require_curricular=(stage == "full"))
            st.success(f"✅ Student added with ID **{sid}**. Assess them on the *Individual Student Assessment* page.")
        except database.ValidationError as exc:
            st.error("Not saved – please fix:\n\n" + "\n".join(f"- {e}" for e in str(exc).splitlines()))
        except Exception as exc:
            st.error(f"Database error: {exc}")

with tab_edit:
    students_all = database.list_students()
    if students_all.empty:
        st.info("No students to update yet.")
    else:
        sid = st.selectbox("Student", students_all["student_id"], key="sm_edit_id")
        rec = database.get_student(sid)
        has_cu = rec.get("cu1_enrolled") is not None
        include = st.checkbox("Include first-year results", value=has_cu, key=f"sm_edit_cu_{sid}")
        with st.form(f"edit_{sid}"):
            ref = st.text_input("Reference", rec.get("reference") or "", max_chars=60)
            notes = st.text_area("Notes", rec.get("notes") or "", max_chars=500, height=70)
            vals = forms.student_form_fields(dataset, rec, include_curricular=include, key=f"edit_{sid}_{include}")
            ok = st.form_submit_button("Save changes", type="primary")
        if ok:
            try:
                database.update_student(sid, vals, ref, notes, require_curricular=include)
                st.success(f"✅ {sid} updated.")
            except database.ValidationError as exc:
                st.error("Not saved – please fix:\n\n" + "\n".join(f"- {e}" for e in str(exc).splitlines()))
            except Exception as exc:
                st.error(f"Database error: {exc}")
        st.caption(f"Created {rec['created_at']} · last updated {rec['updated_at']}")

with tab_del:
    students_all = database.list_students()
    if students_all.empty:
        st.info("No students to delete.")
    else:
        sid = st.selectbox("Student to delete", students_all["student_id"], key="sm_del_id")
        n_ass = len(database.list_assessments(student_id=sid))
        st.warning(f"Deleting **{sid}** also deletes its {n_ass} saved assessment(s). This cannot be undone.")
        confirm = st.checkbox(f"Yes, permanently delete {sid}", key=f"sm_del_confirm_{sid}")
        if st.button("Delete student", disabled=not confirm, type="primary"):
            if database.delete_student(sid):
                st.success(f"{sid} deleted.")
                st.rerun()
            else:
                st.error("Student not found.")

with tab_hist:
    c1, c2 = st.columns(2)
    f_risk = c1.multiselect("Risk category", ui.RISK_ORDER, key="hist_risk")
    ids = ["All"] + database.list_students()["student_id"].tolist()
    f_sid = c2.selectbox("Student", ids, key="hist_sid")
    hist = database.list_assessments(student_id=None if f_sid == "All" else f_sid, risk=f_risk or None)
    if hist.empty:
        st.info("No saved assessments match.")
    else:
        st.dataframe(hist[["assessment_id", "student_id", "created_at", "model_kind", "model_algorithm",
                           "predicted_status", "p_dropout", "p_enrolled", "p_graduate", "risk_category"]],
                     hide_index=True, width="stretch")
        aid = st.selectbox("Open assessment", hist["assessment_id"], key="hist_open")
        a = database.get_assessment(int(aid))
        st.markdown(f"**#{aid}** · {a['created_at']} · {a['model_algorithm']} · predicted **{a['predicted_status']}** · "
                    f"P(dropout) **{a['p_dropout']:.1%}** · {ui.risk_badge(a['risk_category'])}", unsafe_allow_html=True)
        for tip in a["interventions"] or []:
            st.markdown(f"- {tip}")
        pdf_input = {**a, "probabilities": {"Dropout": a["p_dropout"], "Enrolled": a["p_enrolled"],
                                            "Graduate": a["p_graduate"]},
                     "model_title": FEATURE_SETS.get(a["model_kind"], {}).get("title", a["model_kind"]),
                     "explain_method": "Factors as computed at the time of the assessment."}
        c1, c2 = st.columns(2)
        c1.download_button("📄 Download PDF report", rg.assessment_pdf(pdf_input), f"assessment_{aid}.pdf",
                           "application/pdf", type="primary")
        if c2.button("Delete this assessment", key=f"del_a_{aid}"):
            database.delete_assessment(int(aid))
            st.rerun()
