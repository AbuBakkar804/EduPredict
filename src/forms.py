"""
forms.py - the student input form, shared by the Individual Assessment and
Student Management pages so both use identical fields, ranges and labels.

Field choices come from the codes that actually occur in the UCI data, so a
user can never enter a code the model has not seen.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import codebook as cb
from src.database import CURRICULAR_FIELDS, STUDENT_FIELDS

YES_NO_FIELDS = {"scholarship_holder": "Scholarship holder", "tuition_fees_up_to_date": "Tuition fees up to date",
                 "debtor": "Debtor (owes money to the institution)", "displaced": "Displaced (studies away from home)",
                 "educational_special_needs": "Educational special needs", "international": "International student"}


def typical_student(df: pd.DataFrame) -> dict:
    """Most frequent value for coded fields, median for numeric ones."""
    out = {}
    for f in STUDENT_FIELDS:
        s = df[f]
        if f in cb.CODE_MAPS or f in ("application_order",) or (f in CURRICULAR_FIELDS and "grade" not in f):
            out[f] = int(s.mode().iloc[0]) if f in cb.CODE_MAPS else int(round(s.median()))
        else:
            out[f] = float(round(s.median(), 2))
    return out


def _code_select(container, field, label, df, default, key):
    codes = sorted(int(c) for c in df[field].unique())
    default = int(default) if default is not None and int(default) in codes else codes[0]
    return container.selectbox(label, codes, index=codes.index(default),
                               format_func=lambda c: f"{cb.decode(field, c)}" + ("" if field in ("gender",) else f"  [{c}]"),
                               key=key)


def student_form_fields(df: pd.DataFrame, defaults: dict, include_curricular: bool = True, key: str = "f") -> dict:
    """Render the fields (call inside st.form). Returns the entered values keyed by STUDENT_FIELDS."""
    v = {}
    d = defaults

    st.markdown("##### 🎓 Enrolment & background")
    c1, c2, c3 = st.columns(3)
    v["course"] = _code_select(c1, "course", "Course", df, d["course"], f"{key}_course")
    v["application_mode"] = _code_select(c2, "application_mode", "Application mode", df, d["application_mode"],
                                         f"{key}_appmode")
    v["application_order"] = c3.number_input("Application order (0 = first choice … 9)", 0, 9,
                                             int(d["application_order"]), key=f"{key}_apporder")
    v["previous_qualification"] = _code_select(c1, "previous_qualification", "Previous qualification", df,
                                               d["previous_qualification"], f"{key}_prevq")
    v["previous_qualification_grade"] = c2.number_input("Previous qualification grade (0–200)", 0.0, 200.0,
                                                        float(d["previous_qualification_grade"]), 0.5,
                                                        key=f"{key}_prevqg")
    v["admission_grade"] = c3.number_input("Admission grade (0–200)", 0.0, 200.0, float(d["admission_grade"]), 0.5,
                                           key=f"{key}_adm")
    v["age_at_enrollment"] = c1.number_input("Age at enrolment", 15, 80, int(d["age_at_enrollment"]), key=f"{key}_age")
    v["gender"] = _code_select(c2, "gender", "Gender", df, d["gender"], f"{key}_gender")
    v["marital_status"] = _code_select(c3, "marital_status", "Marital status", df, d["marital_status"],
                                       f"{key}_marital")
    v["nationality"] = _code_select(c1, "nationality", "Nationality", df, d["nationality"], f"{key}_nat")
    v["daytime_attendance"] = c2.selectbox("Attendance schedule", [1, 0], index=[1, 0].index(int(d["daytime_attendance"])),
                                           format_func=lambda x: cb.ATTENDANCE[x], key=f"{key}_day")

    st.markdown("##### 💶 Financial & personal situation")
    c1, c2, c3 = st.columns(3)
    for i, (f, lbl) in enumerate(YES_NO_FIELDS.items()):
        col = (c1, c2, c3)[i % 3]
        v[f] = col.selectbox(lbl, [0, 1], index=int(d[f]), format_func=lambda x: cb.YES_NO[x], key=f"{key}_{f}")

    with st.expander("👪 Family background (parents' qualification and occupation)"):
        c1, c2 = st.columns(2)
        v["mother_qualification"] = _code_select(c1, "mother_qualification", "Mother's qualification", df,
                                                 d["mother_qualification"], f"{key}_mq")
        v["father_qualification"] = _code_select(c2, "father_qualification", "Father's qualification", df,
                                                 d["father_qualification"], f"{key}_fq")
        v["mother_occupation"] = _code_select(c1, "mother_occupation", "Mother's occupation", df,
                                              d["mother_occupation"], f"{key}_mo")
        v["father_occupation"] = _code_select(c2, "father_occupation", "Father's occupation", df,
                                              d["father_occupation"], f"{key}_fo")

    with st.expander("🌍 Economic context at enrolment (Portugal, from the dataset)"):
        st.caption("National indicators for the student's enrolment year. Leave the defaults if unknown.")
        c1, c2, c3 = st.columns(3)
        v["unemployment_rate"] = c1.number_input("Unemployment rate (%)", 0.0, 50.0, float(d["unemployment_rate"]),
                                                 0.1, key=f"{key}_unemp")
        v["inflation_rate"] = c2.number_input("Inflation rate (%)", -10.0, 30.0, float(d["inflation_rate"]), 0.1,
                                              key=f"{key}_infl")
        v["gdp"] = c3.number_input("GDP growth (%)", -20.0, 20.0, float(d["gdp"]), 0.01, key=f"{key}_gdp")

    if include_curricular:
        st.markdown("##### 📚 First-year curricular units")
        st.caption("Grade = average grade (0–20) of the APPROVED units; enter 0 when no unit was approved.")
        for s, name in ((1, "1st semester"), (2, "2nd semester")):
            cols = st.columns(6)
            items = [("enrolled", "Enrolled"), ("evaluations", "Evaluations"), ("approved", "Approved"),
                     ("credited", "Credited"), ("without_evaluations", "Without evaluations")]
            for col, (k, lbl) in zip(cols, items):
                f = f"cu{s}_{k}"
                val = d.get(f)
                v[f] = col.number_input(f"{name}: {lbl}", 0, 60, int(val) if val is not None and val == val else 0,
                                        key=f"{key}_{f}")
            f = f"cu{s}_grade"
            val = d.get(f)
            v[f] = cols[5].number_input(f"{name}: Grade", 0.0, 20.0,
                                        float(val) if val is not None and val == val else 0.0, 0.1, key=f"{key}_{f}")
    else:
        for f in CURRICULAR_FIELDS:
            v[f] = None
    return v
