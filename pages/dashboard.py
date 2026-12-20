"""Overview Dashboard - KPIs and interactive charts that all follow the filters."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from src import ui
from src.codebook import COURSES, QUALIFICATIONS, decode

ui.page_header("Overview Dashboard", "Institution-wide view of enrolment outcomes and academic performance",
               "Live · filter-driven")
df, source, is_uci = ui.get_dropout_data()
ui.source_banner(source, is_uci)

# ---------------------------------------------------------------- filters
view = df.copy()
view["gender_label"] = view["gender"].map({0: "Female", 1: "Male"})
view["course_label"] = view["course"].map(lambda c: decode("course", c))
view["scholarship_label"] = view["scholarship_holder"].map({0: "No scholarship", 1: "Scholarship holder"})

with st.container(border=True):
    st.markdown("**Filters** · leave a filter empty to include everyone")
    c1, c2, c3, c4, c5 = st.columns([1, 2, 1, 1.2, 1.3])
    f_gender = c1.multiselect("Gender", ["Female", "Male"])
    f_course = c2.multiselect("Course", sorted(view["course_label"].unique()))
    f_age = c3.multiselect("Age group", [a for a in ["17-19", "20-22", "23-26", "27-35", "36+"]
                                         if a in set(view["age_group"])])
    f_status = c4.multiselect("Academic status", ui.STATUS_ORDER)
    f_schol = c5.multiselect("Scholarship status", ["Scholarship holder", "No scholarship"])

mask = pd.Series(True, index=view.index)
for col, chosen in (("gender_label", f_gender), ("course_label", f_course), ("age_group", f_age),
                    ("target", f_status), ("scholarship_label", f_schol)):
    if chosen:
        mask &= view[col].isin(chosen)
view = view[mask]

if view.empty:
    st.warning("No students match the selected filters. Remove a filter to see results.")
    st.stop()

scores = ui.risk_scores(df, is_uci)
n = len(view)
graduates = int((view["target"] == "Graduate").sum())
dropouts = int((view["target"] == "Dropout").sum())
enrolled = view[view["target"] == "Enrolled"]
graded = view.loc[view["avg_grade"] > 0, "avg_grade"]

if scores is not None:
    s_view = scores.loc[view.index]
    at_risk = int(s_view.loc[enrolled.index, "risk_category"].isin(["Medium", "High"]).sum())
    at_risk_note = f"of {len(enrolled):,} still enrolled · medium/high risk"
else:
    at_risk, at_risk_note = "–", "train the models to enable"

ui.kpi_cards([
    {"label": "Total Students", "value": f"{n:,}", "note": "records in current view", "accent": config.NAVY},
    {"label": "Graduated", "value": f"{graduates:,}", "note": f"{100 * graduates / n:.1f}% of view",
     "accent": config.STATUS_COLORS["Graduate"]},
    {"label": "Students at Risk", "value": f"{at_risk:,}" if isinstance(at_risk, int) else at_risk,
     "note": at_risk_note, "accent": config.RISK_COLORS["High"]},
    {"label": "Dropout Cases", "value": f"{dropouts:,}", "note": f"{100 * dropouts / n:.1f}% of view",
     "accent": config.STATUS_COLORS["Dropout"]},
    {"label": "Avg Academic Performance", "value": f"{graded.mean():.2f}" if len(graded) else "–",
     "note": "mean semester grade (0–20)*", "accent": config.BLUE},
    {"label": "Graduation Rate", "value": f"{100 * graduates / n:.1f}%",
     "note": "graduates / all students in view", "accent": config.STATUS_COLORS["Graduate"]},
])
st.caption("*Average of the 1st and 2nd semester grades, over students with at least one graded semester "
           f"({len(graded):,} of {n:,}). 'Students at risk' uses out-of-fold model estimates, so no student is "
           "scored by a model that saw them during training.")

# ---------------------------------------------------------------- charts
colors = config.STATUS_COLORS
c1, c2 = st.columns(2)
with c1:
    counts = view["target"].value_counts().reindex(ui.STATUS_ORDER).dropna()
    fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=0.6, sort=False,
                           marker=dict(colors=[colors[s] for s in counts.index], line=dict(color="white", width=2)),
                           textinfo="label+percent", hovertemplate="%{label}: %{value:,} students<extra></extra>"))
    fig.update_layout(title="Student distribution by academic status", showlegend=False)
    ui.show(fig)
with c2:
    by_course = (view.groupby("course_label")["target"].value_counts(normalize=True).mul(100)
                 .rename("pct").reset_index())
    order = (by_course[by_course["target"] == "Dropout"].sort_values("pct")["course_label"].tolist())
    fig = px.bar(by_course, y="course_label", x="pct", color="target", orientation="h",
                 category_orders={"target": ui.STATUS_ORDER, "course_label": order},
                 color_discrete_map=colors, labels={"pct": "% of course students", "course_label": ""},
                 title="Dropout vs graduation by course (sorted by dropout share)")
    fig.update_traces(hovertemplate="%{y}<br>%{x:.1f}%<extra></extra>")
    ui.show(fig, 380)

c1, c2 = st.columns(2)
with c1:
    fig = px.histogram(view[view["avg_grade"] > 0], x="avg_grade", color="target", nbins=40, barmode="overlay",
                       opacity=0.7, category_orders={"target": ui.STATUS_ORDER}, color_discrete_map=colors,
                       labels={"avg_grade": "Average semester grade (0–20)", "count": "Students"},
                       title="Academic performance distribution")
    fig.update_yaxes(title="Students")
    ui.show(fig)
with c2:
    g = view.groupby("gender_label")["target"].value_counts().rename("students").reset_index()
    g["pct"] = 100 * g["students"] / g.groupby("gender_label")["students"].transform("sum")
    fig = px.bar(g, x="gender_label", y="students", color="target", barmode="group", text=g["pct"].round(1).astype(str) + "%",
                 category_orders={"target": ui.STATUS_ORDER}, color_discrete_map=colors,
                 labels={"gender_label": "", "students": "Students"}, title="Gender distribution by status")
    fig.update_traces(textposition="outside", cliponaxis=False)
    ui.show(fig)

c1, c2 = st.columns(2)
with c1:
    perf = (view[view["avg_grade"] > 0].groupby("course_label")
            .agg(avg_grade=("avg_grade", "mean"), students=("avg_grade", "size")).reset_index()
            .sort_values("avg_grade"))
    fig = px.bar(perf, y="course_label", x="avg_grade", orientation="h", hover_data={"students": True},
                 labels={"avg_grade": "Mean semester grade (0–20)", "course_label": ""},
                 title="Course-wise academic performance", color_discrete_sequence=[config.BLUE])
    fig.update_xaxes(range=[max(0, perf["avg_grade"].min() - 1.5), perf["avg_grade"].max() + 0.5] if len(perf) else None)
    ui.show(fig, 420)
with c2:
    fig = px.histogram(view, x="age_at_enrollment", color="target", nbins=45, barmode="stack",
                       category_orders={"target": ui.STATUS_ORDER}, color_discrete_map=colors,
                       labels={"age_at_enrollment": "Age at enrolment"}, title="Age distribution by status")
    fig.update_yaxes(title="Students")
    ui.show(fig, 420)

c1, c2 = st.columns(2)
with c1:
    pq = view.groupby("previous_qualification").agg(
        students=("target", "size"), dropout_rate=("target", lambda s: 100 * (s == "Dropout").mean())).reset_index()
    pq = pq[pq["students"] >= 15].sort_values("dropout_rate")
    pq["label"] = pq["previous_qualification"].map(lambda c: QUALIFICATIONS.get(int(c), f"Code {c}"))
    fig = px.bar(pq, y="label", x="dropout_rate", orientation="h", hover_data={"students": True, "label": False},
                 labels={"dropout_rate": "Dropout rate (%)", "label": ""}, color_discrete_sequence=[colors["Dropout"]],
                 title="Previous qualification analysis (groups with ≥15 students)")
    ui.show(fig, 400)
with c2:
    fig = px.box(view[view["avg_grade"] > 0], x="scholarship_label", y="avg_grade", color="target",
                 category_orders={"target": ui.STATUS_ORDER}, color_discrete_map=colors,
                 labels={"scholarship_label": "", "avg_grade": "Average semester grade (0–20)"},
                 title="Scholarship vs academic performance")
    ui.show(fig, 400)

c1, c2 = st.columns(2)
with c1:
    ui.section("Attendance and performance",
               "This dataset records daytime vs evening attendance (a timetable choice), not class-attendance rates.")
    view["schedule"] = view["daytime_attendance"].map({1: "Daytime", 0: "Evening"})
    sch = view.groupby("schedule").agg(students=("target", "size"),
                                       dropout_rate=("target", lambda s: 100 * (s == "Dropout").mean()),
                                       avg_grade=("avg_grade", lambda s: s[s > 0].mean())).reset_index()
    fig = px.bar(sch, x="schedule", y="dropout_rate", text=sch["dropout_rate"].round(1).astype(str) + "%",
                 hover_data={"students": True, "avg_grade": ":.2f"}, color_discrete_sequence=[colors["Dropout"]],
                 labels={"schedule": "", "dropout_rate": "Dropout rate (%)"}, title="Dropout rate by attendance schedule")
    fig.update_traces(textposition="outside", cliponaxis=False)
    ui.show(fig, 340)
    st.caption("Class-attendance data (absences) exists only in the secondary dataset – see *Student Performance Analysis*.")
with c2:
    cols = ["admission_grade", "previous_qualification_grade", "age_at_enrollment", "scholarship_holder",
            "tuition_fees_up_to_date", "debtor", "cu1_approved", "cu1_grade", "cu2_approved", "cu2_grade",
            "overall_approval_rate"]
    corr_df = view[cols].copy()
    corr_df["is_dropout"] = (view["target"] == "Dropout").astype(int)
    corr = corr_df.corr()
    from src.codebook import label
    names = [label(c) if c != "is_dropout" else "Dropout (1 = yes)" for c in corr.columns]
    short = names
    fig = go.Figure(go.Heatmap(z=corr.values, x=short, y=short, zmin=-1, zmax=1, colorscale=config.DIVERGING,
                               text=np.round(corr.values, 2), texttemplate="%{text}", textfont=dict(size=9),
                               hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>"))
    fig.update_layout(title="Correlation heatmap (Pearson)")
    fig.update_xaxes(tickangle=-40)
    fig.update_yaxes(autorange="reversed")
    ui.show(fig, 470)

# ---------------------------------------------------------------- insights
ui.section("Key observations", "Calculated from the students in the current view")
obs = []
if dropouts and graduates:
    d_grade = view.loc[(view["target"] == "Dropout") & (view["avg_grade"] > 0), "avg_grade"].mean()
    g_grade = view.loc[(view["target"] == "Graduate") & (view["avg_grade"] > 0), "avg_grade"].mean()
    obs.append(f"Graduates average **{g_grade:.2f}** in their first-year semesters vs **{d_grade:.2f}** for students "
               f"who dropped out (graded students only).")
zero = view[view["total_approved"] == 0]
if len(zero) >= 10:
    obs.append(f"**{len(zero):,}** students approved no curricular units in year 1; "
               f"**{100 * (zero['target'] == 'Dropout').mean():.1f}%** of them dropped out.")
fees = view.groupby("tuition_fees_up_to_date")["target"].apply(lambda s: 100 * (s == "Dropout").mean())
if len(fees) == 2:
    obs.append(f"Dropout rate is **{fees.get(0, np.nan):.1f}%** for students with tuition fees in arrears vs "
               f"**{fees.get(1, np.nan):.1f}%** for students who are up to date.")
schol = view.groupby("scholarship_holder")["target"].apply(lambda s: 100 * (s == "Dropout").mean())
if len(schol) == 2:
    obs.append(f"Scholarship holders drop out at **{schol.get(1):.1f}%** vs **{schol.get(0):.1f}%** for non-holders.")
for o in obs:
    st.markdown(f"- {o}")
st.caption("These are associations in historical data, not proof of cause and effect.")
