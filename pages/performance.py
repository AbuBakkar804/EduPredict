"""Student Performance Analysis - grades, groups, semesters, unusual patterns and a grade predictor."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from src import feature_engineering as fe
from src import prediction, preprocessing as pp, ui
from src.codebook import PERFORMANCE_LABELS, decode, label

ui.page_header("Student Performance Analysis",
               "Grades, group comparisons, semester trends and unusual patterns – computed from the real records",
               "Two separate datasets")

tab_sec, tab_he, tab_pred = st.tabs(["🏫 Secondary school grades (UCI #320)",
                                     "🎓 Higher-education semesters (UCI #697)",
                                     "🔮 Final-grade predictor"])

# =====================================================================
# Secondary school dataset
# =====================================================================
with tab_sec:
    try:
        perf, _ = ui.load_performance_uci()
    except Exception as exc:
        st.error(f"Student Performance dataset unavailable: {exc}")
        st.stop()
    ui.insight("Portuguese secondary schools (2005–06), Mathematics and Portuguese classes. Grades are on a 0–20 scale "
               "(G1 = 1st period, G2 = 2nd period, G3 = final). Pass mark is 10. Rows are student–subject records; "
               "some students appear in both subjects.")
    subj = st.radio("Subject", ["Both", "Mathematics", "Portuguese"], horizontal=True, key="perf_subject")
    p = perf if subj == "Both" else perf[perf["subject"] == subj]

    ui.kpi_cards([
        {"label": "Records", "value": f"{len(p):,}", "note": subj.lower() if subj != "Both" else "both subjects",
         "accent": config.NAVY},
        {"label": "Average final grade", "value": f"{p['G3'].mean():.2f}", "note": f"median {p['G3'].median():.0f} / 20"},
        {"label": "Pass rate", "value": f"{100 * (p['G3'] >= 10).mean():.1f}%", "note": "final grade ≥ 10",
         "accent": config.STATUS_COLORS["Graduate"]},
        {"label": "High performers", "value": f"{int((p['G3'] >= 16).sum()):,}", "note": "final grade ≥ 16",
         "accent": config.STATUS_COLORS["Enrolled"]},
        {"label": "Low performers", "value": f"{int((p['G3'] < 10).sum()):,}", "note": "final grade < 10",
         "accent": config.STATUS_COLORS["Dropout"]},
        {"label": "Avg absences", "value": f"{p['absences'].mean():.1f}", "note": "school absences per record",
         "accent": config.BLUE},
    ])

    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(p, x="G3", color="subject" if subj == "Both" else None, nbins=21, barmode="overlay",
                           opacity=0.75, labels={"G3": "Final grade G3 (0–20)"}, title="Final grade distribution")
        fig.add_vline(x=9.5, line_dash="dash", line_color=config.TEXT_MUTED, annotation_text="pass mark",
                      annotation_position="top right")
        fig.update_yaxes(title="Records")
        ui.show(fig)
    with c2:
        prog = p.melt(id_vars=["subject"], value_vars=["G1", "G2", "G3"], var_name="period", value_name="grade")
        prog = prog.groupby(["subject", "period"])["grade"].mean().reset_index()
        fig = px.line(prog, x="period", y="grade", color="subject", markers=True,
                      labels={"grade": "Mean grade", "period": "Grading period"},
                      title="Performance across grading periods (G1 → G2 → G3)")
        fig.update_traces(line_width=2, marker_size=9)
        ui.show(fig)

    ui.section("Compare academic performance between groups")
    group_options = ["studytime", "failures", "higher", "internet", "schoolsup", "famsup", "paid", "address",
                     "sex", "school", "Medu", "Fedu", "Mjob", "romantic", "goout", "Walc", "activities"]
    g = st.selectbox("Group students by", group_options, format_func=lambda c: PERFORMANCE_LABELS.get(c, c))
    c1, c2 = st.columns([1.3, 1])
    with c1:
        fig = px.box(p, x=g, y="G3", points="outliers", labels={g: PERFORMANCE_LABELS.get(g, g), "G3": "Final grade"},
                     title=f"Final grade by {PERFORMANCE_LABELS.get(g, g).lower()}",
                     category_orders={g: sorted(p[g].unique())}, color_discrete_sequence=[config.BLUE])
        ui.show(fig)
    with c2:
        stats = p.groupby(g)["G3"].agg(records="size", mean="mean", median="median", std="std").reset_index()
        stats["pass_rate_%"] = p.groupby(g)["G3"].apply(lambda s: 100 * (s >= 10).mean()).values
        st.dataframe(stats.round(2), hide_index=True, width="stretch")
        best, worst = stats.loc[stats["mean"].idxmax()], stats.loc[stats["mean"].idxmin()]
        ui.insight(f"Highest mean final grade: <b>{g} = {best[g]}</b> ({best['mean']:.2f}, n={int(best['records'])}). "
                   f"Lowest: <b>{g} = {worst[g]}</b> ({worst['mean']:.2f}, n={int(worst['records'])}). "
                   f"Difference: {best['mean'] - worst['mean']:.2f} grade points.")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.scatter(p, x="absences", y="G3", color="subject" if subj == "Both" else None, opacity=0.6,
                         labels={"absences": "School absences", "G3": "Final grade"},
                         title="Attendance (absences) and performance")
        fig.update_traces(marker_size=8)
        ui.show(fig)
        r = p[["absences", "G3"]].corr().iloc[0, 1]
        st.caption(f"Pearson correlation between absences and final grade: r = {r:.2f}.")
    with c2:
        fig = px.scatter(p, x="G2", y="G3", color="subject" if subj == "Both" else None, opacity=0.6,
                         labels={"G2": "2nd period grade", "G3": "Final grade"}, title="2nd period vs final grade")
        fig.update_traces(marker_size=8)
        ui.show(fig)

    num_cols = fe.PERF_NUMERIC + ["G1", "G2", "G3"]
    corr = p[num_cols].corr()
    fig = go.Figure(go.Heatmap(z=corr.values, x=num_cols, y=num_cols, zmin=-1, zmax=1, colorscale=config.DIVERGING,
                               text=np.round(corr.values, 2), texttemplate="%{text}", textfont=dict(size=9),
                               hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>"))
    fig.update_layout(title="Correlation matrix – numeric features and grades")
    fig.update_yaxes(autorange="reversed")
    ui.show(fig, 520)

    ui.section("Unusual performance patterns")
    zero_final = p[(p["G3"] == 0) & (p["G2"] > 0)]
    change = p["G3"] - p["G2"]
    z = (change - change.mean()) / change.std()
    jumps = p[(z.abs() > 3) & ~p.index.isin(zero_final.index)]
    ui.insight(f"<b>{len(zero_final)}</b> records have a final grade of 0 despite a positive 2nd-period grade – "
               f"most likely students who did not sit the final exam rather than genuine 0 scores. "
               f"<b>{len(jumps)}</b> further records change by more than 3 standard deviations between G2 and G3.", "warn")
    cols_show = ["subject", "school", "sex", "age", "studytime", "failures", "absences", "G1", "G2", "G3"]
    c1, c2 = st.columns(2)
    c1.markdown("**Top 10 performers**")
    c1.dataframe(p.sort_values(["G3", "G2"], ascending=False)[cols_show].head(10), hide_index=True, width="stretch")
    c2.markdown("**Final grade 0 after a positive G2**")
    c2.dataframe(zero_final[cols_show].head(50), hide_index=True, width="stretch")

    ui.section("Written insights")
    fail = p.groupby(p["failures"].clip(upper=2))["G3"].mean()
    hi = p.groupby("higher")["G3"].mean()
    st.markdown(
        f"- Students with **no past class failures** average **{fail.get(0, np.nan):.2f}**, compared with "
        f"**{fail.get(2, np.nan):.2f}** for those with two or more.\n"
        f"- Students who want higher education average **{hi.get('yes', np.nan):.2f}** vs **{hi.get('no', np.nan):.2f}** for those who do not.\n"
        f"- G2 and G3 correlate at **r = {p[['G2', 'G3']].corr().iloc[0, 1]:.2f}**: earlier grades are by far the strongest "
        f"signal of the final grade.\n"
        f"- Absences correlate with the final grade at only **r = {p[['absences', 'G3']].corr().iloc[0, 1]:.2f}** in this data.")

# =====================================================================
# Higher-education dataset - semesters
# =====================================================================
with tab_he:
    df, source, is_uci = ui.get_dropout_data()
    ui.source_banner(source, is_uci)
    ui.insight("First-year results at a Portuguese polytechnic: curricular units enrolled, evaluated and approved, and the "
               "average grade (0–20) of approved units, for the 1st and 2nd semesters.")
    sem = pd.DataFrame({
        "Semester": ["1st"] * len(df) + ["2nd"] * len(df),
        "grade": np.r_[df["cu1_grade"], df["cu2_grade"]],
        "approval_rate": np.r_[df["cu1_approval_rate"], df["cu2_approval_rate"]],
        "status": np.r_[df["target"], df["target"]],
        "enrolled": np.r_[df["cu1_enrolled"], df["cu2_enrolled"]],
    })
    sem = sem[sem["enrolled"] > 0]
    c1, c2 = st.columns(2)
    with c1:
        s = sem[sem["grade"] > 0].groupby(["Semester", "status"])["grade"].mean().reset_index()
        fig = px.bar(s, x="Semester", y="grade", color="status", barmode="group", color_discrete_map=config.STATUS_COLORS,
                     category_orders={"status": ui.STATUS_ORDER}, text=s["grade"].round(2),
                     labels={"grade": "Mean grade of graded students"}, title="Mean semester grade by status")
        fig.update_traces(textposition="outside", cliponaxis=False)
        ui.show(fig)
    with c2:
        s = sem.groupby(["Semester", "status"])["approval_rate"].mean().mul(100).reset_index()
        fig = px.bar(s, x="Semester", y="approval_rate", color="status", barmode="group",
                     color_discrete_map=config.STATUS_COLORS, category_orders={"status": ui.STATUS_ORDER},
                     text=s["approval_rate"].round(1).astype(str) + "%",
                     labels={"approval_rate": "Units approved / enrolled (%)"}, title="Approval rate by semester and status")
        fig.update_traces(textposition="outside", cliponaxis=False)
        ui.show(fig)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(sem[sem["grade"] > 0], x="status", y="grade", color="Semester",
                     category_orders={"status": ui.STATUS_ORDER}, labels={"grade": "Semester grade", "status": ""},
                     title="Semester grade spread (graded students)")
        ui.show(fig)
    with c2:
        sample = df[(df["cu1_grade"] > 0) | (df["cu2_grade"] > 0)]
        fig = px.scatter(sample, x="cu1_grade", y="cu2_grade", color="target", opacity=0.55,
                         color_discrete_map=config.STATUS_COLORS, category_orders={"target": ui.STATUS_ORDER},
                         labels={"cu1_grade": "1st semester grade", "cu2_grade": "2nd semester grade"},
                         title="1st vs 2nd semester grade")
        fig.update_traces(marker_size=7)
        ui.show(fig)

    ui.section("Unusual patterns and outliers")
    collapse = df[(df["cu1_approval_rate"] >= 0.8) & (df["cu2_enrolled"] > 0) & (df["cu2_approved"] == 0)]
    drop_big = df[(df["cu1_grade"] > 0) & (df["cu2_grade"] > 0) & (df["grade_trend"] <= -4)]
    no_eval = df[(df["cu1_enrolled"] > 0) & (df["cu1_evaluations"] == 0)]
    ui.insight(f"<b>{len(collapse)}</b> students approved ≥80% of 1st-semester units but none in the 2nd semester "
               f"({100 * (collapse['target'] == 'Dropout').mean() if len(collapse) else 0:.0f}% of them dropped out). "
               f"<b>{len(drop_big)}</b> graded students fell by 4+ grade points between semesters. "
               f"<b>{len(no_eval)}</b> students enrolled in 1st-semester units but attended no evaluations.", "warn")
    out = pp.detect_outliers_iqr(df, ["admission_grade", "previous_qualification_grade", "age_at_enrollment",
                                      "cu1_grade", "cu2_grade", "cu1_enrolled", "cu2_enrolled"])
    out["feature"] = out["feature"].map(label)
    st.dataframe(out.round(2), hide_index=True, width="stretch")
    st.caption("IQR rule (1.5 × IQR). Outliers are kept in the data: they are real students (e.g. mature students, "
               "students with no graded units) and carry important information for dropout prediction.")

    c1, c2 = st.columns(2)
    cols = ["course", "age_at_enrollment", "admission_grade", "cu1_grade", "cu2_grade", "overall_approval_rate", "target"]
    show = df[cols].copy()
    show["course"] = show["course"].map(lambda v: decode("course", v))
    c1.markdown("**Highest average semester grades**")
    c1.dataframe(show.loc[df.sort_values("avg_grade", ascending=False).index[:10]], hide_index=True, width="stretch")
    c2.markdown("**Lowest approval rates (students with enrolled units)**")
    c2.dataframe(show.loc[df[df["total_enrolled"] > 0].sort_values(["overall_approval_rate", "avg_grade"]).index[:10]],
                 hide_index=True, width="stretch")
    st.caption("Dataset records have no student identity; rows are anonymous.")

# =====================================================================
# Grade predictor (secondary dataset models)
# =====================================================================
with tab_pred:
    b_with = ui.get_bundle("grades_with_prior")
    b_without = ui.get_bundle("grades_no_prior")
    if b_with is None or b_without is None:
        st.error("Grade models not trained yet. Run `python -m src.train_models`.")
        st.stop()
    ui.insight(f"Predicts the final grade G3 with two models trained on UCI #320: "
               f"<b>{b_with['algorithm']}</b> using period grades (test RMSE {b_with['test_metrics']['rmse']:.2f}) and "
               f"<b>{b_without['algorithm']}</b> without them (test RMSE {b_without['test_metrics']['rmse']:.2f}). "
               "The second is useful before any grades exist, but is much less accurate.")
    ref = b_with["train_reference"]
    with st.form("grade_form"):
        c1, c2, c3, c4 = st.columns(4)
        vals = {}
        cats = [c for c in fe.PERF_CATEGORICAL]
        for i, c in enumerate(cats):
            opts = sorted(ref[c].dropna().unique().tolist())
            default = ref[c].mode().iloc[0]
            vals[c] = [c1, c2, c3, c4][i % 4].selectbox(PERFORMANCE_LABELS.get(c, c), opts, index=opts.index(default),
                                                         key=f"g_{c}")
        nums = fe.PERF_NUMERIC + ["G1", "G2"]
        for i, c in enumerate(nums):
            lo, hi = int(ref[c].min()), int(ref[c].max())
            if c in ("G1", "G2"):
                lo, hi = 0, 20
            vals[c] = [c1, c2, c3, c4][i % 4].number_input(PERFORMANCE_LABELS.get(c, c), min_value=lo, max_value=hi,
                                                            value=int(ref[c].median()), step=1, key=f"g_{c}")
        submitted = st.form_submit_button("Predict final grade", type="primary")
    if submitted:
        row = pd.DataFrame([vals])
        g_with = float(prediction.predict_grade(row, b_with)[0])
        g_without = float(prediction.predict_grade(row, b_without)[0])
        c1, c2 = st.columns(2)
        for col, title, g, b in ((c1, "With G1 & G2", g_with, b_with), (c2, "Background only", g_without, b_without)):
            col.markdown(
                f"<div class='ep-result'><div class='lbl'>{title} · {b['algorithm']}</div>"
                f"<div class='big'>{g:.1f} / 20</div>"
                f"<div>{'✅ Pass' if g >= 10 else '⚠️ At risk of failing'} · typical error ± {b['test_metrics']['mae']:.1f} "
                f"points (test MAE)</div></div>", unsafe_allow_html=True)
        ui.disclaimer()
