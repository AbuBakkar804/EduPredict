"""Factors Affecting Performance - feature importance, permutation importance, SHAP and correlation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from src import explainability as ex, ui
from src.codebook import fmt_value, label
from src.feature_engineering import FEATURE_SETS

ui.page_header("Factors Affecting Performance", "Which factors are associated with dropout – and how strongly",
               "Explainable AI")
ui.insight("<b>Three different questions.</b> <i>Correlation</i>: do two things move together in the data? "
           "<i>Predictive importance</i>: does the model rely on a feature to make accurate predictions? "
           "<i>Causation</i>: would changing the feature change the outcome? This page answers the first two only. "
           "No result here proves that a factor <b>causes</b> dropout – that would need experiments or causal-inference "
           "methods with suitable data.", "warn")

explain = ui.load_explain()
if explain is None:
    ui.require_models("full")
kind = st.radio("Model", list(explain), format_func=lambda k: FEATURE_SETS[k]["title"], horizontal=True, key="xai_model")
e = explain[kind]
bundle = ui.require_models(kind)
df, _ = ui.require_data()
st.caption(f"Explaining the selected **{e['algorithm']}** model.")

tab_top, tab_shap, tab_single, tab_corr = st.tabs(["🏆 Top features", "🐝 SHAP summary", "👤 Individual explanation",
                                                   "📐 Correlation & statistics"])

with tab_top:
    perm = e["permutation_importance"].copy()
    perm["name"] = perm["feature"].map(label)
    top = perm.head(10).iloc[::-1]
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Bar(x=top["importance_mean"], y=top["name"], orientation="h", marker_color=config.BLUE,
                               error_x=dict(type="data", array=top["importance_std"], color="#9AA4B2"),
                               hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
        fig.update_layout(title="Top 10 – permutation importance (test set)",
                          xaxis_title="Drop in Dropout-F1 when the feature is shuffled")
        ui.show(fig, 440)
    with c2:
        mi = e["model_importance"].copy()
        mi["name"] = mi["feature"].map(label)
        top_m = mi.head(10).iloc[::-1]
        fig = go.Figure(go.Bar(x=top_m["importance"], y=top_m["name"], orientation="h",
                               marker_color=config.CATEGORICAL[2], hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        fig.update_layout(title=f"Top 10 – model's built-in importance", xaxis_title=mi["method"].iloc[0])
        ui.show(fig, 440)
    leader = perm.iloc[0]
    ui.insight(f"Shuffling <b>{leader['name']}</b> lowers the Dropout-F1 on unseen students by "
               f"<b>{leader['importance_mean']:.3f}</b> on average – the largest effect of any feature. "
               "Permutation importance is measured on the test set and is model-agnostic, so it is the more "
               "trustworthy ranking. Built-in importance is summed over one-hot columns and tends to favour "
               "features with many categories (e.g. course, parents' occupation).")
    if len(perm) and (perm["importance_mean"] < 0).any():
        st.caption("Small negative values mean shuffling the feature made no real difference (random noise).")

with tab_shap:
    s = e.get("shap")
    if not s:
        st.info("SHAP is not installed, so SHAP values were not computed. Install it with `pip install shap` and retrain.")
    else:
        vals, X = s["values"], s["X"]
        mean_abs = pd.Series(np.abs(vals).mean(axis=0), index=X.columns).sort_values(ascending=False)
        top = mean_abs.head(12).index.tolist()
        st.caption(f"SHAP values for the probability of Dropout on {len(X)} test students. Base value (average "
                   f"prediction) = {s['base_value']:.3f}. A value of +0.10 means the feature raised that student's "
                   "estimated dropout probability by 10 percentage points.")
        c1, c2 = st.columns([1.5, 1])
        with c1:
            rows = []
            for f in top:
                fv = X[f].astype(float)
                rng = (fv.max() - fv.min()) or 1
                for i in range(len(X)):
                    rows.append({"feature": label(f), "shap": vals[i, list(X.columns).index(f)],
                                 "value_scaled": (fv.iloc[i] - fv.min()) / rng, "value": fmt_value(f, X[f].iloc[i])})
            bee = pd.DataFrame(rows)
            rng = np.random.RandomState(0)
            order = [label(f) for f in top][::-1]
            bee["y"] = bee["feature"].map({n: i for i, n in enumerate(order)}) + rng.uniform(-0.3, 0.3, len(bee))
            fig = go.Figure(go.Scatter(
                x=bee["shap"], y=bee["y"], mode="markers", customdata=bee[["feature", "value"]],
                marker=dict(size=6, color=bee["value_scaled"], colorscale=[[0, "#1757ac"], [0.5, "#c9c9c9"], [1, "#dc3c3d"]],
                            colorbar=dict(title="Feature<br>value", tickvals=[0, 1], ticktext=["low", "high"]), opacity=0.75),
                hovertemplate="%{customdata[0]} = %{customdata[1]}<br>SHAP %{x:+.3f}<extra></extra>"))
            fig.update_yaxes(tickvals=list(range(len(order))), ticktext=order)
            fig.add_vline(x=0, line_color="#9AA4B2")
            fig.update_layout(title="SHAP summary (each dot = one student)", xaxis_title="Effect on P(dropout)")
            ui.show(fig, 520)
        with c2:
            m = mean_abs.head(12).iloc[::-1]
            fig = go.Figure(go.Bar(x=m.values, y=[label(f) for f in m.index], orientation="h", marker_color=config.NAVY,
                                   hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
            fig.update_layout(title="Mean |SHAP| (global importance)", xaxis_title="Mean absolute effect on P(dropout)")
            ui.show(fig, 520)
        if st.checkbox("Show the native SHAP summary plot (matplotlib)", key="native_shap"):
            try:
                import shap
                fig_m = plt.figure()
                shap.summary_plot(vals, X.astype(float), feature_names=[label(c) for c in X.columns], max_display=12,
                                  show=False, plot_size=(9, 6))
                st.pyplot(plt.gcf(), clear_figure=True)
            except Exception as exc:
                st.warning(f"Native SHAP plot unavailable: {exc}")

with tab_single:
    s = e.get("shap")
    if not s:
        st.info("SHAP values unavailable – use the Individual Student Assessment page (occlusion explanation).")
    else:
        X = s["X"]
        i = st.slider("Pick a test student (anonymous)", 0, len(X) - 1, 0, key="xai_i")
        row = X.iloc[[i]]
        p = bundle["pipeline"].predict_proba(row)[0]
        classes = bundle["classes"]
        contrib = pd.DataFrame({"feature": X.columns, "shap": s["values"][i]})
        contrib["abs"] = contrib["shap"].abs()
        contrib = contrib.sort_values("abs", ascending=False).head(12).iloc[::-1]
        contrib["name"] = [f"{label(f)} = {fmt_value(f, row.iloc[0][f])}" for f in contrib["feature"]]
        c1, c2 = st.columns([1.6, 1])
        with c1:
            fig = go.Figure(go.Bar(x=contrib["shap"], y=contrib["name"], orientation="h",
                                   marker_color=[config.RISK_COLORS["High"] if v > 0 else "#1757ac" for v in contrib["shap"]],
                                   hovertemplate="%{y}<br>%{x:+.3f}<extra></extra>"))
            fig.update_layout(title="Why this prediction? (top 12 SHAP contributions)", xaxis_title="Effect on P(dropout)")
            ui.show(fig, 460)
        with c2:
            st.markdown(f"**Estimated probabilities**")
            for c in classes:
                st.progress(float(p[classes.index(c)]), text=f"{c}: {100 * p[classes.index(c)]:.1f}%")
            st.markdown(f"Base value **{s['base_value']:.3f}** + sum of SHAP values "
                        f"**{s['values'][i].sum():+.3f}** ≈ **{s['base_value'] + s['values'][i].sum():.3f}** "
                        f"(model output {p[classes.index('Dropout')]:.3f}).")
            st.caption("SHAP values add up to the difference between this student's prediction and the average "
                       "prediction (small gaps come from the sampling approximation).")

with tab_corr:
    feats = [f for f in FEATURE_SETS["full"]["features"]]
    corr = ex.correlation_with_dropout(df, feats).head(15)
    corr["name"] = corr["feature"].map(label)
    fig = go.Figure(go.Bar(x=corr["correlation"][::-1], y=corr["name"][::-1], orientation="h",
                           marker_color=[config.RISK_COLORS["High"] if v > 0 else "#1757ac" for v in corr["correlation"][::-1]],
                           hovertemplate="%{y}: r = %{x:.3f}<extra></extra>"))
    fig.update_layout(title="Correlation with dropout (point-biserial r, 15 strongest)",
                      xaxis_title="r  (positive = higher values go with more dropout)")
    ui.show(fig, 460)
    ui.section("Statistical observations")
    def rate(mask):
        return 100 * (df.loc[mask, "target"] == "Dropout").mean()
    obs = pd.DataFrame([
        ("Tuition fees up to date", rate(df.tuition_fees_up_to_date == 1), "Fees NOT up to date", rate(df.tuition_fees_up_to_date == 0)),
        ("Not a debtor", rate(df.debtor == 0), "Debtor", rate(df.debtor == 1)),
        ("Scholarship holder", rate(df.scholarship_holder == 1), "No scholarship", rate(df.scholarship_holder == 0)),
        ("Aged ≤ 22 at enrolment", rate(df.age_at_enrollment <= 22), "Aged > 22", rate(df.age_at_enrollment > 22)),
        ("Approved ≥ 50% of units", rate(df.overall_approval_rate >= 0.5), "Approved < 50%", rate(df.overall_approval_rate < 0.5)),
        ("Admission grade ≥ median", rate(df.admission_grade >= df.admission_grade.median()),
         "Below median", rate(df.admission_grade < df.admission_grade.median())),
    ], columns=["Group A", "Dropout % (A)", "Group B", "Dropout % (B)"])
    obs["Difference (pp)"] = obs["Dropout % (B)"] - obs["Dropout % (A)"]
    st.dataframe(obs.round(1), hide_index=True, width="stretch")
    ui.insight("Large differences in dropout rate between groups are <b>associations</b>. For example, unpaid tuition "
               "fees may reflect financial hardship that also causes dropout, or students who have already decided to "
               "leave may stop paying – the data cannot tell these stories apart.")
