"""Machine Learning Models - comparison, diagnostics, grade models and model monitoring."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from src import data_loader, database, preprocessing as pp, ui
from src.codebook import label

ui.page_header("Machine Learning Models", "How every algorithm performed, why the best one was chosen, and model health",
               "Real evaluation results")
metrics = ui.load_json(config.DROPOUT_METRICS_PATH)
registry = ui.load_json(config.MODEL_REGISTRY_PATH)
perf_metrics = ui.load_json(config.PERFORMANCE_METRICS_PATH)
if not metrics or not registry:
    ui.require_models("full")

tab_cmp, tab_diag, tab_grade, tab_mon = st.tabs(["📊 Model comparison", "🧪 Confusion matrix & ROC",
                                                 "📝 Grade models (UCI #320)", "🩺 Model monitoring"])
fs_titles = {k: v["title"] for k, v in metrics["feature_sets"].items()}

with tab_cmp:
    fs_key = st.radio("Feature set", list(fs_titles), format_func=fs_titles.get, horizontal=True, key="cmp_fs")
    fs = metrics["feature_sets"][fs_key]
    best = fs["selected_model"]
    rows = []
    for name, r in fs["results"].items():
        rows.append({"Model": name, "Selected": "✅" if name == best else "",
                     "CV Dropout F1": r["cv_dropout_f1"], "± CV std": r["cv_dropout_f1_std"],
                     "Dropout F1": r["dropout_f1"], "Dropout Recall": r["dropout_recall"],
                     "Dropout Precision": r["dropout_precision"], "Accuracy": r["accuracy"],
                     "Balanced Acc.": r["balanced_accuracy"], "Macro F1": r["f1_macro"],
                     "ROC-AUC (OvR)": r.get("roc_auc_ovr_macro"), "Train time (s)": r.get("train_seconds")})
    table = pd.DataFrame(rows)
    b = fs["results"][best]
    ui.kpi_cards([
        {"label": "Selected model", "value": best, "note": fs["title"], "accent": config.NAVY},
        {"label": "Dropout recall (test)", "value": f"{b['dropout_recall']:.3f}",
         "note": "share of real dropouts detected", "accent": config.RISK_COLORS["High"]},
        {"label": "Dropout F1 (test)", "value": f"{b['dropout_f1']:.3f}", "note": f"CV: {b['cv_dropout_f1']:.3f}"},
        {"label": "Accuracy (test)", "value": f"{b['accuracy']:.3f}", "note": "3-class",
         "accent": config.STATUS_COLORS["Graduate"]},
        {"label": "ROC-AUC (test)", "value": f"{b.get('roc_auc_ovr_macro', float('nan')):.3f}",
         "note": "one-vs-rest macro", "accent": config.STATUS_COLORS["Enrolled"]},
    ])
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f") for c in table.columns
                                if c not in ("Model", "Selected", "Train time (s)")})
    st.caption(f"Test metrics on {metrics['split']['test']:,} held-out students; CV = mean of "
               f"{metrics['split']['cv_folds']}-fold stratified cross-validation on {metrics['split']['train']:,} "
               "training students. The baseline always predicts the most common class (Graduate) and shows "
               "what 'no model' would achieve.")

    long = table[~table["Model"].str.startswith("Baseline")].melt(
        id_vars="Model", value_vars=["Dropout Recall", "Dropout F1", "Dropout Precision", "Macro F1"],
        var_name="Metric", value_name="Score")
    fig = px.bar(long, x="Model", y="Score", color="Metric", barmode="group", text=long["Score"].round(3),
                 title="Test-set comparison (focus on the Dropout class)")
    fig.update_traces(textposition="outside", textfont_size=10, cliponaxis=False)
    fig.update_yaxes(range=[0, 1.05])
    ui.show(fig, 420)

    ui.section("Why this model was selected")
    others = table[(table["Model"] != best) & ~table["Model"].str.startswith("Baseline")]
    runner = others.sort_values("CV Dropout F1", ascending=False).iloc[0]
    st.markdown(
        f"**Criterion:** highest *cross-validated F1-score of the Dropout class* on the training split "
        f"(tie-break: CV macro F1). **{best}** scored **{b['cv_dropout_f1']:.3f} ± {b['cv_dropout_f1_std']:.3f}**, "
        f"ahead of {runner['Model']} ({runner['CV Dropout F1']:.3f}).\n\n"
        "- *Why not accuracy?* With 50% graduates, a model can look accurate while missing many dropouts. "
        "The F1 of the Dropout class balances **recall** (how many real dropouts we catch) and **precision** "
        "(how many flagged students really drop out).\n"
        "- *Why cross-validation and not the test score?* Choosing the model by its test score would make the "
        "test score optimistic. The test split is used only once, to report the final numbers.\n"
        "- *Class imbalance:* all models use balanced class weights (or balanced sample weights for boosting), "
        "so the minority classes are not ignored.")
    if abs(b["cv_dropout_f1"] - runner["CV Dropout F1"]) < 2 * b["cv_dropout_f1_std"]:
        ui.insight(f"The difference between {best} and {runner['Model']} is smaller than two CV standard deviations, "
                   "so the two are statistically very close – a reasonable point to raise in a discussion.", "warn")
    test_best = others.sort_values("Dropout F1", ascending=False).iloc[0]
    if test_best["Dropout F1"] > b["dropout_f1"]:
        ui.insight(f"Note: <b>{test_best['Model']}</b> scored higher than {best} on the test split "
                   f"(Dropout F1 {test_best['Dropout F1']:.3f} vs {b['dropout_f1']:.3f}). The test split is one sample "
                   f"of {metrics['split']['test']:,} students, so its scores vary; switching to the test winner would "
                   "turn the test set into a selection set and make the reported score optimistic. The CV-based "
                   "choice is kept, and the gap is reported openly.", "info")
    with st.expander("Tuned hyper-parameters"):
        for name, r in fs["results"].items():
            if r.get("best_params"):
                st.markdown(f"**{name}**: " + ", ".join(
                    f"`{k}={v:.4g}`" if isinstance(v, float) else f"`{k}={v}`" for k, v in r["best_params"].items()))

with tab_diag:
    c1, c2 = st.columns(2)
    fs_key = c1.radio("Feature set", list(fs_titles), format_func=fs_titles.get, key="diag_fs")
    fs = metrics["feature_sets"][fs_key]
    names = [n for n in fs["results"] if not n.startswith("Baseline")]
    model = c2.selectbox("Model", names, index=names.index(fs["selected_model"]), key="diag_model")
    r = fs["results"][model]
    classes = r["class_names"]
    cm = np.array(r["confusion_matrix"])
    c1, c2 = st.columns(2)
    with c1:
        pct = cm / cm.sum(axis=1, keepdims=True)
        text = [[f"{cm[i, j]}<br>({100 * pct[i, j]:.0f}%)" for j in range(len(classes))] for i in range(len(classes))]
        fig = go.Figure(go.Heatmap(z=pct, x=classes, y=classes, colorscale=[[0, "#F5F8FD"], [1, "#1757ac"]],
                                   zmin=0, zmax=1, text=text, texttemplate="%{text}", showscale=False,
                                   hovertemplate="Actual %{y} → predicted %{x}: %{text}<extra></extra>"))
        fig.update_layout(title=f"Confusion matrix – {model} (test set)", xaxis_title="Predicted", yaxis_title="Actual")
        fig.update_yaxes(autorange="reversed")
        ui.show(fig, 400)
    with c2:
        fig = go.Figure()
        for cls in classes:
            cur = r["roc_curves"][cls]
            fig.add_trace(go.Scatter(x=cur["fpr"], y=cur["tpr"], mode="lines", name=f"{cls} (AUC {cur['auc']:.3f})",
                                     line=dict(width=2, color=config.STATUS_COLORS[cls])))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(dash="dash", color="#9AA4B2")))
        fig.update_layout(title="ROC curves (one-vs-rest, test set)", xaxis_title="False positive rate",
                          yaxis_title="True positive rate")
        ui.show(fig, 400)
    rep = pd.DataFrame(r["classification_report"]).T
    rep = rep.loc[[c for c in classes + ["macro avg", "weighted avg"] if c in rep.index]]
    st.markdown("**Classification report (test set)**")
    st.dataframe(rep.round(3), width="stretch")
    enrolled_recall = r["classification_report"]["Enrolled"]["recall"]
    ui.insight(f"The <b>Enrolled</b> class is the hardest (recall {enrolled_recall:.2f}): these students are still "
               "studying, so their records look like a mix of future graduates and future dropouts.")

with tab_grade:
    if not perf_metrics:
        st.info("Grade models not trained yet.")
    else:
        for fs_key, fs in perf_metrics["feature_sets"].items():
            st.markdown(f"#### {fs['title']}")
            rows = [{"Model": n, "Selected": "✅" if n == fs["selected_model"] else "", "CV RMSE": r["cv_rmse"],
                     "Test RMSE": r["rmse"], "Test MAE": r["mae"], "Test R²": r["r2"],
                     "Pass/Fail accuracy": r["pass_fail_accuracy"]} for n, r in fs["results"].items()]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.3f")
                                        for c in ("CV RMSE", "Test RMSE", "Test MAE", "Test R²", "Pass/Fail accuracy")})
            imp = pd.DataFrame(fs["importance"]).head(10)
            if not imp.empty:
                imp["feature"] = imp["feature"].map(label)
                fig = px.bar(imp.iloc[::-1], x="importance", y="feature", orientation="h",
                             title=f"Top 10 features – {fs['selected_model']}", color_discrete_sequence=[config.BLUE],
                             labels={"importance": "Relative importance", "feature": ""})
                ui.show(fig, 340)
        wp = perf_metrics["feature_sets"]["with_prior"]["results"]
        npr = perf_metrics["feature_sets"]["no_prior"]["results"]
        sel_w = perf_metrics["feature_sets"]["with_prior"]["selected_model"]
        sel_n = perf_metrics["feature_sets"]["no_prior"]["selected_model"]
        ui.insight(f"With period grades, the final grade is predicted with R² = {wp[sel_w]['r2']:.2f}; without them, "
                   f"R² drops to {npr[sel_n]['r2']:.2f}. Background and habits alone explain only a small part of the "
                   "variation in final grades – earlier grades carry most of the signal.")

with tab_mon:
    ui.section("Model registry")
    c1, c2 = st.columns(2)
    for col, key in ((c1, "full"), (c2, "early")):
        m = registry["dropout"]["models"][key]
        res = metrics["feature_sets"][key]["results"][m["algorithm"]]
        bundle = ui.get_bundle(key)
        col.markdown(
            f"<div class='ep-result'><div class='lbl'>{fs_titles[key]}</div><div class='big' style='font-size:1.3rem'>"
            f"{m['algorithm']}</div>Version <code>{bundle['version'] if bundle else '–'}</code><br/>"
            f"Training date: {registry['training_date']}<br/>Dataset size: {registry['dropout']['dataset_rows']:,} "
            f"students (train {metrics['split']['train']:,} / test {metrics['split']['test']:,})<br/>"
            f"Features: {m['n_features']} · Test Dropout recall {res['dropout_recall']:.3f} · "
            f"F1 {res['dropout_f1']:.3f} · Accuracy {res['accuracy']:.3f}</div>", unsafe_allow_html=True)
        with col.expander(f"Selected features ({m['n_features']})"):
            st.write(", ".join(label(f) for f in m["features"]))
    env = registry.get("environment", {})
    st.caption("Environment at training time: " + " · ".join(f"{k} {v}" for k, v in env.items())
               + (" · ⚠️ trained in FAST mode" if registry.get("fast_mode") else ""))

    ui.section("Prediction history", "Assessments saved from the Individual Student Assessment page")
    hist = database.list_assessments()
    if hist.empty:
        st.info("No assessments saved yet.")
    else:
        hist["date"] = pd.to_datetime(hist["created_at"]).dt.date
        c1, c2, c3 = st.columns(3)
        c1.metric("Saved assessments", len(hist))
        c2.metric("Mean P(dropout)", f"{hist['p_dropout'].mean():.1%}")
        c3.metric("Model versions used", hist["model_version"].nunique())
        c1, c2 = st.columns(2)
        daily = hist.groupby(["date", "risk_category"]).size().reset_index(name="assessments")
        fig = px.bar(daily, x="date", y="assessments", color="risk_category", color_discrete_map=config.RISK_COLORS,
                     category_orders={"risk_category": ui.RISK_ORDER}, title="Assessments per day by risk category")
        with c1:
            ui.show(fig, 320)
        with c2:
            fig = px.histogram(hist, x="p_dropout", nbins=20, title="Distribution of predicted dropout probability",
                               color_discrete_sequence=[config.BLUE], labels={"p_dropout": "P(dropout)"})
            ui.show(fig, 320)
        st.dataframe(hist[["assessment_id", "student_id", "created_at", "model_algorithm", "model_version",
                           "predicted_status", "p_dropout", "risk_category"]], hide_index=True, width="stretch")

    ui.section("Schema check", "Upload a CSV to check whether it matches what the trained model expects")
    up = st.file_uploader("CSV file", type=["csv"], key="mon_schema")
    if up is not None:
        try:
            raw = data_loader.read_uploaded_csv(up)
            res = pp.validate_schema(raw, "dropout")
            if res["ok"]:
                st.success(f"✅ Schema matches the trained dropout model ({raw.shape[0]:,} rows, target column "
                           f"{'present' if res['has_target'] else 'absent'}).")
            else:
                st.error(f"⚠️ Warning: this file does not match the trained model's expected schema. "
                         f"Missing {len(res['missing'])} column(s): {', '.join(res['missing'])}")
            if res["extra"]:
                st.warning(f"Unexpected columns (ignored by the model): {', '.join(res['extra'])}")
        except Exception as exc:
            st.error(f"Could not read file: {exc}")

    ui.section("Known limitations")
    st.markdown(
        "- Trained on **one Portuguese polytechnic** (2008/09–2018/19 enrolments). Patterns may not transfer to other "
        "countries, institutions or years without retraining and re-validation.\n"
        "- The 'Enrolled' outcome is a snapshot: some of those students later graduated or dropped out.\n"
        "- Probabilities come from class-balanced models, so they are **risk scores, not calibrated frequencies**; "
        "compare students with each other rather than reading a value as an exact chance.\n"
        "- The full model needs first-year results, so it warns late; the early-warning model warns early but is "
        "much less accurate.\n"
        "- Sensitive attributes (gender, age, nationality, marital status) are model inputs. They improve accuracy "
        "but raise fairness questions; predictions must support students, never penalise them.\n"
        "- No monitoring of live outcomes is possible here: the app has no ground truth for newly entered students.")
