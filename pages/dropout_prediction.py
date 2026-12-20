"""Dropout Risk Prediction - score a whole cohort (UCI data or an uploaded CSV) and review risk categories."""
import pandas as pd
import plotly.express as px
import streamlit as st

import config
from src import data_loader, prediction, preprocessing as pp, report_generator as rg, ui
from src.codebook import decode
from src.feature_engineering import ENGINEERED, FEATURE_SETS

ui.page_header("Dropout Risk Prediction", "Score a whole cohort and see who may need support",
               "Batch scoring")
t = ui.get_thresholds()

c1, c2 = st.columns([1, 1])
kind = c1.radio("Model", ["full", "early"], format_func=lambda k: FEATURE_SETS[k]["title"], key="batch_model")
bundle = ui.require_models(kind)
source = c2.radio("Students to score", ["UCI dataset (all 4,424 students)", "Upload a CSV file"], key="batch_source")
c1.caption(f"Selected algorithm: **{bundle['algorithm']}** · version `{bundle['version']}`")

df, scores, has_target = None, None, False
if source.startswith("UCI"):
    df, _ = ui.require_data()
    scores = ui.risk_scores(df, True, kind)
    has_target = True
    ui.insight("For dataset students the app shows <b>out-of-fold</b> estimates: the data was split into "
               f"{config.CV_FOLDS} folds and every student was scored by a model trained on the other folds. "
               "This gives honest estimates instead of in-sample predictions the model has memorised.")
else:
    up = st.file_uploader("CSV with the UCI dropout columns (original names or the project's snake_case names; "
                          "',' or ';' separated). The Target column is optional.", type=["csv"], key="batch_upload")
    st.download_button("Download a template CSV (5 example rows from the dataset)",
                       data=rg.to_csv_bytes(ui.require_data()[0].sample(5, random_state=1)[
                           [c for c in pp.DROPOUT_REQUIRED] + ["target"]]),
                       file_name="edupredict_upload_template.csv", mime="text/csv")
    if up is not None:
        try:
            raw = data_loader.read_uploaded_csv(up)
        except Exception as exc:
            st.error(f"Could not read the file: {exc}")
            st.stop()
        schema = pp.validate_schema(raw, "dropout")
        # engineered features are recomputed, so only the original columns must be present
        needed = set(bundle["features"]) - set(pp.standardise_dropout_columns(raw).columns) - set(ENGINEERED)
        if needed:
            st.error("⚠️ Schema mismatch: the uploaded file does not match the trained model's expected schema.\n\n"
                     f"Missing columns ({len(needed)}): {', '.join(sorted(needed))}")
            st.stop()
        if schema["extra"]:
            st.warning(f"Ignoring {len(schema['extra'])} unexpected column(s): {', '.join(schema['extra'][:10])}")
        df, report = pp.clean_dropout(raw, drop_duplicates=False)
        if report.imputed or report.coerced_to_nan:
            st.warning(f"Data quality fixes applied: {report.imputed or ''} {report.coerced_to_nan or ''}")
        if report.invalid_target_rows:
            st.warning(f"{report.invalid_target_rows} row(s) with an unknown Target value were removed.")
        scores = prediction.predict_dropout(df, bundle, t)
        has_target = report.has_target
        st.success(f"Scored {len(df):,} uploaded rows with the saved model.")

if scores is None:
    if df is None:
        st.info("Upload a CSV file to score it.")
    else:
        st.error("Out-of-fold estimates not found – retrain the models with `python -m src.train_models`.")
    st.stop()

scores = scores.copy()
scores["risk_category"] = [prediction.risk_category(p, t) for p in scores["p_dropout"]]
counts = scores["risk_category"].value_counts()
ui.kpi_cards([
    {"label": "Students scored", "value": f"{len(scores):,}", "accent": config.NAVY},
    {"label": "◆ High risk", "value": f"{counts.get('High', 0):,}", "note": f"P(dropout) ≥ {t['medium_max']:.0%}",
     "accent": config.RISK_COLORS["High"]},
    {"label": "▲ Medium risk", "value": f"{counts.get('Medium', 0):,}",
     "note": f"{t['low_max']:.0%} – {t['medium_max']:.0%}", "accent": config.RISK_COLORS["Medium"]},
    {"label": "● Low risk", "value": f"{counts.get('Low', 0):,}", "note": f"P(dropout) < {t['low_max']:.0%}",
     "accent": config.RISK_COLORS["Low"]},
    {"label": "Mean P(dropout)", "value": f"{scores['p_dropout'].mean():.1%}", "accent": config.BLUE},
])

c1, c2 = st.columns(2)
with c1:
    fig = px.histogram(scores, x="p_dropout", color="risk_category", nbins=40, color_discrete_map=config.RISK_COLORS,
                       category_orders={"risk_category": ui.RISK_ORDER},
                       labels={"p_dropout": "Estimated probability of dropout"}, title="Distribution of dropout risk")
    for x in (t["low_max"], t["medium_max"]):
        fig.add_vline(x=x, line_dash="dash", line_color=config.TEXT_MUTED)
    fig.update_yaxes(title="Students")
    ui.show(fig)
with c2:
    if has_target:
        tab = pd.crosstab(scores["risk_category"], df["target"].values, normalize="index").mul(100)
        tab = tab.reindex(ui.RISK_ORDER).dropna(how="all").reset_index().melt(
            id_vars="risk_category", var_name="actual", value_name="pct")
        fig = px.bar(tab, x="risk_category", y="pct", color="actual", color_discrete_map=config.STATUS_COLORS,
                     category_orders={"actual": ui.STATUS_ORDER, "risk_category": ui.RISK_ORDER},
                     text=tab["pct"].round(1).astype(str) + "%",
                     labels={"pct": "% of students in category", "risk_category": "Risk category"},
                     title="Actual outcome within each risk category")
        fig.update_traces(textposition="inside")
        ui.show(fig)
    else:
        rc = counts.reindex(ui.RISK_ORDER).fillna(0).reset_index()
        fig = px.bar(rc, x="risk_category", y="count", color="risk_category", color_discrete_map=config.RISK_COLORS,
                     labels={"count": "Students", "risk_category": ""}, title="Students per risk category")
        ui.show(fig)

if has_target:
    high = scores["risk_category"] == "High"
    actual_drop = df["target"].values == "Dropout"
    caught = (high & actual_drop).sum() / max(actual_drop.sum(), 1)
    precision = (high & actual_drop).sum() / max(high.sum(), 1)
    ui.insight(f"With the current thresholds, the <b>High</b> category contains <b>{100 * caught:.1f}%</b> of all students "
               f"who actually dropped out, and <b>{100 * precision:.1f}%</b> of High-risk students actually dropped out. "
               "Lowering the High threshold catches more dropouts but flags more students who would have stayed.")

ui.section("Student risk list")
table = df[["course", "age_at_enrollment", "gender", "admission_grade", "scholarship_holder", "tuition_fees_up_to_date",
            "debtor"]].copy()
for col in ("course", "gender", "scholarship_holder", "tuition_fees_up_to_date", "debtor"):
    table[col] = table[col].map(lambda v, c=col: decode(c, v))
if "total_approved" in df.columns:
    table["units_approved_y1"] = df["total_approved"]
table["p_dropout"] = scores["p_dropout"].round(3)
table["p_graduate"] = scores["p_graduate"].round(3)
table["predicted_status"] = scores["predicted_status"]
table["risk_category"] = scores["risk_category"]
if has_target:
    table["actual_status"] = df["target"].values
table.insert(0, "record", [f"{'UCI' if source.startswith('UCI') else 'UPL'}-{i + 1:04d}" for i in range(len(table))])

c1, c2, c3 = st.columns([1.4, 1.4, 1])
f_risk = c1.multiselect("Show risk categories", ui.RISK_ORDER, default=["High", "Medium"])
f_actual = c2.multiselect("Actual status", ui.STATUS_ORDER, default=["Enrolled"] if has_target else [],
                          disabled=not has_target,
                          help="Default shows students still enrolled – the ones an intervention could still help.")
view = table[table["risk_category"].isin(f_risk or ui.RISK_ORDER)]
if has_target and f_actual:
    view = view[view["actual_status"].isin(f_actual)]
view = view.sort_values("p_dropout", ascending=False)
c3.metric("Rows shown", f"{len(view):,}")
st.dataframe(view, hide_index=True, width="stretch", height=420,
             column_config={"p_dropout": st.column_config.ProgressColumn("P(dropout)", min_value=0, max_value=1,
                                                                          format="%.2f"),
                            "p_graduate": st.column_config.NumberColumn("P(graduate)", format="%.2f")})
st.download_button("⬇️ Download this list (CSV)", rg.to_csv_bytes(view), "edupredict_risk_list.csv", "text/csv",
                   type="primary")
st.caption("'record' is a row number generated for this table – the UCI dataset contains no student identities.")
ui.disclaimer()
