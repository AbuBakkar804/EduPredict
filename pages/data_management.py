"""Data Management - dataset information, cleaning report, CSV upload and processed-data download."""
import pandas as pd
import streamlit as st

import config
from src import data_loader, preprocessing as pp, report_generator as rg, ui
from src import feature_engineering as fe
from src.codebook import label

ui.page_header("Data Management", "Inspect both datasets, upload your own CSV and download processed data",
               "Data quality")
tab_drop, tab_perf, tab_up = st.tabs(["🎓 Dropout dataset (UCI #697)", "🏫 Student Performance (UCI #320)",
                                      "⬆️ Upload CSV"])


def dataset_info(df: pd.DataFrame, report: dict, info: dict, target: str, numeric: list[str], key: str):
    st.markdown(f"**{info['name']}** · [UCI page]({info['page_url']}) · licence {info['license']}")
    st.caption(info["citation"])
    ui.kpi_cards([
        {"label": "Rows", "value": f"{len(df):,}", "accent": config.NAVY},
        {"label": "Columns (after feature engineering)", "value": str(df.shape[1])},
        {"label": "Missing values (raw)", "value": f"{sum(report['missing_before'].values()):,}",
         "accent": config.STATUS_COLORS["Enrolled"]},
        {"label": "Duplicates removed", "value": f"{report['duplicates_removed']:,}",
         "accent": config.STATUS_COLORS["Dropout"]},
    ])
    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.markdown("**Target distribution**")
        vc = df[target].value_counts().rename("rows").to_frame()
        vc["share_%"] = (100 * vc["rows"] / len(df)).round(1)
        st.dataframe(vc, width="stretch")
        st.markdown("**Data types**")
        dt = pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str).values,
                           "unique values": df.nunique().values, "missing": df.isna().sum().values})
        st.dataframe(dt, hide_index=True, width="stretch", height=320)
    with c2:
        st.markdown("**Statistical summary (numeric features)**")
        st.dataframe(df[numeric].describe().T.round(2), width="stretch", height=330)
        st.markdown("**Outlier detection (IQR rule, 1.5 × IQR)**")
        st.dataframe(pp.detect_outliers_iqr(df, numeric).round(2), hide_index=True, width="stretch", height=260)
    st.markdown("**First rows**")
    st.dataframe(df.head(20), width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇️ Processed dataset (CSV)", rg.to_csv_bytes(df), f"{key}_processed.csv", "text/csv",
                       type="primary", width="stretch")
    if key == "dropout":
        c2.download_button("⬇️ Processed with readable labels (CSV)", rg.to_csv_bytes(pp.decoded_dropout(df)),
                           f"{key}_processed_labelled.csv", "text/csv", width="stretch")
    xl = rg.to_excel_bytes({"data": df, "summary": df[numeric].describe().T.reset_index()})
    if xl:
        c3.download_button("⬇️ Excel workbook", xl, f"{key}_processed.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")


with tab_drop:
    df, report = ui.require_data()
    st.markdown("Cleaning steps: column names standardised → schema validated → numeric conversion → missing-value "
                "imputation (median / most frequent) → duplicate removal → engineered features "
                f"({', '.join(fe.ENGINEERED)}). Encoding and scaling happen inside the model pipeline, fitted on the "
                "training split only.")
    dataset_info(df, report, config.DROPOUT_DATASET, "target",
                 fe.NUMERIC_ENROLMENT + fe.CURRICULAR + ["overall_approval_rate", "avg_grade"], "dropout")

with tab_perf:
    try:
        perf, preport = ui.load_performance_uci()
        dataset_info(perf, preport, config.PERFORMANCE_DATASET, "pass_fail", fe.PERF_NUMERIC + ["G1", "G2", "G3"],
                     "performance")
    except Exception as exc:
        st.error(f"Dataset unavailable: {exc}")

with tab_up:
    active = st.session_state.get("active_source", "uci")
    st.markdown(f"**Active dataset for analytics pages:** "
                f"{'UCI dataset #697' if active != 'upload' else st.session_state['uploaded_dropout']['name']}")
    if active == "upload" and st.button("↩️ Switch back to the UCI dataset"):
        st.session_state["active_source"] = "uci"
        st.rerun()
    up = st.file_uploader("Upload a CSV (dropout or student-performance schema; ',' or ';' separated)", type=["csv"],
                          key="dm_upload")
    if up is not None:
        try:
            raw = data_loader.read_uploaded_csv(up)
        except Exception as exc:
            st.error(f"Could not read the file: {exc}")
            st.stop()
        if raw.empty:
            st.error("The file has no rows.")
            st.stop()
        kind = pp.detect_dataset_kind(raw)
        st.markdown(f"Read **{raw.shape[0]:,} rows × {raw.shape[1]} columns**. Detected schema: "
                    f"**{ {'dropout': 'Dropout (UCI #697)', 'performance': 'Student Performance (UCI #320)'}.get(kind, 'unknown')}**")
        if kind is None:
            st.error("⚠️ This file matches neither dataset's schema, so it cannot be used with the trained models. "
                     "Expected the columns of UCI #697 or UCI #320 (see the other tabs).")
            st.stop()
        schema = pp.validate_schema(raw, kind)
        if not schema["ok"]:
            st.error(f"⚠️ Schema warning: {len(schema['missing'])} column(s) the trained model expects are missing: "
                     f"{', '.join(schema['missing'])}")
            st.stop()
        if schema["extra"]:
            st.warning(f"Unexpected columns will be ignored: {', '.join(schema['extra'])}")
        clean, rep = (pp.clean_dropout if kind == "dropout" else pp.clean_performance)(raw)
        r = rep.as_dict()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows in", r["rows_in"])
        c2.metric("Rows out", r["rows_out"])
        c3.metric("Duplicates removed", r["duplicates_removed"])
        c4.metric("Values imputed", sum(int(v.split()[0]) for v in r["imputed"].values()) if r["imputed"] else 0)
        if r["imputed"]:
            st.markdown("**Imputation:** " + "; ".join(f"`{k}`: {v}" for k, v in r["imputed"].items()))
        if r["coerced_to_nan"]:
            st.warning("Non-numeric values were found and treated as missing: " +
                       ", ".join(f"{k} ({v})" for k, v in r["coerced_to_nan"].items()))
        if r["invalid_target_rows"]:
            st.warning(f"{r['invalid_target_rows']} rows had an unknown Target value and were removed.")
        st.dataframe(clean.head(20), width="stretch")
        st.download_button("⬇️ Download processed upload (CSV)", rg.to_csv_bytes(clean), "uploaded_processed.csv",
                           "text/csv", type="primary")
        if kind == "dropout":
            if r["has_target"] and len(clean) >= 20:
                if st.button("Use this file as the active dataset for Dashboard, Performance and Clustering pages"):
                    st.session_state["uploaded_dropout"] = {"df": clean, "name": up.name}
                    st.session_state["active_source"] = "upload"
                    st.success("Active dataset switched. Analytics pages now show the uploaded data (clearly labelled).")
            else:
                st.info("To use an upload as the active analytics dataset it needs the Target column and at least 20 rows. "
                        "You can still score it on the **Dropout Risk Prediction** page.")
