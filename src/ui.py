"""
ui.py - shared Streamlit helpers: styling, cached loaders, KPI cards, charts theme,
active-dataset handling and the global risk-threshold setting.

Every page imports this module, so behaviour (and look) is identical everywhere.
"""
from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

import config
from src import data_loader, database, prediction
from src import preprocessing as pp

# ----------------------------------------------------------------------------
# Plotly theme
# ----------------------------------------------------------------------------
pio.templates["edupredict"] = go.layout.Template(
    layout=go.Layout(
        font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color=config.TEXT),
        colorway=config.CATEGORICAL,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
        xaxis=dict(gridcolor=config.GRID, zerolinecolor=config.GRID, linecolor="#C9D1DC", ticks=""),
        yaxis=dict(gridcolor=config.GRID, zerolinecolor=config.GRID, linecolor="#C9D1DC", ticks=""),
        title=dict(font=dict(size=15, color=config.NAVY), x=0.01, xanchor="left", xref="container",
                   y=0.985, yanchor="top", yref="container"),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.01, x=0, xanchor="left",
                    title_text=""),
        margin=dict(l=10, r=10, t=78, b=10),
        hoverlabel=dict(bgcolor="white", font_size=12, bordercolor="#C9D1DC"),
        bargap=0.25,
    )
)
pio.templates.default = "plotly_white+edupredict"

STATUS_ORDER = ["Graduate", "Enrolled", "Dropout"]
RISK_ORDER = ["Low", "Medium", "High"]


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(height=height, legend_title_text="")
    fig.update_traces(marker_line_width=0, selector=dict(type="bar"))
    return fig


def show(fig: go.Figure, height: int = 380) -> None:
    st.plotly_chart(style_fig(fig, height), width="stretch", config={"displaylogo": False})


# ----------------------------------------------------------------------------
# Page chrome
# ----------------------------------------------------------------------------
def load_css() -> None:
    if config.CSS_PATH.exists():
        st.markdown(f"<style>{config.CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "", badge: str = "") -> None:
    badge_html = f"<span class='ep-badge'>{badge}</span>" if badge else ""
    st.markdown(f"<div class='ep-header'><div><h1>{title}</h1><p>{subtitle}</p></div>{badge_html}</div>",
                unsafe_allow_html=True)


def kpi_cards(items: list[dict]) -> None:
    """items: [{label, value, note, accent}] -> a responsive row of cards."""
    cards = "".join(
        f"<div class='ep-kpi' style='--accent:{i.get('accent', config.BLUE)}'>"
        f"<div class='ep-kpi-label'>{i['label']}</div><div class='ep-kpi-value'>{i['value']}</div>"
        f"<div class='ep-kpi-note'>{i.get('note', '')}</div></div>" for i in items)
    st.markdown(f"<div class='ep-kpi-row'>{cards}</div>", unsafe_allow_html=True)


def insight(text: str, kind: str = "info") -> None:
    st.markdown(f"<div class='ep-insight ep-{kind}'>{text}</div>", unsafe_allow_html=True)


def risk_badge(risk: str) -> str:
    icon = {"Low": "●", "Medium": "▲", "High": "◆"}[risk]
    return (f"<span class='ep-risk' style='background:{config.RISK_COLORS[risk]}1A;"
            f"border-color:{config.RISK_COLORS[risk]}'>{icon} {risk.upper()} RISK</span>")


def section(title: str, caption: str = "") -> None:
    st.markdown(f"<div class='ep-section'><h3>{title}</h3><p>{caption}</p></div>", unsafe_allow_html=True)


def disclaimer() -> None:
    st.markdown(f"<div class='ep-disclaimer'><b>Use responsibly.</b> {prediction.DISCLAIMER}</div>",
                unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Cached data / model loaders
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading the UCI dropout dataset ...")
def load_dropout_uci() -> tuple[pd.DataFrame, dict]:
    df, report = pp.clean_dropout(data_loader.load_dropout_raw())
    return df, report.as_dict()


@st.cache_data(show_spinner="Loading the UCI student performance dataset ...")
def load_performance_uci() -> tuple[pd.DataFrame, dict]:
    df, report = pp.clean_performance(data_loader.load_performance_raw("both"))
    return df, report.as_dict()


@st.cache_resource(show_spinner="Loading trained model ...")
def _bundle(kind: str, mtime: float) -> dict:
    return prediction.load_bundle(kind)


def get_bundle(kind: str = "full") -> dict | None:
    path = prediction.MODEL_PATHS[kind]
    if not path.exists():
        return None
    try:
        return _bundle(kind, path.stat().st_mtime)
    except Exception as exc:  # e.g. model saved with a different scikit-learn version
        st.error(f"The saved model '{path.name}' could not be loaded ({type(exc).__name__}: {exc}). "
                 "This usually means your library versions differ from requirements.txt. "
                 "Install the pinned versions or retrain with `python -m src.train_models`.")
        return None


@st.cache_data
def _json(path: str, mtime: float):
    return json.loads(open(path, encoding="utf-8").read())


def load_json(path) -> dict | None:
    return _json(str(path), path.stat().st_mtime) if path.exists() else None


@st.cache_resource
def _explain(mtime: float):
    import joblib
    return joblib.load(config.EXPLAIN_PATH)


def load_explain() -> dict | None:
    return _explain(config.EXPLAIN_PATH.stat().st_mtime) if config.EXPLAIN_PATH.exists() else None


def require_models(kind: str = "full") -> dict:
    """Stop the page with clear instructions when the models have not been trained yet."""
    bundle = get_bundle(kind)
    if bundle is None:
        st.error("The machine-learning models have not been trained yet.")
        st.code("python -m src.train_models", language="bash")
        st.caption("Run this once from the project folder (takes a few minutes), then refresh the page.")
        st.stop()
    return bundle


def require_data():
    try:
        return load_dropout_uci()
    except data_loader.DatasetNotAvailableError as exc:
        st.error(f"The dataset could not be loaded.\n\n{exc}")
        st.stop()


# ----------------------------------------------------------------------------
# Active dropout dataset (UCI data or a validated upload from the Data Management page)
# ----------------------------------------------------------------------------
def get_dropout_data() -> tuple[pd.DataFrame, str, bool]:
    """Returns (df, source label, is_uci)."""
    if st.session_state.get("active_source") == "upload" and "uploaded_dropout" in st.session_state:
        up = st.session_state["uploaded_dropout"]
        return up["df"], f"Uploaded file: {up['name']}", False
    df, _ = require_data()
    return df, "UCI dataset #697 (4,424 real student records)", True


def source_banner(label: str, is_uci: bool) -> None:
    kind = "info" if is_uci else "warn"
    insight(f"<b>Data source:</b> {label}" + ("" if is_uci else
            " · change this on the <i>Data Management</i> page."), kind)


# ----------------------------------------------------------------------------
# Risk thresholds (stored in SQLite so they survive restarts)
# ----------------------------------------------------------------------------
def get_thresholds() -> dict:
    if "thresholds" not in st.session_state:
        try:
            st.session_state["thresholds"] = database.get_thresholds()
        except Exception:
            st.session_state["thresholds"] = dict(config.DEFAULT_RISK_THRESHOLDS)
    return st.session_state["thresholds"]


def threshold_settings_sidebar() -> None:
    t = get_thresholds()
    with st.sidebar.expander("⚙️ Risk thresholds", expanded=False):
        st.caption("Applied to the estimated probability of **Dropout**.")
        low, med = st.slider("Low | Medium | High boundaries", 0.05, 0.95,
                             (float(t["low_max"]), float(t["medium_max"])), 0.05, key="thr_slider")
        if (low, med) != (t["low_max"], t["medium_max"]):
            try:
                new = prediction.validate_thresholds(low, med)
                st.session_state["thresholds"] = new
                database.set_thresholds(new)
            except ValueError as exc:
                st.warning(str(exc))
        st.markdown(f"Low < **{low:.0%}** ≤ Medium < **{med:.0%}** ≤ High")
        if st.button("Reset to defaults", key="thr_reset", width="stretch"):
            st.session_state["thresholds"] = dict(config.DEFAULT_RISK_THRESHOLDS)
            database.set_thresholds(st.session_state["thresholds"])
            st.session_state.pop("thr_slider", None)
            st.rerun()


# ----------------------------------------------------------------------------
# Risk scores for a whole dataset
# ----------------------------------------------------------------------------
def risk_scores(df: pd.DataFrame, is_uci: bool, kind: str = "full") -> pd.DataFrame | None:
    """
    Dropout probabilities + risk category for each row of df.
    For the UCI data we use OUT-OF-FOLD probabilities (every student was scored by a
    model that never saw them during training). For uploaded data the saved model is used.
    """
    t = get_thresholds()
    if is_uci:
        oof = prediction.load_oof_predictions(kind)
        if oof is None or len(oof) != len(df):
            return None
        out = oof.set_index(df.index)[["p_dropout", "p_enrolled", "p_graduate", "predicted_status"]].copy()
    else:
        bundle = get_bundle(kind)
        if bundle is None:
            return None
        try:
            out = prediction.predict_dropout(df, bundle, t)
        except ValueError:
            return None
    out["risk_category"] = [prediction.risk_category(p, t) for p in out["p_dropout"]]
    return out
