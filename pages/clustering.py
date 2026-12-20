"""Student Clustering - K-Means groups of students with similar academic profiles."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from src import clustering as cl, ui
from src.codebook import label

ui.page_header("Student Clustering", "K-Means groups students with similar academic characteristics",
               "Unsupervised learning")
df, source, is_uci = ui.get_dropout_data()
ui.source_banner(source, is_uci)

features = st.multiselect("Clustering features (academic characteristics)", cl.CLUSTER_FEATURES + [
    "overall_approval_rate", "total_enrolled", "age_at_enrollment"], default=cl.CLUSTER_FEATURES,
    format_func=label, key="cl_features")
if len(features) < 2:
    st.warning("Choose at least two features.")
    st.stop()


@st.cache_data(show_spinner="Evaluating k = 2 … 10 (elbow and silhouette) ...")
def _k_scores(data: pd.DataFrame, feats: tuple) -> pd.DataFrame:
    X, _ = cl.scale_features(data, list(feats))
    return cl.evaluate_k_range(X)


@st.cache_data(show_spinner="Fitting K-Means ...")
def _fit(data: pd.DataFrame, k: int, feats: tuple):
    r = cl.fit_clusters(data, k, list(feats))
    del r["model"], r["scaler"]          # fitted objects are not needed for display (and not cacheable data)
    return r


scores = _k_scores(df, tuple(features))
suggested = cl.suggest_k(scores)

c1, c2 = st.columns(2)
with c1:
    fig = go.Figure(go.Scatter(x=scores["k"], y=scores["inertia"], mode="lines+markers", line=dict(width=2),
                               marker=dict(size=9, color=config.BLUE), name="Inertia"))
    fig.add_vline(x=suggested, line_dash="dash", line_color=config.TEXT_MUTED, annotation_text=f"suggested k={suggested}")
    fig.update_layout(title="Elbow method (within-cluster sum of squares)", xaxis_title="Number of clusters k",
                      yaxis_title="Inertia")
    ui.show(fig, 320)
with c2:
    fig = go.Figure(go.Scatter(x=scores["k"], y=scores["silhouette"], mode="lines+markers", line=dict(width=2),
                               marker=dict(size=9, color=config.CATEGORICAL[1]), name="Silhouette"))
    fig.add_vline(x=suggested, line_dash="dash", line_color=config.TEXT_MUTED)
    fig.update_layout(title="Silhouette score (higher = better separated)", xaxis_title="Number of clusters k",
                      yaxis_title="Silhouette")
    ui.show(fig, 320)

best_any = int(scores.loc[scores["silhouette"].idxmax(), "k"])
ui.insight(f"Suggested <b>k = {suggested}</b>: the highest silhouette score between 3 and 6 "
           f"({scores.set_index('k').loc[suggested, 'silhouette']:.3f}). "
           + (f"k = {best_any} has the highest silhouette overall, but it mostly separates students with and without "
              "graded units, which is too coarse to plan support. " if best_any not in range(3, 7) else "")
           + "The elbow curve flattens around the same region.")
k = st.slider("Number of clusters (k)", 2, 6, suggested, key="cl_k")
res = _fit(df, k, tuple(features))
data, profile = res["data"], res["profile"]
names = profile.index.tolist()
palette = {n: config.CATEGORICAL[i] for i, n in enumerate(names)}

c1, c2 = st.columns([1.4, 1])
with c1:
    sample = data.sample(min(2500, len(data)), random_state=1)
    fig = px.scatter(sample, x="pc1", y="pc2", color="cluster_name", opacity=0.65, color_discrete_map=palette,
                     category_orders={"cluster_name": names},
                     hover_data={f: ":.2f" for f in features} | {"target": True, "pc1": False, "pc2": False},
                     labels={"pc1": f"PC1 ({100 * res['pca_explained'][0]:.0f}% of variance)",
                             "pc2": f"PC2 ({100 * res['pca_explained'][1]:.0f}% of variance)"},
                     title=f"Students projected on two principal components (k = {k})")
    fig.update_traces(marker=dict(size=7, line=dict(width=0.5, color="white")))
    ui.show(fig, 480)
with c2:
    fig = px.bar(profile.reset_index(), x="students", y="cluster_name", orientation="h", color="cluster_name",
                 color_discrete_map=palette, text=profile["share_pct"].round(1).astype(str).values + "%",
                 labels={"students": "Students", "cluster_name": ""}, title="Cluster sizes")
    fig.update_layout(showlegend=False)
    fig.update_yaxes(categoryorder="array", categoryarray=names[::-1])
    ui.show(fig, 230)
    if "dropout_rate_pct" in profile.columns:
        out = profile[["dropout_rate_pct", "enrolled_rate_pct", "graduate_rate_pct"]].reset_index().melt(
            id_vars="cluster_name", var_name="status", value_name="pct")
        out["status"] = out["status"].str.replace("_rate_pct", "").str.capitalize()
        fig = px.bar(out, x="pct", y="cluster_name", color="status", orientation="h",
                     color_discrete_map=config.STATUS_COLORS, category_orders={"status": ui.STATUS_ORDER},
                     labels={"pct": "% of cluster", "cluster_name": ""}, title="Actual outcomes per cluster")
        fig.update_yaxes(categoryorder="array", categoryarray=names[::-1])
        ui.show(fig, 240)

ui.section("Cluster summary statistics", "Mean value of each feature inside each cluster")
show = profile.copy()
show.columns = [label(c) if c in features else c for c in show.columns]
st.dataframe(show.round(2), width="stretch")

z = res["centroids_z"].loc[names, features]
fig = go.Figure(go.Heatmap(z=z.values, x=[label(f) for f in features], y=names, colorscale=config.DIVERGING,
                           zmid=0, text=z.round(2).values, texttemplate="%{text}",
                           hovertemplate="%{y}<br>%{x}: %{z:.2f} SD from mean<extra></extra>"))
fig.update_layout(title="Cluster centroids (standard deviations from the overall mean)")
fig.update_yaxes(autorange="reversed")
ui.show(fig, 320)

ui.section("What characterises each cluster", "Names come from the ranking of each cluster's average standardised "
           "academic score – not chosen by hand")
overall = data[features].mean()
for name in names:
    row = profile.loc[name]
    st.markdown(f"**{name}** · {int(row['students']):,} students ({row['share_pct']:.1f}%) · composite score "
                f"{row['composite_z']:+.2f} SD")
    st.caption(cl.describe_cluster(row, overall, features))
ui.insight(f"Silhouette of this solution: {res['silhouette']:.3f}. The dropout/graduate rates are shown only to "
           "check the groups afterwards – outcomes were never used to build the clusters.")
