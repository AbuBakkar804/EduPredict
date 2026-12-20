"""
clustering.py - K-Means grouping of students by academic characteristics.

Steps
  1. Choose academic features (admission grade, prior grade, semester grades,
     semester approval rates).
  2. Standardise them (K-Means uses Euclidean distance, so features on larger
     scales would otherwise dominate).
  3. Try k = 2..10: record inertia (elbow method) and silhouette score.
  4. Suggest k: the k with the highest silhouette in 3..6. k = 2 is excluded from the
     suggestion because it only separates "has results / has no results" and is too
     coarse for planning support; the full silhouette curve is still shown.
  5. Fit the final model, project to 2-D with PCA for plotting.
  6. Name clusters FROM THEIR STATISTICS: each cluster gets a composite academic
     score (mean of its standardised centroid). Clusters are ranked by this score
     and named from best to worst. The dropout rate per cluster is reported
     afterwards as an external check - the target is never used to form clusters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import config
from src.codebook import label

CLUSTER_FEATURES = [
    "admission_grade", "previous_qualification_grade",
    "cu1_grade", "cu2_grade", "cu1_approval_rate", "cu2_approval_rate",
]

NAMES_BY_K = {
    2: ["High Performing Students", "Academically At-Risk Students"],
    3: ["High Performing Students", "Average Performing Students", "Academically At-Risk Students"],
    4: ["High Performing Students", "Average Performing Students",
        "Students Requiring Additional Support", "Academically At-Risk Students"],
    5: ["High Performing Students", "Above-Average Students", "Average Performing Students",
        "Students Requiring Additional Support", "Academically At-Risk Students"],
    6: ["High Performing Students", "Above-Average Students", "Average Performing Students",
        "Below-Average Students", "Students Requiring Additional Support", "Academically At-Risk Students"],
}


def scale_features(df: pd.DataFrame, features=CLUSTER_FEATURES):
    scaler = StandardScaler()
    return scaler.fit_transform(df[features].astype(float)), scaler


def evaluate_k_range(X: np.ndarray, k_min: int = 2, k_max: int = 10, sample: int = 3000) -> pd.DataFrame:
    """Inertia and silhouette for each k (silhouette on a random sample for speed)."""
    rng = np.random.RandomState(config.RANDOM_STATE)
    idx = rng.choice(len(X), size=min(sample, len(X)), replace=False)
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE).fit(X)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(X[idx], km.labels_[idx])})
    return pd.DataFrame(rows)


def suggest_k(scores: pd.DataFrame, k_low: int = 3, k_high: int = 6) -> int:
    window = scores[(scores["k"] >= k_low) & (scores["k"] <= k_high)]
    return int(window.loc[window["silhouette"].idxmax(), "k"])


def fit_clusters(df: pd.DataFrame, k: int, features=CLUSTER_FEATURES) -> dict:
    """Fit K-Means and return labelled results, profiles and a 2-D PCA projection."""
    X, scaler = scale_features(df, features)
    km = KMeans(n_clusters=k, n_init=20, random_state=config.RANDOM_STATE).fit(X)
    pca = PCA(n_components=2, random_state=config.RANDOM_STATE)
    coords = pca.fit_transform(X)

    centroids_z = pd.DataFrame(km.cluster_centers_, columns=features)
    composite = centroids_z.mean(axis=1)                      # higher = academically stronger
    order = composite.sort_values(ascending=False).index.tolist()
    names = NAMES_BY_K.get(k, [f"Group {i + 1}" for i in range(k)])
    name_of = {cluster: names[rank] if rank < len(names) else f"Group {rank + 1}"
               for rank, cluster in enumerate(order)}

    result = df.copy()
    result["cluster"] = km.labels_
    result["cluster_name"] = result["cluster"].map(name_of)
    result["pc1"], result["pc2"] = coords[:, 0], coords[:, 1]

    profile = result.groupby("cluster_name")[features].mean()
    profile["students"] = result.groupby("cluster_name").size()
    profile["share_pct"] = 100 * profile["students"] / len(result)
    if "target" in result.columns:
        for status in ("Dropout", "Enrolled", "Graduate"):
            profile[f"{status.lower()}_rate_pct"] = result.groupby("cluster_name")["target"].apply(
                lambda s, st=status: 100 * (s == st).mean())
    profile["composite_z"] = [composite[[c for c, n in name_of.items() if n == idx][0]] for idx in profile.index]
    profile = profile.sort_values("composite_z", ascending=False)

    return {
        "data": result, "profile": profile, "centroids_z": centroids_z.rename(index=name_of),
        "pca_explained": pca.explained_variance_ratio_.tolist(), "model": km, "scaler": scaler,
        "features": features, "silhouette": float(silhouette_score(X, km.labels_, sample_size=min(3000, len(X)),
                                                                     random_state=config.RANDOM_STATE)),
    }


def describe_cluster(profile_row: pd.Series, overall: pd.Series, features=CLUSTER_FEATURES) -> str:
    """Plain-language description built from the cluster's own averages."""
    parts = []
    for f in features:
        diff = profile_row[f] - overall[f]
        rel = diff / overall[f] if overall[f] else 0
        if abs(rel) < 0.05:
            word = "about average"
        elif rel > 0:
            word = "above average"
        else:
            word = "below average"
        fmt = f"{profile_row[f]:.0%}" if "rate" in f else f"{profile_row[f]:.1f}"
        parts.append(f"{label(f).lower()} {fmt} ({word})")
    text = "; ".join(parts) + "."
    if "dropout_rate_pct" in profile_row:
        text += f" Observed dropout rate in this group: {profile_row['dropout_rate_pct']:.1f}%."
    return text[0].upper() + text[1:]
