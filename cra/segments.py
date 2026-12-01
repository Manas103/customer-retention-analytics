"""Customer segmentation on log RFM: k-means with k chosen by silhouette, a Gaussian mixture by BIC
as a second opinion, and segment profiles in business terms."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

SEED = 7


def rfm_matrix(rfm: pd.DataFrame) -> np.ndarray:
    x = np.column_stack([
        np.log1p(rfm["recency_days"].to_numpy(float)),
        np.log1p(rfm["frequency"].to_numpy(float)),
        np.log1p(np.clip(rfm["monetary"].to_numpy(float), 0, None)),
    ])
    return StandardScaler().fit_transform(x)


def choose_k(x: np.ndarray, ks=range(2, 11)) -> pd.DataFrame:
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(x)
        gm = GaussianMixture(n_components=k, covariance_type="full", n_init=3, random_state=SEED).fit(x)
        rows.append({"k": k, "silhouette": silhouette_score(x, km.labels_), "inertia": km.inertia_,
                     "gmm_bic": gm.bic(x)})
    return pd.DataFrame(rows)


def name_segment(recency: float, frequency: float, monetary_rank: float) -> str:
    """Plain-language name from a segment's median recency (days), median orders and the rank of its
    median spend among segments (0 = lowest, 1 = highest)."""
    when = "active" if recency <= 60 else ("cooling" if recency <= 180 else "lapsed")
    how_often = "frequent" if frequency >= 8 else ("repeat" if frequency >= 3 else "one-or-two-order")
    value = "high-value " if monetary_rank >= 0.99 else ""
    return f"{value}{when} {how_often}"


def profile(rfm: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    d = rfm.assign(segment=labels)
    total_rev = d["monetary"].sum()
    g = d.groupby("segment").agg(customers=("customer_id", "size"), median_recency_days=("recency_days", "median"),
                                 median_orders=("frequency", "median"), median_revenue=("monetary", "median"),
                                 revenue=("monetary", "sum"))
    g["customer_share"] = g["customers"] / len(d)
    g["revenue_share"] = g["revenue"] / total_rev
    rank = g["median_revenue"].rank(pct=True)
    g["name"] = [name_segment(r.median_recency_days, r.median_orders, rank[i]) for i, r in g.iterrows()]
    return g.sort_values("revenue", ascending=False).reset_index()
