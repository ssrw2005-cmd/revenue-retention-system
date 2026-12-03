"""M5c RFM Segmentation: Quintile RFM scores (1-5) and K-Means behavioral clustering."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEGMENT_NAMES_ORDERED = ["Hibernating", "At risk", "Potential", "Loyal", "Champions"]


def _safe_qcut(series: pd.Series, q: int = 5, reverse: bool = False) -> pd.Series:
    ranks = series.rank(method="first")
    labels = list(range(q, 0, -1)) if reverse else list(range(1, q + 1))
    return pd.qcut(ranks, q=q, labels=labels).astype(int)


def compute_rfm_segments(
    fact: pd.DataFrame,
    cutoff: str | pd.Timestamp | None = None,
    n_clusters: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    df = fact.copy()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    if cutoff is not None:
        T = pd.Timestamp(cutoff)
        df = df[df["invoice_date"] <= T]
    else:
        T = df["invoice_date"].max()

    sales = df[(df["is_cancellation"] == 0) & df["customer_id"].notna()].copy()
    sales["customer_id"] = sales["customer_id"].astype(int)

    rfm = (
        sales.groupby("customer_id", as_index=False)
        .agg(
            last_purchase=("invoice_date", "max"),
            frequency=("invoice_no", "nunique"),
            monetary=("revenue", "sum"),
        )
    )
    rfm["recency"] = (T - rfm["last_purchase"]).dt.days.clip(lower=0)
    rfm["monetary"] = rfm["monetary"].clip(lower=0.01)

    rfm["r_score"] = _safe_qcut(rfm["recency"], q=5, reverse=True)
    rfm["f_score"] = _safe_qcut(rfm["frequency"], q=5, reverse=False)
    rfm["m_score"] = _safe_qcut(rfm["monetary"], q=5, reverse=False)
    rfm["rfm_score"] = rfm["r_score"] + rfm["f_score"] + rfm["m_score"]

    # K-Means on log-transformed standardized RFM
    X = np.column_stack([
        np.log1p(rfm["recency"].values),
        np.log1p(rfm["frequency"].values),
        np.log1p(rfm["monetary"].values),
    ])
    X_scaled = StandardScaler().fit_transform(X)
    k = min(n_clusters, max(2, len(rfm) // 10))
    km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
    rfm["cluster"] = km.fit_predict(X_scaled)
    sil = float(silhouette_score(X_scaled, rfm["cluster"])) if len(rfm) > k else 0.0

    # Map clusters to interpretable labels ordered by composite value (monetary + frequency - recency)
    cluster_rank = (
        rfm.groupby("cluster")
        .agg(avg_rfm=("rfm_score", "mean"), avg_m=("monetary", "mean"))
        .sort_values(["avg_rfm", "avg_m"])
        .index.tolist()
    )
    names = SEGMENT_NAMES_ORDERED[-k:] if k <= len(SEGMENT_NAMES_ORDERED) else [f"Segment {i+1}" for i in range(k)]
    label_map = {cid: names[i] for i, cid in enumerate(cluster_rank)}
    rfm["rfm_segment"] = rfm["cluster"].map(label_map)

    total_rev = rfm["monetary"].sum()
    profile = (
        rfm.groupby("rfm_segment", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            avg_recency_days=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            total_revenue=("monetary", "sum"),
        )
    )
    profile["revenue_share_pct"] = (profile["total_revenue"] / max(total_rev, 1e-8) * 100.0).round(2)
    profile = profile.sort_values("total_revenue", ascending=False).reset_index(drop=True)

    return rfm, profile, round(sil, 4)
