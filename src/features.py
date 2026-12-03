"""M4 Features: Leakage-free temporal snapshots, behavioral features, and churn labels."""
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "recency_days",
    "n_orders",
    "orders_90d",
    "total_revenue",
    "avg_order_value",
    "revenue_trend",
    "mean_gap_days",
    "std_gap_days",
    "gap_ratio",
    "tenure_days",
    "avg_items_per_order",
    "n_unique_products",
    "cancel_rate",
    "is_uk",
    "weekend_share",
]


def build_snapshot(
    fact: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    churn_days: int = 90,
    active_days: int = 180,
    winsor_quantile: float = 0.995,
    include_label: bool = True,
) -> pd.DataFrame:
    """Construct leakage-free customer features at cut-off T and optional 90-day churn label."""
    T = pd.Timestamp(cutoff)
    df = fact.copy()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])

    # Strictly <= T for all features
    hist = df[(df["invoice_date"] <= T) & df["customer_id"].notna()].copy()
    hist["customer_id"] = hist["customer_id"].astype(int)
    sales = hist[hist["is_cancellation"] == 0].copy()

    if sales.empty:
        return pd.DataFrame(columns=["customer_id", "snapshot_date"] + FEATURE_COLUMNS + (["churn"] if include_label else []))

    orders = (
        sales.groupby(["customer_id", "invoice_no"], as_index=False)
        .agg(
            date=("invoice_date", "max"),
            value=("revenue", "sum"),
            items=("quantity", "sum"),
            is_uk=("country", lambda s: int((s == "United Kingdom").any())),
        )
        .sort_values(["customer_id", "date"])
    )
    orders["gap"] = orders.groupby("customer_id")["date"].diff().dt.days
    orders["is_weekend"] = (orders["date"].dt.dayofweek >= 5).astype(int)

    g = orders.groupby("customer_id")
    feat = pd.DataFrame({
        "recency_days": (T - g["date"].max()).dt.days,
        "n_orders": g.size(),
        "total_revenue": g["value"].sum(),
        "avg_order_value": g["value"].mean(),
        "tenure_days": (T - g["date"].min()).dt.days,
        "mean_gap_days": g["gap"].mean(),
        "std_gap_days": g["gap"].std(),
        "avg_items_per_order": g["items"].mean(),
        "is_uk": g["is_uk"].max(),
        "weekend_share": g["is_weekend"].mean(),
    })

    # Rhythm: gap_ratio = recency_days / mean_gap_days
    mg = feat["mean_gap_days"].replace(0, np.nan)
    feat["gap_ratio"] = feat["recency_days"] / mg

    # Recent 90d vs prior 90d trend
    t_90 = T - pd.Timedelta(days=90)
    t_180 = T - pd.Timedelta(days=180)
    recent_orders = orders[orders["date"] > t_90]
    prior_orders = orders[(orders["date"] > t_180) & (orders["date"] <= t_90)]

    feat["orders_90d"] = recent_orders.groupby("customer_id").size().reindex(feat.index, fill_value=0)
    rev_recent = recent_orders.groupby("customer_id")["value"].sum().reindex(feat.index, fill_value=0.0)
    rev_prior = prior_orders.groupby("customer_id")["value"].sum().reindex(feat.index, fill_value=0.0)
    feat["revenue_trend"] = (rev_recent + 1.0) / (rev_prior + 1.0)

    # Basket variety and return/cancel rate
    feat["n_unique_products"] = sales.groupby("customer_id")["stock_code"].nunique().reindex(feat.index, fill_value=0)
    total_lines = hist.groupby("customer_id").size().reindex(feat.index, fill_value=1)
    cancel_lines = hist.groupby("customer_id")["is_cancellation"].sum().reindex(feat.index, fill_value=0)
    feat["cancel_rate"] = cancel_lines / total_lines

    # Active base filter: at least one purchase in the 180 days before T
    feat = feat[feat["recency_days"] <= active_days].copy()

    # R8: Winsorise extreme monetary features at 99.5th percentile
    if len(feat) > 10 and 0 < winsor_quantile < 1:
        for col in ("total_revenue", "avg_order_value"):
            cap = feat[col].quantile(winsor_quantile)
            feat[col] = feat[col].clip(upper=cap)

    if include_label:
        end = T + pd.Timedelta(days=churn_days)
        future = df[(df["invoice_date"] > T) & (df["invoice_date"] <= end) & (df["is_cancellation"] == 0)]
        bought_later = set(future["customer_id"].dropna().astype(int).unique())
        feat["churn"] = (~feat.index.isin(bought_later)).astype(int)

    feat["snapshot_date"] = T.strftime("%Y-%m-%d")
    return feat.reset_index()


def build_stacked_training_snapshots(
    fact: pd.DataFrame,
    cutoffs: list[str],
    churn_days: int = 90,
    active_days: int = 180,
    winsor_quantile: float = 0.995,
) -> pd.DataFrame:
    frames = []
    for c in cutoffs:
        snap = build_snapshot(
            fact,
            cutoff=c,
            churn_days=churn_days,
            active_days=active_days,
            winsor_quantile=winsor_quantile,
            include_label=True,
        )
        if not snap.empty:
            frames.append(snap)
    if not frames:
        raise ValueError("No training snapshots could be constructed from the provided cutoffs.")
    return pd.concat(frames, ignore_index=True)
