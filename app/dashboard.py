"""M8 Dashboard: Interactive 6-page Streamlit Revenue Intelligence & Customer Retention App."""
import json
from pathlib import Path
import sqlite3
import sys

# Ensure project root is on sys.path when launched via `streamlit run app/dashboard.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config_loader import load_config
from src.decision import simulate_campaign

st.set_page_config(
    page_title="Revenue Intelligence & Retention System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle executive styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="metric-container"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def ensure_artifacts_ready(cfg: dict) -> bool:
    meta_path = ROOT / cfg["paths"]["artifacts_dir"] / "pipeline_metadata.json"
    db_path = ROOT / cfg["paths"]["database"]
    if not meta_path.exists() or not db_path.exists():
        from run_pipeline import run_pipeline
        with st.spinner("First launch detected — running batch analytics pipeline..."):
            run_pipeline(str(ROOT / "config.yaml"), use_sample_if_missing=True)
    return True


@st.cache_data(show_spinner=False)
def load_all_data(cfg: dict) -> dict:
    art = ROOT / cfg["paths"]["artifacts_dir"]
    db_path = ROOT / cfg["paths"]["database"]

    with open(art / "pipeline_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    with sqlite3.connect(db_path) as conn:
        scores = pd.read_sql_query("SELECT * FROM customer_scores", conn)
        dim_cust = pd.read_sql_query("SELECT * FROM dim_customer", conn)

    scores = scores.merge(dim_cust[["customer_id", "country", "first_purchase_date", "last_purchase_date"]], on="customer_id", how="left")

    return {
        "meta": meta,
        "scores": scores,
        "kpi_monthly": pd.read_csv(art / "kpi_monthly.csv"),
        "kpi_country": pd.read_csv(art / "kpi_country.csv"),
        "kpi_product": pd.read_csv(art / "kpi_product.csv"),
        "fc_metrics": pd.read_csv(art / "forecast_metrics.csv"),
        "fc_history": pd.read_csv(art / "forecast_history.csv"),
        "fc_future": pd.read_csv(art / "forecast_future.csv"),
        "rfm_profile": pd.read_csv(art / "rfm_profile.csv"),
        "rfm_customers": pd.read_csv(art / "rfm_customers.csv"),
        "churn_metrics": pd.read_csv(art / "churn_metrics.csv"),
        "feature_importance": pd.read_csv(art / "feature_importance.csv"),
        "strategy_comparison": pd.read_csv(art / "strategy_comparison.csv"),
    }


cfg = load_config(str(ROOT / "config.yaml"))
ensure_artifacts_ready(cfg)
data = load_all_data(cfg)
meta = data["meta"]
scores_df = data["scores"]

# Sidebar navigation
st.sidebar.title("Revenue Intelligence")
st.sidebar.caption("& Customer Retention System")
page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Revenue & Forecast",
        "RFM Segments",
        "Customer 360",
        "Retention Planner",
        "Model Performance",
    ],
)

st.sidebar.divider()
st.sidebar.markdown(f"**Snapshot Date:** `{meta['snapshot_date']}`")
st.sidebar.markdown(f"**Selected Churn Model:** `{meta['best_churn_model']}`")
st.sidebar.markdown(f"**Active Test Base:** `{meta['active_test_customers']:,}`")

countries = ["All"] + sorted(scores_df["country"].dropna().unique().tolist())
selected_country = st.sidebar.selectbox("Country Filter", countries)
filtered_scores = scores_df if selected_country == "All" else scores_df[scores_df["country"] == selected_country]

# ---------------------------------------------------------------------------
# PAGE 1: OVERVIEW
# ---------------------------------------------------------------------------
if page == "Overview":
    st.title("Executive Overview — Revenue & Customer Health")
    st.caption("Source: SQLite Star Schema (Online Retail II) | Automated Batch Pipeline")

    h = meta["headline_kpis"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Net Revenue (24m)", f"£{h['net_revenue']:,.2f}", f"{meta['cleaning']['clean_invoices']:,} invoices")
    c2.metric("Active Customers", f"{h['active_customers']:,}", f"{meta['active_test_customers']:,} in test base")
    c3.metric("Avg. Order Value", f"£{h['avg_order_value']:,.2f}")
    c4.metric("Repeat-Purchase Rate", f"{h['repeat_purchase_rate']*100:.1f}%", f"{meta['test_churn_rate']*100:.1f}% 90-day churn")

    col_left, col_right = st.columns([3, 2])
    with col_left:
        monthly = data["kpi_monthly"]
        fig = px.area(
            monthly,
            x="month",
            y="net_revenue",
            title="Monthly Net Revenue Trend (£)",
            labels={"month": "Month", "net_revenue": "Net Revenue (£)"},
            markers=True,
        )
        fig.update_traces(line_color="#2563EB", fillcolor="rgba(37, 99, 235, 0.12)")
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        prof = data["rfm_profile"]
        fig2 = px.bar(
            prof,
            x="revenue_share_pct",
            y="rfm_segment",
            orientation="h",
            title="Revenue Share by RFM Segment (%)",
            text="revenue_share_pct",
            color="rfm_segment",
            color_discrete_sequence=["#0D9488", "#2563EB", "#EAB308", "#EA580C", "#94A3B8"],
        )
        fig2.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig2.update_layout(showlegend=False, height=380, yaxis=dict(categoryorder="total ascending"), margin=dict(l=10, r=20, t=40, b=10))
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Data Quality & Warehouse Summary")
    q1, q2, q3, q4 = st.columns(4)
    cl = meta["cleaning"]
    q1.metric("Raw Rows", f"{cl['raw_rows']:,}")
    q2.metric("Clean Fact Rows", f"{cl['clean_rows']:,}")
    q3.metric("Duplicates Removed (R1)", f"{cl['r1_duplicates_removed']:,}")
    q4.metric("Cancellations Flagged (R3)", f"{cl['r3_cancellations_flagged']:,}")

# ---------------------------------------------------------------------------
# PAGE 2: REVENUE & FORECAST
# ---------------------------------------------------------------------------
elif page == "Revenue & Forecast":
    st.title("Revenue Intelligence & Weekly Forecast")
    st.caption(f"Best backtested model: {meta['best_forecast_model']}")

    hist = data["fc_history"]
    fut = data["fc_future"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["week_start"], y=hist["actual_revenue"], mode="lines+markers", name="Observed Weekly Revenue", line=dict(color="#1E3A8A", width=2)))
    fig.add_trace(go.Scatter(x=fut["week_start"], y=fut["forecast"], mode="lines+markers", name="Holt-Winters Forecast", line=dict(color="#EA580C", width=2, dash="dash")))
    fig.add_trace(go.Scatter(
        x=list(fut["week_start"]) + list(fut["week_start"])[::-1],
        y=list(fut["upper_95"]) + list(fut["lower_95"])[::-1],
        fill="toself",
        fillcolor="rgba(234, 88, 12, 0.16)",
        line=dict(color="rgba(255,255,255,0)"),
        name="95% Prediction Interval",
    ))
    fig.update_layout(title="Weekly Net Revenue with 12-Week Forecast & 95% Prediction Interval", xaxis_title="Week", yaxis_title="Net Revenue (£)", height=420)
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Forecast Accuracy Comparison")
        st.dataframe(data["fc_metrics"], use_container_width=True, hide_index=True)
    with c2:
        st.subheader("Top Countries by Net Revenue")
        st.dataframe(data["kpi_country"].head(10), use_container_width=True, hide_index=True)

    st.subheader("Top Products by Gross Revenue")
    st.dataframe(data["kpi_product"].head(15), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# PAGE 3: RFM SEGMENTS
# ---------------------------------------------------------------------------
elif page == "RFM Segments":
    st.title("Behavioral RFM Segmentation (K-Means)")
    st.caption(f"Clustering silhouette score: {meta['rfm_silhouette']:.3f} | CLV Method: {meta['clv_meta']['method']}")

    prof = data["rfm_profile"]
    st.dataframe(prof, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_m = px.bar(
            prof,
            x="rfm_segment",
            y="total_revenue",
            color="rfm_segment",
            title="Total Revenue by Segment (£)",
            labels={"rfm_segment": "Segment", "total_revenue": "Total Revenue (£)"},
        )
        fig_m.update_layout(showlegend=False)
        st.plotly_chart(fig_m, use_container_width=True)

    with c2:
        rfm_c = data["rfm_customers"]
        fig_s = px.scatter(
            rfm_c,
            x="recency",
            y="monetary",
            size="frequency",
            color="rfm_segment",
            log_y=True,
            title="Recency vs. Monetary Value (Bubble Size = Frequency)",
            labels={"recency": "Recency (Days)", "monetary": "Monetary Spend (£, log)"},
        )
        st.plotly_chart(fig_s, use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE 4: CUSTOMER 360
# ---------------------------------------------------------------------------
elif page == "Customer 360":
    st.title("Customer 360 — Individual Risk, CLV & Explainability")

    cust_ids = sorted(filtered_scores["customer_id"].unique().tolist())
    if not cust_ids:
        st.warning("No customers match the selected country filter.")
    else:
        chosen_id = st.selectbox("Select Customer ID", cust_ids)
        row = filtered_scores[filtered_scores["customer_id"] == chosen_id].iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Calibrated Churn Risk", f"{row['churn_probability']*100:.1f}%")
        k2.metric("12-Month CLV", f"£{row['clv_12m']:,.2f}")
        k3.metric("Expected Retention Value", f"£{row['erv']:,.2f}")
        k4.metric("Priority Class", str(row["priority_class"]))

        st.info(f"**Recommended Action:** {row['recommended_action']}")
        st.markdown(f"**RFM Segment:** `{row['rfm_segment']}` (R={row['r_score']}, F={row['f_score']}, M={row['m_score']}) | **Country:** `{row['country']}`")
        st.markdown(f"**Top Churn Drivers (Local Explanation):** `{row['top_drivers']}`")

        st.subheader("Retention Priority Matrix (Churn Probability vs. 12-Month CLV)")
        plot_df = filtered_scores[filtered_scores["clv_12m"] > 0].copy()
        fig = px.scatter(
            plot_df,
            x="churn_probability",
            y="clv_12m",
            color="priority_class",
            hover_data=["customer_id", "rfm_segment", "erv", "recommended_action"],
            log_y=True,
            color_discrete_map={
                "Save now": "#DC2626",
                "Nurture": "#0D9488",
                "Low-cost win-back": "#EAB308",
                "Monitor": "#64748B",
            },
            labels={"churn_probability": "Calibrated Churn Probability", "clv_12m": "Estimated 12-Month CLV (£, log)"},
        )
        fig.add_vline(x=0.50, line_dash="dash", line_color="#334155")
        fig.add_hline(y=float(plot_df["clv_12m"].median()), line_dash="dash", line_color="#334155")
        fig.add_trace(go.Scatter(
            x=[row["churn_probability"]],
            y=[max(row["clv_12m"], 1.0)],
            mode="markers",
            marker=dict(size=16, color="black", symbol="star"),
            name=f"Selected Customer ({chosen_id})",
        ))
        fig.update_layout(height=440)
        st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# PAGE 5: RETENTION PLANNER
# ---------------------------------------------------------------------------
elif page == "Retention Planner":
    st.title("Retention Planner — Budget-Constrained Targeting Simulator")
    st.caption("Ranking Metric: Expected Retention Value (ERV = p_churn × CLV_12m × s − c)")

    dec_cfg = cfg["decision"]
    c1, c2, c3, c4 = st.columns(4)
    budget = c1.slider("Campaign Budget (£)", 150.0, 10000.0, float(dec_cfg["default_budget"]), step=50.0)
    cost = c2.slider("Cost per Contact (£)", 1.0, 50.0, float(dec_cfg["cost_per_contact"]), step=1.0)
    success_rate = c3.slider("Assumed Success Rate (s)", 0.05, 0.50, float(dec_cfg["success_rate"]), step=0.01)
    min_prob = c4.slider("Min. Churn Probability", 0.0, 0.90, 0.30, step=0.05)

    sim = simulate_campaign(filtered_scores, budget=budget, cost_per_contact=cost, success_rate=success_rate, min_churn_prob=min_prob)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Customers Targeted", f"{sim['customers_targeted']:,}", f"Spend: £{sim['budget_spent']:,.2f}")
    m2.metric("Revenue at Risk Covered", f"£{sim['revenue_at_risk_covered']:,.2f}")
    m3.metric("Net Expected Value", f"£{sim['net_expected_value']:,.2f}")
    m4.metric("Projected ROI", f"{sim['projected_roi']:.1f}x")

    st.subheader("Top Prioritised Retention Targets")
    display_cols = [
        "customer_id", "churn_probability", "clv_12m", "sim_erv",
        "rfm_segment", "priority_class", "recommended_action", "top_drivers",
    ]
    st.dataframe(sim["targets"][display_cols].head(50), use_container_width=True, hide_index=True)

    csv_bytes = sim["targets"][display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Target List (.CSV)",
        data=csv_bytes,
        file_name=f"retention_targets_{meta['snapshot_date']}.csv",
        mime="text/csv",
    )

    st.subheader("Strategy Comparison at Equal Budget (Top 10%)")
    st.dataframe(data["strategy_comparison"], use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# PAGE 6: MODEL PERFORMANCE
# ---------------------------------------------------------------------------
elif page == "Model Performance":
    st.title("Churn Model Performance, Calibration & Explainability")
    st.caption(f"Leakage-free temporal evaluation | Test Snapshot: {meta['snapshot_date']} | Base Churn Rate: {meta['test_churn_rate']*100:.1f}%")

    st.subheader("Test-Set Metrics Comparison")
    st.dataframe(data["churn_metrics"], use_container_width=True, hide_index=True)

    curves = meta["curves"]
    c1, c2 = st.columns(2)
    with c1:
        fig_roc = go.Figure()
        for name, d in curves["roc"].items():
            fig_roc.add_trace(go.Scatter(x=d["fpr"], y=d["tpr"], mode="lines", name=name))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(dash="dash", color="gray")))
        fig_roc.update_layout(title="ROC Curves", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=360)
        st.plotly_chart(fig_roc, use_container_width=True)

    with c2:
        fig_pr = go.Figure()
        for name, d in curves["pr"].items():
            fig_pr.add_trace(go.Scatter(x=d["recall"], y=d["precision"], mode="lines", name=name))
        fig_pr.add_hline(y=curves["base_churn_rate"], line_dash="dash", line_color="gray", annotation_text="Base rate")
        fig_pr.update_layout(title="Precision-Recall Curves", xaxis_title="Recall", yaxis_title="Precision", height=360)
        st.plotly_chart(fig_pr, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig_cal = go.Figure()
        for name, d in curves["calibration"].items():
            fig_cal.add_trace(go.Scatter(x=d["mean_pred"], y=d["obs_rate"], mode="lines+markers", name=name))
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect Calibration", line=dict(dash="dash", color="gray")))
        fig_cal.update_layout(title="Reliability (Calibration) Curves", xaxis_title="Mean Predicted Probability", yaxis_title="Observed Churn Rate", height=360)
        st.plotly_chart(fig_cal, use_container_width=True)

    with c4:
        imp = data["feature_importance"].head(10)
        fig_imp = px.bar(
            imp,
            x="importance",
            y="feature",
            orientation="h",
            title=f"Global Feature Importance ({meta['best_churn_model']})",
            labels={"importance": "Mean |SHAP| / Importance", "feature": "Feature"},
        )
        fig_imp.update_layout(yaxis=dict(categoryorder="total ascending"), height=360)
        st.plotly_chart(fig_imp, use_container_width=True)

    fig_gains = go.Figure()
    for name, d in curves["gains"].items():
        fig_gains.add_trace(go.Scatter(x=d["contacted_frac"], y=d["churners_reached"], mode="lines", name=name))
    fig_gains.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Targeting", line=dict(dash="dash", color="gray")))
    fig_gains.update_layout(title="Cumulative Gains Curve", xaxis_title="Share of Customers Contacted", yaxis_title="Share of Churners Reached", height=360)
    st.plotly_chart(fig_gains, use_container_width=True)
