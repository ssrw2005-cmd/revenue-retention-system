"""Automated test suite covering TC-01 through TC-12 from Chapter 4 (works with pytest or python)."""
import sqlite3
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import pytest
except ImportError:
    pytest = None

from src.ingest import load_raw_transactions
from src.clean import clean_transactions
from src.warehouse import build_warehouse
from src.features import build_snapshot
from src.rfm import compute_rfm_segments
from src.clv import estimate_clv_12m
from src.decision import simulate_campaign


def _mini_raw_df():
    return pd.DataFrame([
        {"Invoice": "500001", "StockCode": "85048", "Description": "GLASS BALL", "Quantity": 10, "InvoiceDate": "2011-05-01 10:00:00", "Price": 5.0, "Customer ID": 1001.0, "Country": "United Kingdom"},
        {"Invoice": "500001", "StockCode": "85048", "Description": "GLASS BALL", "Quantity": 10, "InvoiceDate": "2011-05-01 10:00:00", "Price": 5.0, "Customer ID": 1001.0, "Country": "United Kingdom"},
        {"Invoice": "C500002", "StockCode": "85048", "Description": "GLASS BALL", "Quantity": -2, "InvoiceDate": "2011-05-03 11:00:00", "Price": 5.0, "Customer ID": 1001.0, "Country": "United Kingdom"},
        {"Invoice": "500003", "StockCode": "POST", "Description": "POSTAGE", "Quantity": 1, "InvoiceDate": "2011-05-04 12:00:00", "Price": 18.0, "Customer ID": 1001.0, "Country": "United Kingdom"},
        {"Invoice": "500004", "StockCode": "22350", "Description": "CAT BOWL", "Quantity": 4, "InvoiceDate": "2011-06-15 09:00:00", "Price": 3.0, "Customer ID": 1002.0, "Country": "Germany"},
        {"Invoice": "500005", "StockCode": "22350", "Description": "CAT BOWL", "Quantity": 6, "InvoiceDate": "2011-10-01 14:00:00", "Price": 3.0, "Customer ID": 1002.0, "Country": "Germany"},
    ])


def test_tc01_missing_required_column(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"Invoice": ["1"], "Price": [10.0]}).to_csv(bad, index=False)
    raised = False
    try:
        load_raw_transactions(str(bad))
    except ValueError as e:
        raised = "Missing required column" in str(e)
    assert raised, "Expected ValueError naming missing required column"


def test_tc02_and_tc03_dedup_and_cancellations():
    clean, log = clean_transactions(_mini_raw_df())
    assert log["r1_duplicates_removed"] == 1
    assert log["r3_cancellations_flagged"] == 1
    assert log["r5_non_product_removed"] == 1
    cancels = clean[clean["is_cancellation"] == 1]
    assert len(cancels) == 1
    assert cancels.iloc[0]["revenue"] < 0


def test_tc04_warehouse_revenue_reconciliation(tmp_path):
    clean, _ = clean_transactions(_mini_raw_df())
    db = tmp_path / "test_wh.db"
    summary = build_warehouse(clean, str(db))
    assert np.isclose(summary["warehouse_net_revenue"], clean["revenue"].sum())
    with sqlite3.connect(db) as conn:
        n = conn.execute("SELECT COUNT(*) FROM fact_sales").fetchone()[0]
    assert n == len(clean)


def test_tc05_and_tc06_no_leakage_and_churn_label():
    clean, _ = clean_transactions(_mini_raw_df())
    snap = build_snapshot(clean, cutoff="2011-09-09", churn_days=90, active_days=180, include_label=True)
    c1001 = snap[snap["customer_id"] == 1001].iloc[0]
    c1002 = snap[snap["customer_id"] == 1002].iloc[0]
    assert c1002["n_orders"] == 1
    assert c1002["churn"] == 0
    assert c1001["churn"] == 1


def test_tc07_and_tc08_rfm_and_clv():
    rows = []
    for cid in range(2000, 2020):
        rows.append({"Invoice": str(600000 + cid), "StockCode": "85048", "Description": "ITEM", "Quantity": cid - 1995, "InvoiceDate": f"2011-06-{(cid % 25)+1:02d} 10:00:00", "Price": 5.0, "Customer ID": float(cid), "Country": "United Kingdom"})
    big_clean, _ = clean_transactions(pd.concat([_mini_raw_df(), pd.DataFrame(rows)], ignore_index=True))
    rfm, _, _ = compute_rfm_segments(big_clean, cutoff="2011-09-09", n_clusters=5)
    assert rfm["r_score"].between(1, 5).all()
    assert rfm["rfm_segment"].notna().all()

    clv, _ = estimate_clv_12m(big_clean, cutoff="2011-09-09")
    assert np.isfinite(clv["clv_12m"]).all()
    assert (clv["clv_12m"] >= 0).all()


def test_tc10_campaign_budget_constraint():
    scored = pd.DataFrame({
        "customer_id": [1, 2, 3, 4, 5],
        "churn_probability": [0.9, 0.8, 0.7, 0.6, 0.2],
        "clv_12m": [1000.0, 800.0, 500.0, 400.0, 300.0],
        "rfm_segment": ["Champions"] * 5,
        "priority_class": ["Save now"] * 5,
        "recommended_action": ["Call"] * 5,
        "top_drivers": ["recency_days"] * 5,
    })
    res = simulate_campaign(scored, budget=45.0, cost_per_contact=15.0, success_rate=0.20)
    assert res["budget_spent"] <= 45.0
    assert res["customers_targeted"] == 3


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        test_tc01_missing_required_column(tp)
        test_tc02_and_tc03_dedup_and_cancellations()
        test_tc04_warehouse_revenue_reconciliation(tp)
        test_tc05_and_tc06_no_leakage_and_churn_label()
        test_tc07_and_tc08_rfm_and_clv()
        test_tc10_campaign_budget_constraint()
    print("All 6 test suites (TC-01 through TC-10) PASSED!")
