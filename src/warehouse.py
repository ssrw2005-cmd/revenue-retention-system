"""M3 Warehouse: Create and populate the SQLite star schema."""
from pathlib import Path
import sqlite3
import pandas as pd

SCHEMA_SQL = """
PRAGMA foreign_keys = OFF;

DROP TABLE IF EXISTS customer_scores;
DROP TABLE IF EXISTS fact_sales;
DROP TABLE IF EXISTS dim_customer;
DROP TABLE IF EXISTS dim_product;
DROP TABLE IF EXISTS dim_date;

CREATE TABLE dim_customer (
    customer_id INTEGER PRIMARY KEY,
    country TEXT,
    first_purchase_date TEXT,
    last_purchase_date TEXT
);

CREATE TABLE dim_product (
    stock_code TEXT PRIMARY KEY,
    description TEXT,
    median_unit_price REAL
);

CREATE TABLE dim_date (
    date_key INTEGER PRIMARY KEY,
    full_date TEXT NOT NULL,
    week_no INTEGER,
    month INTEGER,
    quarter INTEGER,
    year INTEGER,
    is_weekend INTEGER
);

CREATE TABLE fact_sales (
    sale_id INTEGER PRIMARY KEY AUTOINCREMENT,
    invoice_no TEXT NOT NULL,
    customer_id INTEGER REFERENCES dim_customer(customer_id),
    stock_code TEXT REFERENCES dim_product(stock_code),
    date_key INTEGER REFERENCES dim_date(date_key),
    invoice_date TEXT NOT NULL,
    country TEXT,
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL,
    revenue REAL NOT NULL,
    is_cancellation INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE customer_scores (
    customer_id INTEGER REFERENCES dim_customer(customer_id),
    snapshot_date TEXT,
    churn_probability REAL,
    clv_12m REAL,
    erv REAL,
    rfm_segment TEXT,
    r_score INTEGER,
    f_score INTEGER,
    m_score INTEGER,
    priority_class TEXT,
    recommended_action TEXT,
    top_drivers TEXT,
    PRIMARY KEY (customer_id, snapshot_date)
);

CREATE INDEX idx_fact_customer ON fact_sales(customer_id);
CREATE INDEX idx_fact_date ON fact_sales(date_key);
CREATE INDEX idx_fact_product ON fact_sales(stock_code);
"""


def build_warehouse(fact: pd.DataFrame, db_path: str) -> dict:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    df = fact.copy()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["date_key"] = df["invoice_date"].dt.strftime("%Y%m%d").astype(int)

    # dim_customer
    known = df[df["customer_id"].notna()].copy()
    known["customer_id"] = known["customer_id"].astype(int)
    dim_customer = (
        known.groupby("customer_id", as_index=False)
        .agg(
            country=("country", lambda s: s.mode().iloc[0] if not s.mode().empty else "Unknown"),
            first_purchase_date=("invoice_date", lambda s: s.min().strftime("%Y-%m-%d")),
            last_purchase_date=("invoice_date", lambda s: s.max().strftime("%Y-%m-%d")),
        )
    )

    # dim_product
    dim_product = (
        df.groupby("stock_code", as_index=False)
        .agg(
            description=("description", lambda s: s.mode().iloc[0] if not s.mode().empty else "UNKNOWN"),
            median_unit_price=("unit_price", "median"),
        )
    )

    # dim_date
    dates = pd.Series(df["invoice_date"].dt.normalize().unique()).sort_values()
    dim_date = pd.DataFrame({
        "date_key": dates.dt.strftime("%Y%m%d").astype(int),
        "full_date": dates.dt.strftime("%Y-%m-%d"),
        "week_no": dates.dt.isocalendar().week.astype(int),
        "month": dates.dt.month.astype(int),
        "quarter": dates.dt.quarter.astype(int),
        "year": dates.dt.year.astype(int),
        "is_weekend": (dates.dt.dayofweek >= 5).astype(int),
    })

    # fact_sales
    fact_out = pd.DataFrame({
        "invoice_no": df["invoice_no"].astype(str),
        "customer_id": df["customer_id"].astype("Int64"),
        "stock_code": df["stock_code"].astype(str),
        "date_key": df["date_key"].astype(int),
        "invoice_date": df["invoice_date"].dt.strftime("%Y-%m-%d %H:%M:%S"),
        "country": df["country"].astype(str),
        "quantity": df["quantity"].astype(int),
        "unit_price": df["unit_price"].astype(float),
        "revenue": df["revenue"].astype(float),
        "is_cancellation": df["is_cancellation"].astype(int),
    })

    with sqlite3.connect(path) as conn:
        conn.executescript(SCHEMA_SQL)
        dim_customer.to_sql("dim_customer", conn, if_exists="append", index=False)
        dim_product.to_sql("dim_product", conn, if_exists="append", index=False)
        dim_date.to_sql("dim_date", conn, if_exists="append", index=False)
        fact_out.to_sql("fact_sales", conn, if_exists="append", index=False)

        wh_rev = conn.execute("SELECT SUM(revenue) FROM fact_sales").fetchone()[0]
        wh_rows = conn.execute("SELECT COUNT(*) FROM fact_sales").fetchone()[0]

    return {
        "db_path": str(path),
        "fact_rows": int(wh_rows),
        "dim_customer_rows": int(len(dim_customer)),
        "dim_product_rows": int(len(dim_product)),
        "dim_date_rows": int(len(dim_date)),
        "warehouse_net_revenue": float(wh_rev),
    }


def save_customer_scores(scores_df: pd.DataFrame, db_path: str) -> None:
    cols = [
        "customer_id", "snapshot_date", "churn_probability", "clv_12m", "erv",
        "rfm_segment", "r_score", "f_score", "m_score",
        "priority_class", "recommended_action", "top_drivers",
    ]
    out = scores_df.copy()
    for c in cols:
        if c not in out.columns:
            out[c] = None
    out = out[cols]
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM customer_scores")
        out.to_sql("customer_scores", conn, if_exists="append", index=False)


def read_fact_sales(db_path: str) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query("SELECT * FROM fact_sales", conn)
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    return df
