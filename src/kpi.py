"""M5a KPIs: Revenue, orders, active customers, AOV, and repeat-purchase rate."""
import pandas as pd


def compute_kpis(fact: pd.DataFrame) -> dict:
    df = fact.copy()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    sales = df[df["is_cancellation"] == 0]

    net_revenue = float(df["revenue"].sum())
    gross_revenue = float(sales["revenue"].sum())
    n_invoices = int(sales["invoice_no"].nunique())
    known_sales = sales[sales["customer_id"].notna()]
    active_customers = int(known_sales["customer_id"].nunique())
    aov = float(gross_revenue / max(n_invoices, 1))

    cust_orders = known_sales.groupby("customer_id")["invoice_no"].nunique()
    repeat_rate = float((cust_orders >= 2).mean()) if len(cust_orders) else 0.0

    # Monthly trend
    df["month"] = df["invoice_date"].dt.to_period("M").astype(str)
    monthly = (
        df.groupby("month", as_index=False)
        .agg(
            net_revenue=("revenue", "sum"),
            invoices=("invoice_no", "nunique"),
            customers=("customer_id", "nunique"),
        )
        .sort_values("month")
    )

    # Country breakdown
    by_country = (
        df.groupby("country", as_index=False)
        .agg(
            net_revenue=("revenue", "sum"),
            invoices=("invoice_no", "nunique"),
            customers=("customer_id", "nunique"),
        )
        .sort_values("net_revenue", ascending=False)
    )

    # Product breakdown
    by_product = (
        sales.groupby(["stock_code", "description"], as_index=False)
        .agg(
            gross_revenue=("revenue", "sum"),
            units_sold=("quantity", "sum"),
            orders=("invoice_no", "nunique"),
        )
        .sort_values("gross_revenue", ascending=False)
    )

    return {
        "headline": {
            "net_revenue": round(net_revenue, 2),
            "gross_revenue": round(gross_revenue, 2),
            "n_invoices": n_invoices,
            "active_customers": active_customers,
            "avg_order_value": round(aov, 2),
            "repeat_purchase_rate": round(repeat_rate, 4),
        },
        "monthly": monthly,
        "by_country": by_country,
        "by_product": by_product,
    }
