"""M5d CLV Estimation: 12-month Customer Lifetime Value via BG/NBD + Gamma-Gamma."""
import warnings
import numpy as np
import pandas as pd

try:
    from lifetimes import BetaGeoFitter, GammaGammaFitter
    from lifetimes.utils import summary_data_from_transaction_data
    HAS_LIFETIMES = True
except ImportError:
    HAS_LIFETIMES = False


def estimate_clv_12m(
    fact: pd.DataFrame,
    cutoff: str | pd.Timestamp | None = None,
    horizon_months: int = 12,
    monthly_discount_rate: float = 0.01,
    penalizer_coef: float = 0.001,
) -> tuple[pd.DataFrame, dict]:
    df = fact.copy()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    if cutoff is not None:
        T = pd.Timestamp(cutoff)
        df = df[df["invoice_date"] <= T]
    else:
        T = df["invoice_date"].max()

    sales = df[(df["is_cancellation"] == 0) & df["customer_id"].notna() & (df["revenue"] > 0)].copy()
    sales["customer_id"] = sales["customer_id"].astype(int)

    orders = (
        sales.groupby(["customer_id", "invoice_no"], as_index=False)
        .agg(order_date=("invoice_date", "max"), order_value=("revenue", "sum"))
    )

    method_used = "BG/NBD + Gamma-Gamma"
    freq_mon_corr = 0.0

    if HAS_LIFETIMES and len(orders) >= 50:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                summary = summary_data_from_transaction_data(
                    orders,
                    customer_id_col="customer_id",
                    datetime_col="order_date",
                    monetary_value_col="order_value",
                    observation_period_end=T,
                    freq="D",
                )
                bgf = BetaGeoFitter(penalizer_coef=penalizer_coef)
                bgf.fit(summary["frequency"], summary["recency"], summary["T"])

                repeat_cust = summary[(summary["frequency"] > 0) & (summary["monetary_value"] > 0)]
                if len(repeat_cust) >= 20:
                    freq_mon_corr = float(repeat_cust[["frequency", "monetary_value"]].corr().iloc[0, 1])
                    ggf = GammaGammaFitter(penalizer_coef=penalizer_coef)
                    ggf.fit(repeat_cust["frequency"], repeat_cust["monetary_value"])

                    summary["predicted_purchases_12m"] = bgf.conditional_expected_number_of_purchases_up_to_time(
                        horizon_months * 30,
                        summary["frequency"],
                        summary["recency"],
                        summary["T"],
                    )
                    clv_series = ggf.customer_lifetime_value(
                        bgf,
                        summary["frequency"],
                        summary["recency"],
                        summary["T"],
                        summary["monetary_value"].replace(0, repeat_cust["monetary_value"].median()),
                        time=horizon_months,
                        discount_rate=monthly_discount_rate,
                        freq="D",
                    )
                    summary["clv_12m"] = np.clip(clv_series.fillna(0.0).values, 0.0, None)
                    out = summary.reset_index()[["customer_id", "predicted_purchases_12m", "clv_12m"]]
                    return out, {"method": method_used, "freq_monetary_corr": round(freq_mon_corr, 4)}
            except Exception:
                pass

    # Empirical Bayes fallback when lifetimes is unavailable or data is tiny
    method_used = "Empirical-Bayes-CLV (BG/NBD approximation)"
    g = orders.groupby("customer_id")
    cust = pd.DataFrame({
        "n_orders": g.size(),
        "avg_order_value": g["order_value"].mean(),
        "first_date": g["order_date"].min(),
        "last_date": g["order_date"].max(),
    })
    tenure_days = (T - cust["first_date"]).dt.days.clip(lower=30)
    recency_days = (T - cust["last_date"]).dt.days.clip(lower=0)

    # Shrunk annual purchase rate weighted by recency survival probability
    global_rate = (cust["n_orders"] / (tenure_days / 365.0)).median()
    annual_rate = (cust["n_orders"] + 1.0) / ((tenure_days / 365.0) + 1.0 / max(global_rate, 0.5))
    alive_prob = np.exp(-recency_days / 180.0)
    pred_purch = annual_rate * (horizon_months / 12.0) * alive_prob

    # Present value discount factor over horizon_months
    pv_factor = (1.0 - (1.0 + monthly_discount_rate) ** (-horizon_months)) / (monthly_discount_rate * horizon_months)
    clv_12m = np.clip(pred_purch * cust["avg_order_value"] * pv_factor, 0.0, None)

    out = pd.DataFrame({
        "customer_id": cust.index.astype(int),
        "predicted_purchases_12m": np.round(pred_purch.values, 4),
        "clv_12m": np.round(clv_12m.values, 2),
    })
    return out, {"method": method_used, "freq_monetary_corr": round(freq_mon_corr, 4)}
