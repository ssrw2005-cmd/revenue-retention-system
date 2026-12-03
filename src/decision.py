"""M7 Decision Layer: ERV ranking, 4 priority classes, actions, and budget simulation."""
import numpy as np
import pandas as pd


def assign_priority_and_action(
    churn_prob: float,
    clv_12m: float,
    clv_threshold: float,
    prob_threshold: float = 0.50,
) -> tuple[str, str]:
    high_risk = churn_prob >= prob_threshold
    high_value = clv_12m >= clv_threshold
    if high_risk and high_value:
        return "Save now", "Personalised win-back offer / VIP call"
    if (not high_risk) and high_value:
        return "Nurture", "Loyalty rewards & early access"
    if high_risk and (not high_value):
        return "Low-cost win-back", "Automated e-mail with voucher"
    return "Monitor", "No spend; review next refresh"


def build_decision_table(
    test_features: pd.DataFrame,
    churn_probs: np.ndarray,
    clv_df: pd.DataFrame,
    rfm_df: pd.DataFrame,
    local_drivers: list[str],
    success_rate: float = 0.20,
    cost_per_contact: float = 15.0,
    prob_threshold: float = 0.50,
) -> pd.DataFrame:
    df = test_features[["customer_id", "snapshot_date", "recency_days", "n_orders", "total_revenue", "churn"]].copy()
    df["churn_probability"] = np.round(np.clip(churn_probs, 0.0, 1.0), 4)
    df["top_drivers"] = local_drivers

    df = df.merge(clv_df[["customer_id", "clv_12m"]], on="customer_id", how="left")
    df["clv_12m"] = df["clv_12m"].fillna(0.0).round(2)

    df = df.merge(
        rfm_df[["customer_id", "rfm_segment", "r_score", "f_score", "m_score"]],
        on="customer_id",
        how="left",
    )
    df["rfm_segment"] = df["rfm_segment"].fillna("Potential")

    # Eq (3.3): ERV = p_churn * CLV_12m * s - c
    df["erv"] = np.round(df["churn_probability"] * df["clv_12m"] * success_rate - cost_per_contact, 2)

    clv_median = float(df["clv_12m"].median()) if len(df) else 0.0
    priorities, actions = [], []
    for p, clv in zip(df["churn_probability"], df["clv_12m"]):
        pr, act = assign_priority_and_action(p, clv, clv_median, prob_threshold)
        priorities.append(pr)
        actions.append(act)

    df["priority_class"] = priorities
    df["recommended_action"] = actions
    df = df.sort_values("erv", ascending=False).reset_index(drop=True)
    return df


def simulate_campaign(
    scored_df: pd.DataFrame,
    budget: float,
    cost_per_contact: float,
    success_rate: float,
    min_churn_prob: float = 0.0,
) -> dict:
    df = scored_df.copy()
    df["sim_erv"] = np.round(df["churn_probability"] * df["clv_12m"] * success_rate - cost_per_contact, 2)
    eligible = df[df["churn_probability"] >= min_churn_prob].sort_values("sim_erv", ascending=False)

    max_contacts = int(budget // max(cost_per_contact, 0.01))
    targets = eligible.head(max_contacts).copy()

    spend = float(len(targets) * cost_per_contact)
    rev_at_risk = float((targets["churn_probability"] * targets["clv_12m"]).sum())
    net_expected_val = float(targets["sim_erv"].sum())
    roi = (net_expected_val / spend) if spend > 0 else 0.0

    return {
        "customers_targeted": int(len(targets)),
        "budget_spent": round(spend, 2),
        "revenue_at_risk_covered": round(rev_at_risk, 2),
        "net_expected_value": round(net_expected_val, 2),
        "projected_roi": round(roi, 2),
        "targets": targets,
    }


def compare_targeting_strategies(
    scored_df: pd.DataFrame,
    contact_frac: float = 0.10,
    success_rate: float = 0.20,
    cost_per_contact: float = 15.0,
    seed: int = 42,
) -> pd.DataFrame:
    k = max(1, int(np.ceil(len(scored_df) * contact_frac)))
    total_churners = max(int(scored_df["churn"].sum()), 1)

    strategies = {
        "Random selection": scored_df.sample(n=min(k, len(scored_df)), random_state=seed),
        "Highest recency (rule)": scored_df.sort_values("recency_days", ascending=False).head(k),
        "Highest churn probability": scored_df.sort_values("churn_probability", ascending=False).head(k),
        "Highest expected retention value (proposed)": scored_df.sort_values("erv", ascending=False).head(k),
    }

    rows = []
    for name, sub in strategies.items():
        churners_captured_pct = float(sub["churn"].sum() / total_churners * 100.0)
        rev_at_risk = float((sub["churn_probability"] * sub["clv_12m"]).sum())
        net_ev = float((sub["churn_probability"] * sub["clv_12m"] * success_rate - cost_per_contact).sum())
        rows.append({
            "Strategy": name,
            "Churners captured (%)": round(churners_captured_pct, 1),
            "Revenue at risk covered (£)": round(rev_at_risk, 2),
            "Net expected value (£)": round(net_ev, 2),
        })
    return pd.DataFrame(rows)
