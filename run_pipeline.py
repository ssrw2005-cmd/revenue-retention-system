"""Master pipeline runner: executes modules M1 through M7 in order."""
import argparse
import json
from pathlib import Path
import time
import joblib

from src.config_loader import load_config
from src.sample_data import generate_sample_online_retail
from src.ingest import load_raw_transactions
from src.clean import clean_transactions
from src.warehouse import build_warehouse, save_customer_scores
from src.features import build_snapshot, build_stacked_training_snapshots
from src.kpi import compute_kpis
from src.forecast import forecast_weekly_revenue
from src.rfm import compute_rfm_segments
from src.clv import estimate_clv_12m
from src.churn import train_and_evaluate_churn
from src.decision import build_decision_table, compare_targeting_strategies


def run_pipeline(config_path: str = "config.yaml", use_sample_if_missing: bool = True) -> dict:
    t0 = time.time()
    cfg = load_config(config_path)
    seed = cfg["project"]["random_seed"]

    raw_path = Path(cfg["paths"]["raw_data"])
    if not raw_path.exists():
        if use_sample_if_missing:
            print(f"[INFO] '{raw_path}' not found. Generating Online Retail II sample dataset...")
            generate_sample_online_retail(str(raw_path), n_customers=850, seed=seed)
        else:
            raise FileNotFoundError(
                f"Dataset not found at {raw_path}. Download Online Retail II from UCI or pass --use-sample-if-missing."
            )

    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    exports_dir = Path(cfg["paths"]["exports_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    exports_dir.mkdir(parents=True, exist_ok=True)

    # M1: Ingest
    print("[M1] Loading and validating raw transactions...")
    raw_df, ingest_meta = load_raw_transactions(str(raw_path))

    # M2: Clean
    print("[M2] Applying data-cleaning rules R1-R7...")
    fact_df, clean_log = clean_transactions(
        raw_df,
        non_product_codes=set(cfg["cleaning"]["non_product_codes"]),
    )

    # M3: Warehouse
    print("[M3] Building SQLite star schema warehouse...")
    db_path = cfg["paths"]["database"]
    wh_summary = build_warehouse(fact_df, db_path)

    # M5a: Revenue KPIs
    print("[M5a] Computing revenue KPIs...")
    kpis = compute_kpis(fact_df)
    kpis["monthly"].to_csv(artifacts_dir / "kpi_monthly.csv", index=False)
    kpis["by_country"].to_csv(artifacts_dir / "kpi_country.csv", index=False)
    kpis["by_product"].to_csv(artifacts_dir / "kpi_product.csv", index=False)

    # M5b: Revenue Forecasting
    print("[M5b] Running weekly revenue forecasting (Seasonal Naive, ETS, SARIMA)...")
    fc = forecast_weekly_revenue(
        fact_df,
        horizon_weeks=cfg["forecasting"]["horizon_weeks"],
        seasonal_periods=cfg["forecasting"]["seasonal_periods"],
    )
    fc["metrics"].to_csv(artifacts_dir / "forecast_metrics.csv", index=False)
    fc["history"].to_csv(artifacts_dir / "forecast_history.csv", index=False)
    fc["forecast"].to_csv(artifacts_dir / "forecast_future.csv", index=False)

    # M5c: RFM Segmentation (as of test_cutoff)
    test_cutoff = cfg["temporal"]["test_cutoff"]
    print(f"[M5c] Computing RFM scores and K-Means segments at {test_cutoff}...")
    rfm_df, rfm_profile, sil_score = compute_rfm_segments(
        fact_df,
        cutoff=test_cutoff,
        n_clusters=cfg["rfm"]["n_clusters"],
        random_state=seed,
    )
    rfm_df.to_csv(artifacts_dir / "rfm_customers.csv", index=False)
    rfm_profile.to_csv(artifacts_dir / "rfm_profile.csv", index=False)

    # M5d: 12-Month CLV
    print(f"[M5d] Estimating 12-month CLV at {test_cutoff}...")
    clv_df, clv_meta = estimate_clv_12m(
        fact_df,
        cutoff=test_cutoff,
        horizon_months=cfg["clv"]["horizon_months"],
        monthly_discount_rate=cfg["clv"]["monthly_discount_rate"],
        penalizer_coef=cfg["clv"]["penalizer_coef"],
    )
    clv_df.to_csv(artifacts_dir / "clv_customers.csv", index=False)

    # M4: Temporal Snapshots & Features
    print("[M4] Building leakage-free temporal snapshots...")
    train_snaps = build_stacked_training_snapshots(
        fact_df,
        cutoffs=cfg["temporal"]["training_cutoffs"],
        churn_days=cfg["temporal"]["churn_window_days"],
        active_days=cfg["temporal"]["active_window_days"],
        winsor_quantile=cfg["cleaning"]["winsor_quantile"],
    )
    test_snap = build_snapshot(
        fact_df,
        cutoff=test_cutoff,
        churn_days=cfg["temporal"]["churn_window_days"],
        active_days=cfg["temporal"]["active_window_days"],
        winsor_quantile=cfg["cleaning"]["winsor_quantile"],
        include_label=True,
    )

    # M6: Churn Modeling & Calibration
    print("[M6] Training, calibrating, and explaining churn classifiers...")
    churn_res = train_and_evaluate_churn(train_snaps, test_snap, random_state=seed)
    churn_res["metrics"].to_csv(artifacts_dir / "churn_metrics.csv", index=False)
    churn_res["feature_importance"].to_csv(artifacts_dir / "feature_importance.csv", index=False)
    joblib.dump(churn_res["best_model"], artifacts_dir / "best_churn_model.joblib")

    # M7: Decision Layer & Strategy Comparison
    print("[M7] Computing Expected Retention Value (ERV), priorities, and actions...")
    dec_cfg = cfg["decision"]
    scored_df = build_decision_table(
        test_features=test_snap,
        churn_probs=churn_res["test_probs"],
        clv_df=clv_df,
        rfm_df=rfm_df,
        local_drivers=churn_res["local_drivers"],
        success_rate=dec_cfg["success_rate"],
        cost_per_contact=dec_cfg["cost_per_contact"],
        prob_threshold=dec_cfg["churn_prob_threshold"],
    )
    save_customer_scores(scored_df, db_path)

    export_file = exports_dir / f"customer_scores_{test_cutoff.replace('-', '_')}.csv"
    scored_df.to_csv(export_file, index=False)

    strategy_comp = compare_targeting_strategies(
        scored_df,
        contact_frac=0.10,
        success_rate=dec_cfg["success_rate"],
        cost_per_contact=dec_cfg["cost_per_contact"],
        seed=seed,
    )
    strategy_comp.to_csv(artifacts_dir / "strategy_comparison.csv", index=False)

    elapsed = round(time.time() - t0, 2)
    run_meta = {
        "runtime_seconds": elapsed,
        "snapshot_date": test_cutoff,
        "ingest": ingest_meta,
        "cleaning": clean_log,
        "warehouse": wh_summary,
        "headline_kpis": kpis["headline"],
        "rfm_silhouette": sil_score,
        "clv_meta": clv_meta,
        "best_forecast_model": fc["best_model"],
        "best_churn_model": churn_res["best_model_name"],
        "active_test_customers": int(len(scored_df)),
        "test_churn_rate": round(float(scored_df["churn"].mean()), 4),
        "curves": churn_res["curves"],
    }
    with open(artifacts_dir / "pipeline_metadata.json", "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)

    print(f"[DONE] Pipeline completed in {elapsed}s. Best churn model: {churn_res['best_model_name']}.")
    return run_meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run End-to-End Revenue Intelligence & Retention Pipeline")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--use-sample-if-missing",
        action="store_true",
        default=True,
        help="Generate realistic sample dataset if raw file is missing",
    )
    args = parser.parse_args()
    run_pipeline(config_path=args.config, use_sample_if_missing=args.use_sample_if_missing)
