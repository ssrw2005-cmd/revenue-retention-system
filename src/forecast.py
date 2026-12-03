"""M5b Forecasting: Weekly net revenue forecasting (Seasonal Naive, Holt-Winters ETS, SARIMA)."""
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    eps = 1e-8
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), eps))) * 100.0)
    smape = float(np.mean(2.0 * np.abs(y_true - y_pred) / np.maximum(np.abs(y_true) + np.abs(y_pred), eps)) * 100.0)
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE": round(mape, 2), "SMAPE": round(smape, 2)}


def forecast_weekly_revenue(
    fact: pd.DataFrame,
    horizon_weeks: int = 12,
    seasonal_periods: int = 52,
) -> dict:
    df = fact.copy()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    weekly = (
        df.set_index("invoice_date")["revenue"]
        .resample("W-MON")
        .sum()
        .fillna(0.0)
    )
    # Drop partial trailing week if tiny
    if len(weekly) > 4 and weekly.iloc[-1] < 0.25 * weekly.iloc[-4:-1].mean():
        weekly = weekly.iloc[:-1]

    h = min(horizon_weeks, max(4, len(weekly) // 5))
    train = weekly.iloc[:-h]
    test = weekly.iloc[-h:]
    sp = seasonal_periods if len(train) >= 2 * seasonal_periods else max(4, min(12, len(train) // 3))

    eval_rows = []
    preds = {}

    # 1. Seasonal Naive baseline
    sn_pred = np.array([train.iloc[-sp + (i % sp)] for i in range(h)])
    preds["Seasonal Naive"] = sn_pred
    eval_rows.append({"Model": "Seasonal Naive", **_metrics(test.values, sn_pred)})

    # 2. Holt-Winters (ETS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ets_model = ExponentialSmoothing(
                train,
                trend="add",
                damped_trend=True,
                seasonal="add" if len(train) >= 2 * sp else None,
                seasonal_periods=sp if len(train) >= 2 * sp else None,
            ).fit(optimized=True)
            ets_pred = np.maximum(ets_model.forecast(h).values, 0.0)
        except Exception:
            ets_pred = sn_pred.copy()
    preds["Holt-Winters (ETS)"] = ets_pred
    eval_rows.append({"Model": "Holt-Winters (ETS)", **_metrics(test.values, ets_pred)})

    # 3. SARIMA
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            sarima_model = SARIMAX(
                train,
                order=(1, 1, 1),
                seasonal_order=(1, 0, 0, min(sp, 12)),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)
            sarima_pred = np.maximum(sarima_model.forecast(h).values, 0.0)
        except Exception:
            sarima_pred = ets_pred.copy()
    preds["SARIMA"] = sarima_pred
    eval_rows.append({"Model": "SARIMA", **_metrics(test.values, sarima_pred)})

    metrics_df = pd.DataFrame(eval_rows).sort_values("MAPE").reset_index(drop=True)
    best_model_name = metrics_df.iloc[0]["Model"]

    # Refit Holt-Winters on full series for forward forecast + 95% prediction interval
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            full_ets = ExponentialSmoothing(
                weekly,
                trend="add",
                damped_trend=True,
                seasonal="add" if len(weekly) >= 2 * sp else None,
                seasonal_periods=sp if len(weekly) >= 2 * sp else None,
            ).fit(optimized=True)
            future_vals = np.maximum(full_ets.forecast(horizon_weeks).values, 0.0)
            resid_std = float(np.std(full_ets.resid))
        except Exception:
            future_vals = np.repeat(float(weekly.iloc[-4:].mean()), horizon_weeks)
            resid_std = float(weekly.std() * 0.25)

    future_dates = pd.date_range(weekly.index[-1] + pd.Timedelta(days=7), periods=horizon_weeks, freq="W-MON")
    steps = np.arange(1, horizon_weeks + 1)
    ci_half = 1.96 * resid_std * np.sqrt(steps / 2.0)

    future_df = pd.DataFrame({
        "week_start": future_dates.strftime("%Y-%m-%d"),
        "forecast": np.round(future_vals, 2),
        "lower_95": np.round(np.maximum(future_vals - ci_half, 0.0), 2),
        "upper_95": np.round(future_vals + ci_half, 2),
    })

    history_df = pd.DataFrame({
        "week_start": weekly.index.strftime("%Y-%m-%d"),
        "actual_revenue": np.round(weekly.values, 2),
    })

    return {
        "best_model": best_model_name,
        "metrics": metrics_df,
        "history": history_df,
        "forecast": future_df,
    }
