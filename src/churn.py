"""M6 Churn Prediction: Train, calibrate, evaluate, and explain churn models."""
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_COLUMNS

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


def _precision_recall_at_k(y_true: np.ndarray, y_prob: np.ndarray, frac: float = 0.10) -> tuple[float, float]:
    k = max(1, int(np.ceil(len(y_true) * frac)))
    order = np.argsort(-y_prob)[:k]
    tp_k = float(y_true[order].sum())
    prec_k = tp_k / k
    rec_k = tp_k / max(float(y_true.sum()), 1.0)
    return round(prec_k, 4), round(rec_k, 4)


def _evaluate_probs(y_true: np.ndarray, y_prob: np.ndarray, name: str, include_brier: bool = True) -> dict:
    roc = float(roc_auc_score(y_true, y_prob))
    pr = float(average_precision_score(y_true, y_prob))
    p10, r10 = _precision_recall_at_k(y_true, y_prob, 0.10)
    preds = (y_prob >= 0.50).astype(int)
    f1 = float(f1_score(y_true, preds, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    brier = round(float(brier_score_loss(y_true, y_prob)), 4) if include_brier else None
    return {
        "Model": name,
        "ROC-AUC": round(roc, 4),
        "PR-AUC": round(pr, 4),
        "Precision@10%": p10,
        "Recall@10%": r10,
        "F1": round(f1, 4),
        "Brier": brier,
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    }


def _build_curves(y_true: np.ndarray, probs_dict: dict[str, np.ndarray]) -> dict:
    curves = {"roc": {}, "pr": {}, "calibration": {}, "gains": {}, "lift": {}}
    base_rate = float(y_true.mean())

    for name, p in probs_dict.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        curves["roc"][name] = {"fpr": np.round(fpr, 4).tolist(), "tpr": np.round(tpr, 4).tolist()}

        prec, rec, _ = precision_recall_curve(y_true, p)
        curves["pr"][name] = {"recall": np.round(rec, 4).tolist(), "precision": np.round(prec, 4).tolist()}

        prob_true, prob_pred = calibration_curve(y_true, p, n_bins=min(8, max(3, len(y_true) // 40)), strategy="quantile")
        curves["calibration"][name] = {
            "mean_pred": np.round(prob_pred, 4).tolist(),
            "obs_rate": np.round(prob_true, 4).tolist(),
        }

        # Cumulative gains & lift at fixed outreach budgets
        order = np.argsort(-p)
        y_sorted = y_true[order]
        cum_churn = np.cumsum(y_sorted) / max(float(y_true.sum()), 1.0)
        fracs = np.linspace(0.05, 1.0, 20)
        idx = np.clip((fracs * len(y_true)).astype(int) - 1, 0, len(y_true) - 1)
        curves["gains"][name] = {
            "contacted_frac": [0.0] + np.round(fracs, 2).tolist(),
            "churners_reached": [0.0] + np.round(cum_churn[idx], 4).tolist(),
        }

        lift_budgets = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
        lifts = []
        for b in lift_budgets:
            k = max(1, int(np.ceil(b * len(y_true))))
            lifts.append(round(float(y_sorted[:k].mean() / max(base_rate, 1e-8)), 3))
        curves["lift"][name] = {"budget_pct": [int(b * 100) for b in lift_budgets], "lift": lifts}

    curves["base_churn_rate"] = round(base_rate, 4)
    return curves


def train_and_evaluate_churn(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    random_state: int = 42,
) -> dict:
    X_train = train_df[FEATURE_COLUMNS].copy()
    y_train = train_df["churn"].astype(int).values
    X_test = test_df[FEATURE_COLUMNS].copy()
    y_test = test_df["churn"].astype(int).values

    # Log-transform heavy-tailed monetary columns
    for col in ("total_revenue", "avg_order_value"):
        X_train[col] = np.log1p(X_train[col].clip(lower=0))
        X_test[col] = np.log1p(X_test[col].clip(lower=0))

    # Split last training snapshot for isotonic calibration (time-ordered)
    unique_snaps = sorted(train_df["snapshot_date"].unique())
    if len(unique_snaps) >= 2:
        cal_snap = unique_snaps[-1]
        fit_mask = train_df["snapshot_date"] != cal_snap
        cal_mask = train_df["snapshot_date"] == cal_snap
    else:
        split_idx = int(len(train_df) * 0.8)
        fit_mask = np.arange(len(train_df)) < split_idx
        cal_mask = ~fit_mask

    X_fit, y_fit = X_train[fit_mask], y_train[fit_mask]
    X_cal, y_cal = X_train[cal_mask], y_train[cal_mask]

    pos_weight = float((y_fit == 0).sum() / max((y_fit == 1).sum(), 1))

    base_models = {
        "Logistic Regression": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.25, penalty="l2", solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=random_state)),
        ]),
        "Random Forest": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=250,
                max_depth=10,
                min_samples_leaf=5,
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            )),
        ]),
    }

    if HAS_XGBOOST:
        base_models["XGBoost"] = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", XGBClassifier(
                n_estimators=250,
                learning_rate=0.03,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=5,
                scale_pos_weight=pos_weight,
                eval_metric="aucpr",
                random_state=random_state,
                n_jobs=-1,
            )),
        ])

    metrics_rows = []
    # Baseline: Recency rule
    rec_score = test_df["recency_days"].values.astype(float)
    rec_prob = (rec_score - rec_score.min()) / max(rec_score.max() - rec_score.min(), 1e-8)
    metrics_rows.append(_evaluate_probs(y_test, rec_prob, "Recency rule (baseline)", include_brier=False))

    calibrated_models = {}
    test_probs = {}

    for name, pipe in base_models.items():
        pipe.fit(X_fit, y_fit)
        # Calibrate probabilities on validation snapshot (isotonic)
        try:
            cal = CalibratedClassifierCV(pipe, method="isotonic", cv="prefit")
            cal.fit(X_cal, y_cal)
            p_test = cal.predict_proba(X_test)[:, 1]
            calibrated_models[name] = cal
        except Exception:
            p_test = pipe.predict_proba(X_test)[:, 1]
            calibrated_models[name] = pipe

        p_test = np.clip(p_test, 0.0, 1.0)
        test_probs[name] = p_test
        metrics_rows.append(_evaluate_probs(y_test, p_test, name, include_brier=True))

    metrics_df = pd.DataFrame(metrics_rows)
    ml_only = metrics_df[metrics_df["Model"] != "Recency rule (baseline)"]
    best_model_name = ml_only.sort_values(["PR-AUC", "ROC-AUC"], ascending=False).iloc[0]["Model"]
    best_model = calibrated_models[best_model_name]
    best_pipe = base_models[best_model_name]

    # Global & local explanations (SHAP if available, else permutation/tree importance)
    shap_importance, local_drivers = _explain_predictions(best_pipe, X_test, best_model_name)

    curves = _build_curves(y_test, test_probs)

    return {
        "best_model_name": best_model_name,
        "best_model": best_model,
        "metrics": metrics_df,
        "test_probs": test_probs[best_model_name],
        "all_test_probs": test_probs,
        "curves": curves,
        "feature_importance": shap_importance,
        "local_drivers": local_drivers,
    }


def _explain_predictions(pipe: Pipeline, X_test: pd.DataFrame, model_name: str) -> tuple[pd.DataFrame, list[str]]:
    clf = pipe.named_steps["clf"]
    X_imp = pd.DataFrame(pipe.named_steps["imp"].transform(X_test), columns=FEATURE_COLUMNS)

    if HAS_SHAP and model_name in ("Random Forest", "XGBoost"):
        try:
            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(X_imp)
            if isinstance(sv, list):
                sv = sv[1]
            elif sv.ndim == 3:
                sv = sv[:, :, 1]
            mean_abs = np.abs(sv).mean(axis=0)
            imp_df = pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": np.round(mean_abs, 4)}).sort_values("importance", ascending=False)
            drivers = []
            for row in sv:
                top_idx = np.argsort(-np.abs(row))[:3]
                parts = [f"{FEATURE_COLUMNS[i]} ({'+' if row[i] >= 0 else ''}{row[i]:.2f})" for i in top_idx]
                drivers.append(", ".join(parts))
            return imp_df.reset_index(drop=True), drivers
        except Exception:
            pass

    # Fallback: feature_importances_ or standardized coefficients
    if hasattr(clf, "feature_importances_"):
        weights = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        weights = np.abs(np.asarray(clf.coef_[0], dtype=float))
    else:
        weights = np.ones(len(FEATURE_COLUMNS)) / len(FEATURE_COLUMNS)

    imp_df = pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": np.round(weights, 4)}).sort_values("importance", ascending=False)
    z = (X_imp - X_imp.mean()) / (X_imp.std().replace(0, 1.0))
    drivers = []
    for i in range(len(X_imp)):
        contrib = z.iloc[i].values * weights
        top_idx = np.argsort(-np.abs(contrib))[:3]
        parts = [f"{FEATURE_COLUMNS[j]} ({'+' if contrib[j] >= 0 else ''}{contrib[j]:.2f})" for j in top_idx]
        drivers.append(", ".join(parts))
    return imp_df.reset_index(drop=True), drivers
