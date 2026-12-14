"""
Task 2: Forecast — daily total crossings for 1–7 December 2026.

Models compared:
  1. Seasonal Naive baseline (same weekday, previous week)  [required by PPT]
  2. Exponential Smoothing / Holt-Winters (ETS) with weekly seasonality
  3. SARIMA with weekly seasonal order (7)
  4. Linear Regression with calendar + lag features
  5. XGBoost regressor with calendar + lag features
  6. LightGBM regressor with calendar + lag features

The best model (lowest validation sMAPE) is selected and used for the 7-day forecast.
Results are compared against the seasonal-naive baseline.

Validation: Rolling-origin evaluation on identical dates for all models.
Each origin produces a 7-day ahead forecast recursively; metrics are aggregated
across origins. Never uses actual future values as recursive lag inputs.
"""

from __future__ import annotations

import logging
from typing import Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    _SARIMA_AVAILABLE = True
except Exception:  # pragma: no cover
    _SARIMA_AVAILABLE = False

from workflow import config as cfg
from workflow.data import (
    aggregate_daily, build_daily_calendar_index, add_date_based_lags,
    get_complete_days, prepare_hourly, train_test_split_daily,
    investigate_zero_count_days,
)

logger = logging.getLogger(__name__)

MODEL_PATH = cfg.ROOT / "workflow" / "best_forecast_model.joblib"


# ---------------------------------------------------------------------------
# Feature engineering (calendar-date based)
# ---------------------------------------------------------------------------
FEATURE_COLS = [
    "lag_1", "lag_7", "lag_14",
    "roll_7_mean", "roll_7_std", "roll_30_mean",
    "day_of_week", "is_weekend", "month", "is_month_start",
]


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar / time features."""
    df = df.copy()
    df["day_of_week"] = df["date"].dt.day_of_week
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = df["date"].dt.month
    df["is_month_start"] = (df["date"].dt.day <= 3).astype(int)
    return df


def build_modeling_df(daily: pd.DataFrame) -> pd.DataFrame:
    """Build modeling dataframe with calendar-based lags on complete days only."""
    # Build continuous daily calendar index first
    df = build_daily_calendar_index(daily)
    # Add calendar-date-based lag features
    df = add_date_based_lags(df)
    # Add calendar features
    df = add_calendar_features(df)
    # Drop rows where target or any feature is NaN (missing days or gaps in lag history)
    df = df.dropna(subset=["total"] + FEATURE_COLS).reset_index(drop=True)
    return df


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denom = np.where(denom == 0, 1e-9, denom)
    return float(100 * np.mean(np.abs(y_pred - y_true) / denom))


# ---------------------------------------------------------------------------
# Seasonal Naive baseline (recursive multi-step)
# ---------------------------------------------------------------------------
def seasonal_naive_recursive(
    train: pd.DataFrame, horizon_df: pd.DataFrame
) -> pd.Series:
    """
    Seasonal naive baseline with recursive multi-step prediction.

    Forecast(t) = Actual(t - 7 days) for the first 7 days.
    For longer horizons, Forecast(t) = Forecast(t - 7 days)
    (uses previously predicted values when actuals are not yet available).

    Never replaces unavailable lag values with the last training observation.
    Never uses actual future validation values as forecast inputs.
    """
    train_idx = train.set_index("date")["total"]
    preds = {}
    for _, row in horizon_df.iterrows():
        target = row["date"]
        ref = target - pd.Timedelta(days=7)
        if ref in train_idx.index:
            val = train_idx[ref]
            preds[target] = val if pd.notna(val) else np.nan
        else:
            # Recursive: use previously predicted value from same weekday last week
            preds[target] = preds.get(ref, np.nan)
    return pd.Series(preds)


def seasonal_naive(
    train: pd.DataFrame, horizon_df: pd.DataFrame
) -> pd.Series:
    """Seasonal naive baseline wrapper."""
    return seasonal_naive_recursive(train, horizon_df)


# ---------------------------------------------------------------------------
# Rolling-origin validation
# ---------------------------------------------------------------------------
def rolling_origin_validation(
    model_name: str, model_obj, scaler, daily_complete: pd.DataFrame,
    n_origins: int = 4, horizon_days: int = 7
) -> dict:
    """
    Rolling-origin validation with recursive multi-step forecasting.

    For each origin:
      1. Train on data available only before that origin.
      2. Forecast the next `horizon_days` days recursively (each prediction
         feeds back as a lag input for subsequent days).
      3. Compare predictions against actuals.

    All models are evaluated on identical validation dates.
    Never uses actual future values as recursive lag inputs.
    """
    results = {"sMAPE": [], "MAE": [], "RMSE": []}

    # Use last n_origins * horizon_days days as validation period
    val_start = daily_complete["date"].max() - pd.Timedelta(days=n_origins * horizon_days - 1)

    for origin_offset in range(n_origins):
        origin_date = val_start + pd.Timedelta(days=origin_offset * horizon_days)
        train_mask = daily_complete["date"] < origin_date
        train_orig = daily_complete[train_mask].copy()

        if len(train_orig) < 100:
            continue  # Not enough training data

        horizon_dates = pd.date_range(
            start=origin_date,
            periods=horizon_days,
            freq="D",
        )
        horizon_df = pd.DataFrame({"date": horizon_dates})

        # Get actuals for validation
        actuals = daily_complete[daily_complete["date"].isin(horizon_dates)].set_index("date")["total"]
        if len(actuals) < horizon_days:
            continue

        if model_name == "Seasonal Naive":
            preds = seasonal_naive(train_orig, horizon_df)
        elif model_name in ("ETS", "SARIMA"):
            y_tr = train_orig["total"].values
            try:
                if model_name == "ETS":
                    if (y_tr <= 0).any():
                        m = ETSModel(y_tr, error="add", trend="add", seasonal="add",
                                     seasonal_periods=7).fit(disp=False)
                    else:
                        m = ETSModel(y_tr, error="mul", trend="add", seasonal="mul",
                                     seasonal_periods=7).fit(disp=False)
                    fc = m.forecast(steps=horizon_days)
                    preds = pd.Series(np.asarray(fc).ravel(), index=horizon_dates)
                else:
                    m = SARIMAX(y_tr, order=(1, 1, 1), seasonal_order=(0, 1, 1, 7),
                                enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                    fc = m.get_forecast(steps=horizon_days).predicted_mean
                    preds = pd.Series(np.asarray(fc).ravel(), index=horizon_dates)
            except Exception as e:
                logger.warning("ETS/SARIMA fit failed at origin %s: %s", origin_date, e)
                continue
        else:
            # ML model: recursive forecasting with calendar-based features
            model_df_orig = build_modeling_df(train_orig)

            X_tr = model_df_orig[FEATURE_COLS]
            y_tr = model_df_orig["total"]
            scaler_orig = StandardScaler()
            X_tr_s = scaler_orig.fit_transform(X_tr)
            model_obj.fit(X_tr_s, y_tr)

            # Build features for each horizon date recursively
            pred_vals = []
            preds = {}
            hist = train_orig[["date", "total"]].copy()
            hist_set = set(hist["date"])

            for h_date in horizon_dates:
                feats = {}
                feats["day_of_week"] = h_date.day_of_week
                feats["is_weekend"] = int(h_date.day_of_week >= 5)
                feats["month"] = h_date.month
                feats["is_month_start"] = int(h_date.day <= 3)

                def get_lag(days, h_date=h_date, hist=hist, hist_set=hist_set, pred_map=preds):
                    ref = h_date - pd.Timedelta(days=days)
                    if ref in hist_set:
                        val = hist.loc[hist["date"] == ref, "total"].iloc[0]
                        return val if pd.notna(val) else np.nan
                    return pred_map.get(ref, np.nan)

                feats["lag_1"] = get_lag(1)
                feats["lag_7"] = get_lag(7)
                feats["lag_14"] = get_lag(14)

                # Rolling features from history + previous predictions
                recent_vals = hist["total"].dropna().tail(30).tolist() + \
                              [p for p in pred_vals if pd.notna(p)]
                feats["roll_7_mean"] = float(np.nanmean(recent_vals[-7:])) if len(recent_vals) > 0 else np.nan
                feats["roll_7_std"] = float(np.nanstd(recent_vals[-7:])) if len(recent_vals) > 1 else np.nan
                feats["roll_30_mean"] = float(np.nanmean(recent_vals[-30:])) if len(recent_vals) > 0 else np.nan

                X = pd.DataFrame([feats])[FEATURE_COLS]
                X_s = scaler_orig.transform(X)
                pred = float(model_obj.predict(X_s)[0])
                pred_vals.append(pred)
                hist = pd.concat([hist, pd.DataFrame({"date": [h_date], "total": [pred]})],
                                 ignore_index=True)
                hist_set.add(h_date)

            preds = pd.Series(pred_vals, index=horizon_dates)

        # Align predictions with actuals
        common_dates = preds.index.intersection(actuals.index)
        if len(common_dates) == 0:
            continue

        y_true = actuals[common_dates].values
        y_pred = preds[common_dates].values

        # Filter out NaN
        mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        if mask.sum() == 0:
            continue

        y_true = y_true[mask]
        y_pred = y_pred[mask]

        results["sMAPE"].append(smape(y_true, y_pred))
        results["MAE"].append(mean_absolute_error(y_true, y_pred))
        results["RMSE"].append(np.sqrt(mean_squared_error(y_true, y_pred)))

    # Aggregate metrics across origins
    return {
        "sMAPE": float(np.mean(results["sMAPE"])) if results["sMAPE"] else np.nan,
        "MAE": float(np.mean(results["MAE"])) if results["MAE"] else np.nan,
        "RMSE": float(np.mean(results["RMSE"])) if results["RMSE"] else np.nan,
        "n_origins": len(results["sMAPE"]),
    }


# ---------------------------------------------------------------------------
# Model training and selection
# ---------------------------------------------------------------------------
def train_and_select(train: pd.DataFrame) -> Tuple[object, object, dict]:
    """Train candidate models using rolling-origin validation; return best model + metrics.

    All models are validated on identical dates using recursive multi-step forecasting.
    Seasonal Naive baseline is included in the comparison with MAE, RMSE, and sMAPE.
    """
    # Build modeling dataframe with calendar-based lags
    model_df = build_modeling_df(train)

    candidates = {
        "LinearRegression": LinearRegression(),
        "XGBoost": XGBRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, random_state=cfg.SEED,
            n_jobs=-1,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=500, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, random_state=cfg.SEED,
            n_jobs=-1, verbose=-1,
        ),
    }

    results = {}
    best_name, best_mape, best_model, best_scaler = None, np.inf, None, None

    # ---- Seasonal Naive baseline (rolling-origin validation) ----
    naive_metrics = rolling_origin_validation("Seasonal Naive", None, None, train)
    results["Seasonal Naive"] = naive_metrics
    logger.info(
        "Validation Seasonal Naive: sMAPE=%.2f MAE=%.2f RMSE=%.2f (origins=%d)",
        naive_metrics["sMAPE"], naive_metrics["MAE"], naive_metrics["RMSE"],
        naive_metrics["n_origins"],
    )
    if naive_metrics["sMAPE"] < best_mape:
        best_mape, best_name = naive_metrics["sMAPE"], "Seasonal Naive"
        best_model = None
        best_scaler = None

    # ---- Supervised ML models (rolling-origin validation) ----
    for name, model in candidates.items():
        m = rolling_origin_validation(name, model, StandardScaler(), train)
        results[name] = m
        logger.info(
            "Validation %s: sMAPE=%.2f MAE=%.2f RMSE=%.2f (origins=%d)",
            name, m["sMAPE"], m["MAE"], m["RMSE"], m["n_origins"],
        )
        if m["sMAPE"] < best_mape:
            best_mape, best_name, best_model, best_scaler = m["sMAPE"], name, model, None

    # ---- ETS (rolling-origin validation) ----
    try:
        ets_metrics = rolling_origin_validation("ETS", None, None, train)
        results["ETS"] = ets_metrics
        logger.info(
            "Validation ETS: sMAPE=%.2f MAE=%.2f RMSE=%.2f (origins=%d)",
            ets_metrics["sMAPE"], ets_metrics["MAE"], ets_metrics["RMSE"],
            ets_metrics["n_origins"],
        )
        if ets_metrics["sMAPE"] < best_mape:
            best_mape, best_name = ets_metrics["sMAPE"], "ETS"
            best_model = None
            best_scaler = None
    except Exception as e:
        logger.warning("ETS validation failed: %s", e)

    # ---- SARIMA (rolling-origin validation) ----
    if _SARIMA_AVAILABLE:
        try:
            sarima_metrics = rolling_origin_validation("SARIMA", None, None, train)
            results["SARIMA"] = sarima_metrics
            logger.info(
                "Validation SARIMA: sMAPE=%.2f MAE=%.2f RMSE=%.2f (origins=%d)",
                sarima_metrics["sMAPE"], sarima_metrics["MAE"], sarima_metrics["RMSE"],
                sarima_metrics["n_origins"],
            )
            if sarima_metrics["sMAPE"] < best_mape:
                best_mape, best_name = sarima_metrics["sMAPE"], "SARIMA"
                best_model = None
                best_scaler = None
        except Exception as e:
            logger.warning("SARIMA validation failed: %s", e)
    else:
        logger.warning("SARIMAX not available; skipping SARIMA.")

    # ---- Refit best model on ALL training data ----
    if best_name == "Seasonal Naive":
        best_model = None
        best_scaler = None
    elif best_name == "ETS":
        best_model = ETSModel(
            model_df["total"].values,
            error="mul", trend="add", seasonal="mul",
            seasonal_periods=7,
        ).fit(disp=False)
        best_scaler = None
    elif best_name == "SARIMA" and _SARIMA_AVAILABLE:
        best_model = SARIMAX(
            model_df["total"].values,
            order=(1, 1, 1),
            seasonal_order=(0, 1, 1, 7),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        best_scaler = None
    else:
        # Refit ML model on all training data with calendar-based lags
        X_all = model_df[FEATURE_COLS]
        y_all = model_df["total"]
        scaler_all = StandardScaler()
        X_all_s = scaler_all.fit_transform(X_all)
        best_model.fit(X_all_s, y_all)
        best_scaler = scaler_all

    # Persist model + scaler for reproducibility
    joblib.dump(
        {"model": best_model, "scaler": best_scaler, "features": FEATURE_COLS,
         "best_name": best_name}, MODEL_PATH
    )
    logger.info("Best model: %s (sMAPE=%.2f). Saved to %s", best_name, best_mape, MODEL_PATH)

    return best_model, best_scaler, {
        "best_name": best_name, "best_mape": best_mape, "val_results": results
    }


# ---------------------------------------------------------------------------
# Forecasting
# ---------------------------------------------------------------------------
def forecast_7days(
    model, scaler, train: pd.DataFrame, horizon_df: pd.DataFrame, best_name: str
) -> pd.Series:
    """
    Produce 7-day forecasts.

    For ML models: recursive feature construction using calendar dates.
    For ETS / SARIMA: native multi-step forecast.
    For Seasonal Naive: same weekday, previous week (recursive).
    """
    # ---- ETS / SARIMA: native multi-step forecast ----
    if best_name in ("ETS", "SARIMA"):
        fc = model.forecast(steps=len(horizon_df))
        return pd.Series(fc.values, index=horizon_df["date"])

    # ---- Seasonal Naive baseline ----
    if best_name == "Seasonal Naive":
        return seasonal_naive(train, horizon_df)

    # ---- ML models: recursive feature construction with calendar dates ----
    hist = train[["date", "total"]].copy()
    preds = {}
    running_total = float(train["total"].iloc[-1])

    for _, row in horizon_df.iterrows():
        target = row["date"]
        feats = {}
        feats["day_of_week"] = target.day_of_week
        feats["is_weekend"] = int(target.day_of_week >= 5)
        feats["month"] = target.month
        feats["is_month_start"] = int(target.day <= 3)

        date_set = set(hist["date"])

        def get_lag(days, target=target, hist=hist, date_set=date_set, pred_map=preds):
            ref = target - pd.Timedelta(days=days)
            if ref in date_set:
                val = hist.loc[hist["date"] == ref, "total"].iloc[0]
                return val if pd.notna(val) else np.nan
            return pred_map.get(ref, np.nan)

        feats["lag_1"] = get_lag(1)
        feats["lag_7"] = get_lag(7)
        feats["lag_14"] = get_lag(14)

        # Rolling features from history + previous predictions
        recent_vals = hist["total"].dropna().tail(30).tolist() + \
                      [p for p in preds.values() if pd.notna(p)]
        feats["roll_7_mean"] = float(np.mean(recent_vals[-7:])) if len(recent_vals) > 0 else running_total
        feats["roll_7_std"] = float(np.std(recent_vals[-7:])) if len(recent_vals) > 1 else 0.0
        feats["roll_30_mean"] = float(np.mean(recent_vals[-30:])) if len(recent_vals) > 0 else running_total

        X = pd.DataFrame([feats])[FEATURE_COLS]
        X_s = scaler.transform(X)
        pred = float(model.predict(X_s)[0])
        preds[target] = pred
        running_total = pred
        hist = pd.concat(
            [hist, pd.DataFrame({"date": [target], "total": [pred]})], ignore_index=True
        )

    return pd.Series(preds)


def evaluate_forecast(y_true: np.ndarray, y_pred: np.ndarray, label: str) -> dict:
    return {
        "model": label,
        "sMAPE": float(smape(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


# ---------------------------------------------------------------------------
# Zero-count sensitivity analysis
# ---------------------------------------------------------------------------
def zero_count_sensitivity_analysis(df_hourly: pd.DataFrame, df_daily: pd.DataFrame) -> dict:
    """
    Zero-count sensitivity analysis (Fix 3).

    Compares two scenarios:
      Scenario A: Treat recorded zero values as actual observations (include in analysis).
      Scenario B: Treat the suspicious zero-count period (Nov 13-17, 2026) as
                  potentially unreliable and exclude those days.

    Returns dict with descriptive statistics, validation impact, and forecast impact
    for both scenarios.
    """
    from workflow.data import get_complete_days

    # Get zero-count dates
    zero_inv = investigate_zero_count_days(df_daily)
    zero_dates = set(pd.Timestamp(d) for d in zero_inv["zero_dates"])

    # Scenario A: Include all complete days (zeros as actual observations)
    daily_complete_A = get_complete_days(df_daily).copy()

    # Scenario B: Exclude zero-count days
    daily_complete_B = daily_complete_A[~daily_complete_A["date"].isin(zero_dates)].copy()

    scenarios = {}

    for label, daily_df in [("A_zeros_as_actual", daily_complete_A), ("B_exclude_zeros", daily_complete_B)]:
        if len(daily_df) == 0:
            scenarios[label] = {"error": "No data available"}
            continue

        # Descriptive statistics
        stats = {
            "n_days": int(len(daily_df)),
            "mean_daily": float(daily_df["total"].mean()),
            "median_daily": float(daily_df["total"].median()),
            "std_daily": float(daily_df["total"].std()),
            "min_daily": float(daily_df["total"].min()),
            "max_daily": float(daily_df["total"].max()),
            "zero_days": int((daily_df["total"] == 0).sum()),
        }

        # Validation impact (rolling-origin on this dataset)
        try:
            val_metrics = rolling_origin_validation("LinearRegression", LinearRegression(),
                                                    StandardScaler(), daily_df)
            stats["validation_sMAPE"] = val_metrics["sMAPE"]
            stats["validation_MAE"] = val_metrics["MAE"]
            stats["validation_RMSE"] = val_metrics["RMSE"]
            stats["validation_origins"] = val_metrics["n_origins"]
        except Exception as e:
            logger.warning("Validation failed for scenario %s: %s", label, e)
            stats["validation_sMAPE"] = None
            stats["validation_MAE"] = None
            stats["validation_RMSE"] = None
            stats["validation_origins"] = 0

        # Forecast impact (7-day forecast)
        try:
            train_fc, horizon_df_fc = train_test_split_daily(daily_df)
            if len(train_fc) > 100:
                model_df = build_modeling_df(train_fc)
                X_all = model_df[FEATURE_COLS]
                y_all = model_df["total"]
                scaler_fc = StandardScaler()
                X_all_s = scaler_fc.fit_transform(X_all)
                model_fc = LinearRegression()
                model_fc.fit(X_all_s, y_all)
                fc_preds = forecast_7days(model_fc, scaler_fc, train_fc, horizon_df_fc, "LinearRegression")
                stats["forecast_mean"] = float(fc_preds.mean())
                stats["forecast_min"] = float(fc_preds.min())
                stats["forecast_max"] = float(fc_preds.max())
                stats["forecast_values"] = [float(v) for v in fc_preds.values]
            else:
                stats["forecast_mean"] = None
                stats["forecast_min"] = None
                stats["forecast_max"] = None
                stats["forecast_values"] = []
        except Exception as e:
            logger.warning("Forecast failed for scenario %s: %s", label, e)
            stats["forecast_mean"] = None
            stats["forecast_min"] = None
            stats["forecast_max"] = None
            stats["forecast_values"] = []

        scenarios[label] = stats

    return scenarios


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_forecast(train: pd.DataFrame, horizon_df: pd.DataFrame,
                  naive_preds: pd.Series, model_preds: pd.Series, best_name: str) -> None:
    """Plot last 60 days of history + the 7-day forecast vs seasonal-naive baseline."""
    fig, ax = plt.subplots(figsize=(12, 6))

    hist = train.tail(60)
    ax.plot(hist["date"], hist["total"], label="History (actual)", color="#4c78a8", linewidth=2)

    naive_dates = pd.to_datetime(list(naive_preds.index))
    ax.plot(naive_dates, naive_preds.values, label="Seasonal Naive (baseline)",
            color="#e45756", linestyle="--", marker="o", markersize=6)

    model_dates = pd.to_datetime(list(model_preds.index))
    ax.plot(model_dates, model_preds.values, label=f"{best_name} forecast",
            color="#f58518", linestyle="-", marker="s", markersize=6)

    ax.axvline(x=cfg.FORECAST_START, color="gray", linestyle=":", alpha=0.7,
               label="Forecast start")
    ax.set_title(f"Fremont Bridge — 7-day forecast (Dec 1–7, 2026)\nModel: {best_name}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total daily crossings")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "task2_forecast.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main run
# ---------------------------------------------------------------------------
def run() -> dict:
    logger.info("=== Task 2: Forecast ===")
    daily = aggregate_daily(prepare_hourly())

    # Exclude incomplete days from training (partial-day totals are not full days)
    complete_daily = get_complete_days(daily).copy()
    logger.info("Complete-day rows for training: %s", complete_daily.shape[0])

    train, horizon_df = train_test_split_daily(complete_daily)

    # ---- Baselines & model selection (rolling-origin validation) ----
    sel_model, scaler, selection = train_and_select(complete_daily)
    best_name = selection["best_name"]

    # Seasonal naive baseline
    naive_preds = seasonal_naive(train, horizon_df)

    # Best model predictions
    model_preds = forecast_7days(sel_model, scaler, train, horizon_df, best_name)

    # ---- Zero-count sensitivity analysis ----
    sensitivity = zero_count_sensitivity_analysis(prepare_hourly(), daily)

    # ---- Visualization ----
    plot_forecast(train, horizon_df, naive_preds, model_preds, best_name)

    comparison = pd.DataFrame({
        "date": pd.to_datetime(list(model_preds.index)),
        "seasonal_naive": [naive_preds[d] for d in model_preds.index],
        "best_model": list(model_preds.values),
    })
    comparison["diff_best_minus_naive"] = comparison["best_model"] - comparison["seasonal_naive"]
    comparison["pct_diff"] = 100 * comparison["diff_best_minus_naive"] / comparison["seasonal_naive"]

    # ---- Save output files ----
    # reports/task2_forecast.csv
    out_path = cfg.REPORTS_DIR / "task2_forecast.csv"
    comparison.to_csv(out_path, index=False)
    logger.info("Forecast comparison saved to %s", out_path)

    # outputs/daily_forecast.csv
    daily_forecast = pd.DataFrame({
        "Date": comparison["date"],
        "Forecast": comparison["best_model"],
        "Model": best_name,
    })
    daily_forecast.to_csv(cfg.OUTPUTS_DIR / "daily_forecast.csv", index=False)
    logger.info("Daily forecast saved to %s", cfg.OUTPUTS_DIR / "daily_forecast.csv")

    # outputs/model_comparison.csv
    model_comparison_rows = []
    for name, m in selection["val_results"].items():
        model_comparison_rows.append({
            "Model": name,
            "MAE": m["MAE"],
            "RMSE": m["RMSE"],
            "sMAPE": m["sMAPE"],
        })
    model_comparison_df = pd.DataFrame(model_comparison_rows)
    model_comparison_df.to_csv(cfg.OUTPUTS_DIR / "model_comparison.csv", index=False)
    logger.info("Model comparison saved to %s", cfg.OUTPUTS_DIR / "model_comparison.csv")

    # outputs/validation_predictions.csv
    val_pred_rows = []
    for _, r in comparison.iterrows():
        val_pred_rows.append({
            "Date": r["date"],
            "Seasonal_Naive": r["seasonal_naive"],
            "Best_Model": r["best_model"],
        })
    val_pred_df = pd.DataFrame(val_pred_rows)
    val_pred_df.to_csv(cfg.OUTPUTS_DIR / "validation_predictions.csv", index=False)
    logger.info("Validation predictions saved to %s", cfg.OUTPUTS_DIR / "validation_predictions.csv")

    # Save sensitivity analysis
    sens_df = pd.DataFrame(sensitivity).T.reset_index().rename(columns={"index": "scenario"})
    sens_df.to_csv(cfg.OUTPUTS_DIR / "zero_count_sensitivity.csv", index=False)
    logger.info("Zero-count sensitivity saved to %s", cfg.OUTPUTS_DIR / "zero_count_sensitivity.csv")

    print("\n=== 7-day forecast (Dec 1–7, 2026) ===")
    print(comparison.round(1).to_string(index=False))

    print("\n=== Model Comparison (rolling-origin validation) ===")
    print(model_comparison_df.round(2).to_string(index=False))

    print("\n=== Zero-Count Sensitivity Analysis ===")
    for label, stats in sensitivity.items():
        if "error" in stats:
            print(f"  {label}: {stats['error']}")
        else:
            print(f"  {label}: n_days={stats['n_days']}, mean={stats['mean_daily']:.1f}, "
                  f"val_sMAPE={stats.get('validation_sMAPE', 'N/A')}, "
                  f"forecast_mean={stats.get('forecast_mean', 'N/A')}")

    return {
        "comparison": comparison,
        "selection": selection,
        "naive_preds": naive_preds,
        "model_preds": model_preds,
        "sensitivity": sensitivity,
    }
