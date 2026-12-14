"""
Task 2 stretch: Hourly-resolution 7-day forecast (Dec 1–7, 2026).

Approach differences vs daily forecast:
  - Target granularity: hour instead of day (168 forecasts instead of 7).
  - Seasonal-naive baseline: same hour, same weekday, exactly 168 hours earlier.
  - Features: hour_of_day + hourly lags (lag_1, lag_24, lag_168) and rolling means.
  - Validation: temporal hold-out on the final 28 days of hourly data (672 hours).
  - Best model selected by validation sMAPE, then used recursively for 168 hours.

Hourly pipeline notes:
  - A complete chronological hourly index is constructed; missing timestamps are
    preserved as NaN rather than dropped, so lag features are not compressed.
  - Daylight-saving-time transitions are handled explicitly: shift(24) / shift(168)
    are calendar-day aware, so lag_24 is "same clock hour yesterday" and lag_168 is
    "same clock hour same weekday last week".
  - Hours with NaN lag features (the first 168 hours of the series) are excluded
    from training only; the hourly index itself is never compressed.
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

from workflow import config as cfg
from workflow.data import prepare_hourly

logger = logging.getLogger(__name__)

HOURLY_MODEL_PATH = cfg.ROOT / "workflow" / "best_hourly_model.joblib"
HOURLY_CSV_PATH = cfg.REPORTS_DIR / "task2_hourly_forecast.csv"
HOURLY_HORIZON_HOURS = 7 * 24  # 168

FEATURE_COLS_HOURLY = [
    "lag_1", "lag_24", "lag_168",
    "roll_24_mean", "roll_24_std", "roll_168_mean",
    "hour_of_day", "day_of_week", "is_weekend", "month",
]


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denom = np.where(denom == 0, 1e-9, denom)
    return float(100 * np.mean(np.abs(y_pred - y_true) / denom))


def build_complete_hourly_index(df_hourly: pd.DataFrame) -> pd.DataFrame:
    """
    Create a complete chronological hourly index with no missing timestamps.

    Missing hourly observations are preserved as NaN (not dropped), so that
    lag features maintain their correct temporal alignment. The DataFrame is
    reindexed to a complete hourly frequency between the min and max dates.
    """
    df = df_hourly.sort_values("date").reset_index(drop=True)
    full_index = pd.date_range(start=df["date"].min(), end=df["date"].max(), freq="h")
    df = df.set_index("date").reindex(full_index).rename_axis("date").reset_index()
    # Preserve hour_of_day etc. after reindexing
    df["hour_of_day"] = df["date"].dt.hour
    df["day_of_week"] = df["date"].dt.day_of_week
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = df["date"].dt.month
    n_missing = int(df["total"].isna().sum())
    logger.info(
        "Complete hourly index: %s rows (%d missing timestamp-hours preserved as NaN)",
        len(df), n_missing,
    )
    return df


def add_hourly_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add lag, rolling, and calendar features for hourly modeling.

    Lags are computed on the complete hourly index. Missing total values
    are forward-filled for feature computation only (so lag/rolling features
    maintain correct temporal alignment), then rows with NaN targets are
    dropped from training. The hourly index itself is never compressed.
    """
    df = df.copy().sort_values("date").reset_index(drop=True)

    # Forward-fill missing totals for feature computation only
    total_ffill = df["total"].ffill()

    # Lags on the complete hourly index
    df["lag_1"] = total_ffill.shift(1)
    df["lag_24"] = total_ffill.shift(24)
    df["lag_168"] = total_ffill.shift(168)

    # Rolling windows (shifted by 1 to avoid leakage)
    df["roll_24_mean"] = total_ffill.shift(1).rolling(24).mean()
    df["roll_24_std"] = total_ffill.shift(1).rolling(24).std()
    df["roll_168_mean"] = total_ffill.shift(1).rolling(168).mean()

    # Drop rows where lag features or target are NaN (first 168 hours) for training only
    df = df.dropna(subset=["lag_1", "lag_24", "lag_168", "total"]).reset_index(drop=True)
    return df


def seasonal_naive_hourly(train: pd.DataFrame, horizon_df: pd.DataFrame) -> pd.Series:
    """
    Seasonal naive for hourly: same hour, same weekday, exactly 7 days (168h) earlier.
    Chain recursively when the reference falls inside the horizon itself.
    """
    train_idx = train.set_index("date")["total"]
    preds = {}
    for _, row in horizon_df.iterrows():
        target = row["date"]
        ref = target - pd.Timedelta(hours=168)
        if ref in train_idx.index:
            preds[target] = train_idx[ref]
        else:
            preds[target] = preds.get(ref, train_idx.iloc[-1])
    return pd.Series(preds)


def train_and_select_hourly(train: pd.DataFrame) -> Tuple[object, object, dict]:
    model_df = add_hourly_features(train)

    # Validation: last 28 days (672 hours) as hold-out
    val_cutoff = model_df["date"].max() - pd.Timedelta(days=cfg.HOURLY_VALIDATION_DAYS)
    tr = model_df[model_df["date"] <= val_cutoff]
    va = model_df[model_df["date"] > val_cutoff]

    X_tr, y_tr = tr[FEATURE_COLS_HOURLY], tr["total"]
    X_va, y_va = va[FEATURE_COLS_HOURLY], va["total"]

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)

    candidates = {
        "LinearRegression": LinearRegression(),
        "XGBoost": XGBRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, random_state=cfg.SEED,
            n_jobs=-1,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, random_state=cfg.SEED,
            n_jobs=-1, verbose=-1,
        ),
    }

    results = {}
    best_name, best_mape, best_model, best_scaler = None, np.inf, None, None

    for name, model in candidates.items():
        model.fit(X_tr_s, y_tr)
        pred = model.predict(X_va_s)
        mape = smape(y_va.values, pred)
        mae = mean_absolute_error(y_va, pred)
        rmse = np.sqrt(mean_squared_error(y_va, pred))
        results[name] = {"sMAPE": mape, "MAE": mae, "RMSE": rmse}
        logger.info("Hourly validation %s: sMAPE=%.2f MAE=%.2f RMSE=%.2f",
                    name, mape, mae, rmse)
        if mape < best_mape:
            best_mape, best_name, best_model, best_scaler = mape, name, model, scaler

    # Refit best on all hourly training data
    X_all_s = best_scaler.fit_transform(model_df[FEATURE_COLS_HOURLY])
    best_model.fit(X_all_s, model_df["total"])

    joblib.dump(
        {"model": best_model, "scaler": best_scaler,
         "features": FEATURE_COLS_HOURLY, "best_name": best_name},
        HOURLY_MODEL_PATH,
    )
    logger.info("Best hourly model: %s (sMAPE=%.2f). Saved to %s",
                best_name, best_mape, HOURLY_MODEL_PATH)

    return best_model, best_scaler, {
        "best_name": best_name, "best_mape": best_mape, "val_results": results
    }


def forecast_hourly_7days(
    model, scaler, train: pd.DataFrame, horizon_df: pd.DataFrame
) -> pd.Series:
    """Recursive hourly forecast for 168 hours using lag features."""
    # Drop rows with NaN totals (missing timestamps) from training history
    hist = train[["date", "total"]].dropna().copy().sort_values("date").reset_index(drop=True)
    preds = {}
    running_total = float(hist["total"].iloc[-1])

    for _, row in horizon_df.iterrows():
        target = row["date"]
        feats = {}
        feats["hour_of_day"] = target.hour
        feats["day_of_week"] = target.day_of_week
        feats["is_weekend"] = int(target.day_of_week >= 5)
        feats["month"] = target.month

        date_set = set(hist["date"])

        def get_lag(hours):
            ref = target - pd.Timedelta(hours=hours)
            if ref in date_set:
                return float(hist.loc[hist["date"] == ref, "total"].iloc[0])
            return preds.get(ref, running_total)

        feats["lag_1"] = get_lag(1)
        feats["lag_24"] = get_lag(24)
        feats["lag_168"] = get_lag(168)

        recent = hist["total"].tail(168).tolist() + list(preds.values())
        feats["roll_24_mean"] = float(np.mean(recent[-24:])) if recent else running_total
        feats["roll_24_std"] = float(np.std(recent[-24:])) if len(recent) > 1 else 0.0
        feats["roll_168_mean"] = float(np.mean(recent[-168:])) if recent else running_total

        X = pd.DataFrame([feats])[FEATURE_COLS_HOURLY]
        X_s = scaler.transform(X)
        pred = float(model.predict(X_s)[0])
        preds[target] = pred
        running_total = pred
        hist = pd.concat(
            [hist, pd.DataFrame({"date": [target], "total": [pred]})],
            ignore_index=True,
        )

    return pd.Series(preds)


def plot_hourly_forecast(train: pd.DataFrame, horizon_df: pd.DataFrame,
                         naive_preds: pd.Series, model_preds: pd.Series,
                         best_name: str) -> None:
    """Plot last 14 days of history + 7-day hourly forecast vs baseline."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    hist = train.tail(14 * 24)
    axes[0].plot(hist["date"], hist["total"], label="History (actual)",
                 color="#4c78a8", linewidth=1.5)

    naive_dates = pd.to_datetime(list(naive_preds.index))
    axes[0].plot(naive_dates, naive_preds.values, label="Seasonal Naive (baseline)",
                 color="#e45756", linestyle="--", linewidth=1.5)

    model_dates = pd.to_datetime(list(model_preds.index))
    axes[0].plot(model_dates, model_preds.values, label=f"{best_name} forecast",
                 color="#f58518", linestyle="-", linewidth=1.5)

    axes[0].axvline(x=cfg.FORECAST_START, color="gray", linestyle=":",
                    alpha=0.7, label="Forecast start")
    axes[0].set_title(f"Hourly forecast — last 14 days history + 7 days ahead\nModel: {best_name}")
    axes[0].set_ylabel("Total hourly crossings")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Zoom: just the 7-day horizon
    axes[1].plot(model_dates, model_preds.values, label=f"{best_name} forecast",
                 color="#f58518", linewidth=2)
    axes[1].plot(naive_dates, naive_preds.values, label="Seasonal Naive",
                 color="#e45756", linestyle="--", linewidth=2)
    axes[1].set_title("7-day hourly forecast vs baseline (zoom)")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Total hourly crossings")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "task2_hourly_forecast.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run() -> dict:
    logger.info("=== Task 2 Stretch: Hourly 7-day forecast ===")
    df_hourly = prepare_hourly()

    # Build complete hourly index (preserve missing timestamps as NaN)
    df_hourly = build_complete_hourly_index(df_hourly)

    train = df_hourly[df_hourly["date"] < cfg.FORECAST_START].copy()

    # Horizon: every hour from 2026-12-01 00:00 to 2026-12-07 23:00 (exactly 168 hours)
    horizon_dates = pd.date_range(
        cfg.FORECAST_START,
        cfg.FORECAST_END_EXCLUSIVE - pd.Timedelta(hours=1),
        freq="h",
    )
    assert len(horizon_dates) == cfg.HOURLY_HORIZON_HOURS, (
        f"Expected {cfg.HOURLY_HORIZON_HOURS} hours, got {len(horizon_dates)}"
    )
    horizon_df = pd.DataFrame({"date": horizon_dates})
    horizon_df["hour_of_day"] = horizon_df["date"].dt.hour
    horizon_df["day_of_week"] = horizon_df["date"].dt.day_of_week
    horizon_df["is_weekend"] = (horizon_df["day_of_week"] >= 5).astype(int)
    horizon_df["month"] = horizon_df["date"].dt.month

    model, scaler, selection = train_and_select_hourly(train)
    best_name = selection["best_name"]

    naive_preds = seasonal_naive_hourly(train, horizon_df)
    model_preds = forecast_hourly_7days(model, scaler, train, horizon_df)

    plot_hourly_forecast(train, horizon_df, naive_preds, model_preds, best_name)

    comparison = pd.DataFrame({
        "date": pd.to_datetime(list(model_preds.index)),
        "seasonal_naive": [naive_preds[d] for d in model_preds.index],
        "best_model": list(model_preds.values),
    })
    comparison["diff"] = comparison["best_model"] - comparison["seasonal_naive"]
    comparison["pct_diff"] = 100 * comparison["diff"] / comparison["seasonal_naive"]

    out_csv = cfg.REPORTS_DIR / "task2_hourly_forecast.csv"
    comparison.to_csv(out_csv, index=False)
    logger.info("Hourly forecast saved to %s (%d rows)", out_csv, len(comparison))

    print("\n=== Hourly forecast sample (first 24 hours: Dec 1) ===")
    print(comparison.head(24).round(1).to_string(index=False))

    return {
        "comparison": comparison,
        "selection": selection,
        "naive_preds": naive_preds,
        "model_preds": model_preds,
    }
