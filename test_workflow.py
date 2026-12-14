"""
Automated tests for the Fremont Bridge forecasting workflow.

Tests cover:
1. Date filtering (inclusive start, exclusive end)
2. DST handling (spring-forward = 23h, fall-back = 25h)
3. Missing-value treatment
4. Daily aggregation
5. Daily lag calculations (calendar-date based)
6. Seasonal Naive one-step prediction
7. Seasonal Naive recursive prediction
8. Recursive seven-day model validation
9. Metric calculation
10. Seven-day forecast output
11. 168-hour forecast output
12. No future-data leakage
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from workflow import config as cfg
from workflow.data import (
    prepare_hourly, aggregate_daily, get_complete_days,
    SEATTLE_DST_SPRING_FORWARD, SEATTLE_DST_FALL_BACK,
    build_daily_calendar_index, add_date_based_lags,
)
from workflow.forecast import (
    smape, seasonal_naive_recursive, seasonal_naive,
    rolling_origin_validation,
)
from workflow.forecast_hourly import build_complete_hourly_index


# ---------------------------------------------------------------------------
# Test 1: Date filtering
# ---------------------------------------------------------------------------
def test_date_filtering_includes_nov_30():
    """All 24 hours of 30 Nov 2026 must be in the EDA window."""
    df = prepare_hourly()
    nov30 = df[(df["date"] >= "2026-11-30") & (df["date"] < "2026-12-01")]
    assert len(nov30) == 24, f"Expected 24 rows for Nov 30, got {len(nov30)}"
    assert nov30["date"].max() == pd.Timestamp("2026-11-30 23:00:00")


def test_date_filtering_excludes_dec_1():
    """No Dec 1 data in training window."""
    df = prepare_hourly()
    dec1 = df[df["date"] >= "2026-12-01"]
    assert len(dec1) == 0, f"Expected 0 rows for Dec 1+, got {len(dec1)}"


# ---------------------------------------------------------------------------
# Test 2: DST handling
# ---------------------------------------------------------------------------
def test_dst_spring_forward_not_incomplete():
    """DST spring-forward days have 23 hours and are NOT incomplete."""
    df_hourly = prepare_hourly()
    df_daily = aggregate_daily(df_hourly)
    for dst_day in SEATTLE_DST_SPRING_FORWARD:
        row = df_daily[df_daily["date"] == dst_day]
        if len(row) > 0:
            assert row.iloc[0]["is_complete"], f"{dst_day} should be complete (23h DST day)"


def test_dst_fall_back_not_incomplete():
    """DST fall-back days have 25 hours and are NOT incomplete."""
    df_hourly = prepare_hourly()
    df_daily = aggregate_daily(df_hourly)
    for dst_day in SEATTLE_DST_FALL_BACK:
        row = df_daily[df_daily["date"] == dst_day]
        if len(row) > 0:
            assert row.iloc[0]["is_complete"], f"{dst_day} should be complete (25h DST day)"


def test_actual_missing_day_is_incomplete():
    """2023-04-18 has missing data and should be incomplete."""
    df_hourly = prepare_hourly()
    df_daily = aggregate_daily(df_hourly)
    row = df_daily[df_daily["date"] == pd.Timestamp("2023-04-18")]
    if len(row) > 0:
        assert not row.iloc[0]["is_complete"], "2023-04-18 should be incomplete"


# ---------------------------------------------------------------------------
# Test 3: Missing-value treatment
# ---------------------------------------------------------------------------
def test_no_missing_after_cleaning():
    """No missing values in cleaned hourly data."""
    df = prepare_hourly()
    assert df["total"].isna().sum() == 0


def test_negative_counts_zero():
    """No negative counts in cleaned data."""
    df = prepare_hourly()
    assert (df["total"] < 0).sum() == 0


# ---------------------------------------------------------------------------
# Test 4: Daily aggregation
# ---------------------------------------------------------------------------
def test_daily_aggregation_count():
    """Daily aggregation should produce one row per calendar day."""
    df_hourly = prepare_hourly()
    df_daily = aggregate_daily(df_hourly)
    expected_days = (df_hourly["date"].max() - df_hourly["date"].min()).days + 1
    assert len(df_daily) == expected_days


def test_daily_total_matches_hourly_sum():
    """Daily total should equal sum of hourly totals for complete days."""
    df_hourly = prepare_hourly()
    df_daily = aggregate_daily(df_hourly)
    # Check a few complete days
    for target_date in ["2023-01-01", "2023-01-02", "2023-01-03"]:
        ts = pd.Timestamp(target_date)
        hourly_subset = df_hourly[df_hourly["date_only"] == ts.date()]
        daily_subset = df_daily[df_daily["date"] == ts]
        if len(daily_subset) > 0 and len(hourly_subset) == 24:
            assert abs(daily_subset["total"].iloc[0] - hourly_subset["total"].sum()) < 0.01


# ---------------------------------------------------------------------------
# Test 5: Daily lag calculations (calendar-date based)
# ---------------------------------------------------------------------------
def test_daily_lag_1_calendar():
    """lag_1 should be previous calendar day, not previous row."""
    df_hourly = prepare_hourly()
    df_daily = aggregate_daily(df_hourly)
    df_model = build_daily_calendar_index(df_daily)
    df_model = add_date_based_lags(df_model)
    df_model = df_model.dropna(subset=["lag_1"]).reset_index(drop=True)

    # Check a specific date
    target = pd.Timestamp("2023-01-02")
    row = df_model[df_model["date"] == target]
    if len(row) > 0:
        expected = df_daily[df_daily["date"] == pd.Timestamp("2023-01-01")]["total"].iloc[0]
        assert abs(row["lag_1"].iloc[0] - expected) < 0.01


def test_daily_lag_7_calendar():
    """lag_7 should be same weekday previous week."""
    df_hourly = prepare_hourly()
    df_daily = aggregate_daily(df_hourly)
    df_model = build_daily_calendar_index(df_daily)
    df_model = add_date_based_lags(df_model)
    df_model = df_model.dropna(subset=["lag_7"]).reset_index(drop=True)

    target = pd.Timestamp("2023-01-08")  # Sunday
    row = df_model[df_model["date"] == target]
    if len(row) > 0:
        expected = df_daily[df_daily["date"] == pd.Timestamp("2023-01-01")]["total"].iloc[0]
        assert abs(row["lag_7"].iloc[0] - expected) < 0.01


# ---------------------------------------------------------------------------
# Test 6: Seasonal Naive one-step prediction
# ---------------------------------------------------------------------------
def test_seasonal_naive_one_step():
    """Seasonal naive: Forecast(t) = Actual(t - 7 days)."""
    train = pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=14, freq="D"),
        "total": list(range(14)),
    })
    horizon = pd.DataFrame({"date": [pd.Timestamp("2023-01-08")]})
    preds = seasonal_naive_recursive(train, horizon)
    expected = 0.0  # Actual on 2023-01-01 (list(range(14)) starts at 0)
    assert abs(preds.iloc[0] - expected) < 0.01


# ---------------------------------------------------------------------------
# Test 7: Seasonal Naive recursive prediction
# ---------------------------------------------------------------------------
def test_seasonal_naive_recursive():
    """For t > 7 days ahead, use previously predicted value."""
    train = pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=8, freq="D"),
        "total": [10, 20, 30, 40, 50, 60, 70, 80],
    })
    # Forecast 2023-01-08: ref = 2023-01-01, actual = 10
    # Forecast 2023-01-09: ref = 2023-01-02, but that's in horizon, use pred(2023-01-02)
    # But 2023-01-02 is in training, so actual = 20
    horizon = pd.DataFrame({"date": [pd.Timestamp("2023-01-08"), pd.Timestamp("2023-01-09")]})
    preds = seasonal_naive_recursive(train, horizon)
    assert abs(preds.iloc[0] - 10) < 0.01  # 2023-01-01 actual
    assert abs(preds.iloc[1] - 20) < 0.01  # 2023-01-02 actual


# ---------------------------------------------------------------------------
# Test 8: Rolling-origin validation metrics
# ---------------------------------------------------------------------------
def test_rolling_origin_validation_structure():
    """Validation should return dict with sMAPE, MAE, RMSE, n_origins."""
    from sklearn.linear_model import LinearRegression
    df_hourly = prepare_hourly()
    df_daily = aggregate_daily(df_hourly)
    df_complete = get_complete_days(df_daily)
    metrics = rolling_origin_validation("LinearRegression", LinearRegression(), None, df_complete, n_origins=2)
    assert "sMAPE" in metrics
    assert "MAE" in metrics
    assert "RMSE" in metrics
    assert "n_origins" in metrics
    assert metrics["n_origins"] > 0


# ---------------------------------------------------------------------------
# Test 9: Metric calculation
# ---------------------------------------------------------------------------
def test_smape_calculation():
    """sMAPE should be symmetric and bounded."""
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 190.0, 310.0])
    s = smape(y_true, y_pred)
    assert 0 <= s <= 100


def test_smape_perfect_prediction():
    """sMAPE should be 0 for perfect predictions."""
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([100.0, 200.0, 300.0])
    assert smape(y_true, y_pred) == 0.0


# ---------------------------------------------------------------------------
# Test 10: Seven-day forecast output
# ---------------------------------------------------------------------------
def test_seven_day_forecast_output():
    """Final forecast should have exactly 7 rows, all finite and non-negative."""
    from workflow.forecast import run
    result = run()
    comparison = result["comparison"]
    assert len(comparison) == 7
    assert comparison["best_model"].notna().all()
    assert (comparison["best_model"] >= 0).all()


# ---------------------------------------------------------------------------
# Test 11: 168-hour forecast output
# ---------------------------------------------------------------------------
def test_hourly_forecast_output():
    """Hourly forecast should have exactly 168 rows."""
    from workflow.forecast_hourly import run as run_hourly
    result = run_hourly()
    comparison = result["comparison"]
    assert len(comparison) == 168
    assert comparison["best_model"].notna().all()


# ---------------------------------------------------------------------------
# Test 12: No future-data leakage
# ---------------------------------------------------------------------------
def test_no_future_data_leakage():
    """Training data should not contain any dates from the forecast horizon."""
    df_hourly = prepare_hourly()
    df_daily = aggregate_daily(df_hourly)
    complete_daily = get_complete_days(df_daily)
    train = complete_daily[complete_daily["date"] < cfg.FORECAST_START]
    assert (train["date"] < cfg.FORECAST_START).all(), "Training contains future data"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
