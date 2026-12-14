# Task 2 (Stretch) — Hourly-Resolution 7-Day Forecast

**Target:** hourly total bicycle crossings on the Fremont Bridge (both sidewalks)
**Forecast horizon:** 1–7 December 2026 (168 hourly forecasts)
**Input column:** `Total` only

## 1. What changed vs the daily forecast

The daily forecast aggregated all 24 hours into a single daily total and predicted 7 values. The stretch repeats the exercise at **hourly resolution**, predicting 168 values (7 days × 24 hours). The following changed in the approach:

- **Granularity:** target is now `Total` per hour, not per day.
- **Baseline:** seasonal-naive now means *the same hour, same weekday, exactly 168 hours (7 days) earlier*, rather than the same calendar day last week.
- **Features:** added `hour_of_day` to capture the strong intra-day cycle (commute peaks at ~08:00 and ~17:00, near-zero overnight). Lags changed to `lag_1` (previous hour), `lag_24` (same hour yesterday), and `lag_168` (same hour last week); rolling windows became 24-hour and 168-hour.
- **Seasonality:** two nested cycles must be modelled — a 24-hour daily cycle and a 168-hour weekly cycle — versus only the weekly cycle in the daily version.
- **Validation:** temporal hold-out on the final 28 days of *hourly* data (672 observations) instead of daily observations.
- **Forecast count:** 168 recursive predictions instead of 7; each hour's prediction feeds the next hour's lag features, so error can compound faster.

## 2. Candidate algorithms & selection

Same model families as the daily task, re-engineered for hourly features:
- Seasonal Naive (baseline): same hour last week — required by brief
- Linear Regression: hour-of-day + lag/rolling features
- XGBoost: gradient-boosted trees on hourly features
- LightGBM: faster gradient-boosted trees on hourly features

**Selected model:** XGBoost (validation sMAPE=57.84%)

Validation results (last 28 days, hourly hold-out):
- LinearRegression: sMAPE=68.95%  MAE=33.7  RMSE=50.2
- XGBoost: sMAPE=57.84%  MAE=15.8  RMSE=22.1
- LightGBM: sMAPE=58.38%  MAE=15.7  RMSE=22.0

## 3. Hourly forecast vs seasonal-naive baseline (sample)

| Date | Hour | Seasonal Naive | Best Model | Diff | % Diff |
|------|------|----------------|------------|------|--------|
| 2026-12-01 | 00:00 | 22 | 17 | -5 | -23.1% |
| 2026-12-01 | 01:00 | 26 | 18 | -8 | -30.5% |
| 2026-12-01 | 02:00 | 19 | 19 | -0 | -1.0% |
| 2026-12-01 | 03:00 | 23 | 19 | -4 | -16.9% |
| 2026-12-01 | 04:00 | 33 | 28 | -5 | -16.0% |
| 2026-12-01 | 05:00 | 36 | 39 | +3 | +8.6% |
| 2026-12-01 | 06:00 | 81 | 99 | +18 | +21.8% |
| 2026-12-01 | 07:00 | 172 | 231 | +59 | +34.5% |
| 2026-12-01 | 08:00 | 241 | 353 | +112 | +46.3% |
| 2026-12-01 | 09:00 | 185 | 189 | +4 | +2.2% |
| 2026-12-01 | 10:00 | 80 | 93 | +13 | +16.1% |
| 2026-12-01 | 11:00 | 82 | 74 | -8 | -10.2% |
| 2026-12-01 | 12:00 | 85 | 75 | -10 | -12.2% |
| 2026-12-01 | 13:00 | 88 | 76 | -12 | -14.0% |
| 2026-12-01 | 14:00 | 135 | 95 | -40 | -29.9% |
| 2026-12-01 | 15:00 | 157 | 145 | -12 | -7.5% |
| 2026-12-01 | 16:00 | 249 | 245 | -4 | -1.7% |
| 2026-12-01 | 17:00 | 271 | 289 | +18 | +6.6% |
| 2026-12-01 | 18:00 | 162 | 156 | -6 | -3.5% |
| 2026-12-01 | 19:00 | 88 | 83 | -5 | -6.2% |
| 2026-12-01 | 20:00 | 67 | 60 | -7 | -11.1% |
| 2026-12-01 | 21:00 | 42 | 43 | +1 | +1.4% |
| 2026-12-01 | 22:00 | 27 | 30 | +3 | +9.3% |
| 2026-12-01 | 23:00 | 46 | 25 | -21 | -45.6% |

Full table of all 168 hours saved to `reports/task2_hourly_forecast.csv`.

## 4. Key observations

- **Intra-day pattern dominates:** the hourly forecast clearly shows the morning commute peak (~07:00–09:00) and evening commute peak (~16:00–18:00), with low overnight volumes — a pattern invisible in the daily aggregate.
- **Baseline strength:** the seasonal-naive hourly baseline (same hour last week) remains a strong comparator because commuter rhythms repeat weekly.
- **ML added value:** the selected model adjusts for recent momentum via `lag_1` / `lag_24`, so it can deviate from last week's pattern when the past 24–48 hours show an unusual trend.
- **Error compounding:** with 168 recursive steps, small per-hour errors can accumulate, especially overnight when counts are near zero and % differences become extreme. Absolute error (MAE/RMSE) is more reliable than % difference.

## 5. Reproduction

Run: `python -m workflow.main`
Outputs: `reports/task2_hourly_forecast.md`, `reports/task2_hourly_forecast.csv`, `figures/task2_hourly_forecast.png`, and `workflow/best_hourly_model.joblib`.
