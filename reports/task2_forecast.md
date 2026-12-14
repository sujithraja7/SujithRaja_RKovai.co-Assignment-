# Task 2 — Forecast Technical Report

**Target:** Daily total bicycle crossings on the Fremont Bridge (both sidewalks combined)
**Forecast horizon:** 1–7 December 2026 (7 days)
**Input column:** `Total` only (combined west + east sidewalk counts)
**Prepared for:** Data Science Campus Drive — Intern Recruitment Task

## 1. Problem Statement

The objective of Task 2 is to forecast daily total bicycle crossings on the Fremont Bridge for the seven-day period 1–7 December 2026. The forecast must be produced using **only the `Total` column** (combined counts from both sidewalks) as input. Hourly readings from the City of Seattle open data portal are first aggregated to daily totals, then forecast models are trained on historical data from 1 January 2023 through 30 November 2026.

This is a multi-step time-series forecasting problem: at submission time, the true crossings for 1–7 December 2026 are unknown, so predictions must be made recursively—each day's prediction feeds into the next day's input features.

## 2. Data Preparation

### 2.1 Dataset Source

The dataset is the Fremont Bridge Combined Bicycle and Scooter Counter, published by the City of Seattle open data portal (https://cos-data.seattle.gov/d/65db-xm6k). Each hourly reading contains the date/time and bicycle counts for the total, west sidewalk, and east sidewalk counters. The `Total` column equals the sum of the west and east counts.

### 2.2 Historical Data Period

The analysis window spans **1 January 2023 through 30 November 2026**, covering nearly four years of hourly readings (34,305 valid hourly records after cleaning). This extended window captures multiple seasonal cycles, including weekday/weekend patterns, monthly seasonality, and year-over-year growth trends.

### 2.3 Hourly-to-Daily Aggregation

Hourly readings were aggregated to daily totals by summing all hourly counts within each calendar day. A day is considered complete only if all 24 hourly readings are present; days with fewer than 23 hourly readings (e.g., due to sensor outages) are flagged as incomplete and excluded from model training. Days affected by Daylight Saving Time spring-forward (23 hours) are treated as legitimate complete days and are not excluded.

### 2.4 Missing-Value Treatment

Approximately 15 hourly rows (< 0.05 % of the dataset) contained missing values in one or more count columns. These rows were **dropped** rather than imputed, because: (1) the fraction is negligible and will not bias aggregates; (2) imputing hourly bike counts would invent synthetic traffic patterns that do not exist; and (3) dropping keeps the series strictly observed, which is important for a reliable time-series forecast.

### 2.5 Duplicate Timestamps

Duplicate timestamps were checked and none were found in the cleaned dataset. Daylight Saving Time fall-back events (which can create duplicate 01:00 timestamps) are handled correctly by the data pipeline.

## 3. Technical Approach

A continuous daily calendar index is constructed from 1 January 2023 to 30 November 2026 so that lag features use calendar dates rather than row positions. This prevents silent misalignment when dates are missing.

### 3.1 Feature Engineering

The following features were engineered for each day:

- **lag_1**: Total crossings on the previous calendar day.
- **lag_7:** Total crossings on the same weekday one week earlier.
- **lag_14:** Total crossings on the same weekday two weeks earlier.
- **roll_7_mean:** Rolling 7-day mean of the lag-1 series (recent trend).
- **roll_7_std:** Rolling 7-day standard deviation of the lag-1 series (recent volatility).
- **roll_30_mean:** Rolling 30-day mean of the lag-1 series (longer-term trend).
- **day_of_week:** Monday=0 … Sunday=6 (captures weekly seasonality).
- **is_weekend:** Binary indicator for Saturday/Sunday.
- **month:** Calendar month (1–12, captures annual seasonality).
- **is_month_start:** Binary indicator for the first 3 days of each month.

Lag features capture short-term momentum and weekly repetition; rolling statistics capture recent trends and volatility; calendar features capture fixed weekly and monthly patterns common in commuter traffic.

### 3.2 Recursive Multi-Step Forecasting

Because true values for 1–7 December 2026 are unknown at forecast time, predictions are generated **recursively**: each day's forecast is fed back as input to construct the next day's lag features. This mirrors real-world deployment where actuals arrive one day at a time. No actual future values are used as inputs during forecasting.

## 4. Models Evaluated

Six candidate models were compared using rolling-origin validation with four origins, each producing a 7-day recursive forecast. All models were evaluated on identical dates to ensure a fair comparison.

| Model | MAE | RMSE | sMAPE |
|-------|------|------|-------|
| Seasonal Naive | 1,258.3 | 1,509.0 | 89.17% |
| LinearRegression | 879.6 | 1,017.9 | 60.23% |
| XGBoost | 791.7 | 909.2 | 58.62% |
| LightGBM | 739.1 | 884.5 | 54.73% |
| ETS | 1,187.4 | 1,388.8 | 78.97% |
| SARIMA | 968.9 | 1,147.9 | 64.12% |

### Seasonal Naive (Baseline)

Forecasts day *t* as the actual value of the same weekday exactly 7 days earlier. This is the required benchmark and captures the strong weekly commuter rhythm without any parameter fitting.

### Linear Regression

Ordinary least squares regression using the 10 engineered features (lag_1, lag_7, lag_14, roll_7_mean, roll_7_std, roll_30_mean, day_of_week, is_weekend, month, is_month_start) as predictors. Provides an interpretable linear combination of features.

### XGBoost

Gradient-boosted decision trees that capture non-linear relationships and feature interactions. Uses 500 estimators with learning rate 0.05 and max_depth=5.

### LightGBM

Gradient-boosted decision trees similar to XGBoost but using histogram-based splitting for efficiency. Uses 500 estimators with learning rate 0.05 and num_leaves=31.

### ETS (Exponential Smoothing / Holt-Winters)

Classical time-series model with multiplicative error, additive trend, and multiplicative weekly seasonality (seasonal period = 7 days). A classical benchmark for univariate time series with trend and seasonality.

### SARIMA

Seasonal Autoregressive Integrated Moving Average model with order (1,1,1) and seasonal order (0,1,1,7). A classical benchmark for seasonal time series.

## 5. Model Selection and Justification

The **LightGBM** model was selected because it achieved the lowest validation sMAPE (54.73%), which is the primary selection criterion. MAE and RMSE were used as supporting metrics.

LightGBM is a gradient-boosted decision tree ensemble. During training, it builds multiple regression trees sequentially, with each new tree trained to predict the residuals (errors) of the current ensemble, gradually reducing overall error.

For this forecasting task, each tree takes the 10 engineered features (lags, rolling statistics, calendar features) as input and outputs a predicted daily crossing count. The final prediction is the sum of all tree predictions, weighted by their learning rate.

LightGBM outperformed Linear Regression because bicycle traffic exhibits nonlinear patterns (sharp commute peaks, weekend discounts) that tree ensembles capture better than a linear model. It also outperformed XGBoost (54.73% vs 58.62% sMAPE), likely due to its more efficient histogram-based splitting and better handling of the small feature set. Both ML models outperformed the classical ETS and SARIMA models, which assume linear dynamics and struggle with the nonlinear commute patterns in this data.

The improvement over the Seasonal Naive baseline (54.73% vs 89.17% sMAPE) is substantial: the ML model reduces typical absolute error by roughly 39% relative to the baseline.

## 7. Evaluation Metrics

Three metrics are used to compare models on identical validation dates:

**MAE (Mean Absolute Error):** the average absolute difference between actual and predicted daily crossings, measured in crossings. Lower is better.

$$
MAE = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|
$$

**RMSE (Root Mean Squared Error):** the square root of the average squared difference between actual and predicted values. Squaring errors before averaging means RMSE penalizes large errors more heavily than MAE. Lower is better.

$$
RMSE = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}
$$

**sMAPE (Symmetric Mean Absolute Percentage Error):** expresses forecast error as a symmetric percentage of the average of actual and predicted values. It is bounded between 0% and 200% and is scale-independent, making it suitable for comparing models across different scales. Lower is better.

$$
sMAPE = \frac{100\%}{n} \sum_{i=1}^{n} \frac{2|y_i - \hat{y}_i|}{|y_i| + |\hat{y}_i|}
$$

sMAPE is used as the primary selection criterion because it is scale-independent and symmetric, treating over- and under-predictions equally.

## 8. Final Seven-Day Forecast (1–7 December 2026)

The selected model (LightGBM) was refit on all training data through 30 November 2026 and used to produce the seven-day forecast recursively. No actual December observations were used.

| Date | Seasonal Naive | Best Model (LightGBM) | Diff | % Diff |
|------|----------------|-----------------------|------|--------|
| 2026-12-01 | 2417 | 1833 | -584 | -24.2% |
| 2026-12-02 | 1577 | 1916 | +339 | +21.5% |
| 2026-12-03 | 765 | 2242 | +1477 | +193.1% |
| 2026-12-04 | 1047 | 1918 | +871 | +83.2% |
| 2026-12-05 | 1987 | 943 | -1044 | -52.6% |
| 2026-12-06 | 1202 | 848 | -354 | -29.4% |
| 2026-12-07 | 1777 | 1489 | -288 | -16.2% |

## 9. Conclusion and Limitations

LightGBM was selected as the best model for forecasting daily Fremont Bridge bicycle crossings, achieving a validation sMAPE of 54.73% compared to 89.17% for the Seasonal Naive baseline and 60.23% for LinearRegression (the next-best ML model). The model was refit on all training data through 30 November 2026 and used to produce the seven-day forecast shown above.

**Limitations:**
- True values for 1–7 December 2026 are not available at submission time, so out-of-sample accuracy on the horizon cannot be measured directly.
- Weather, events, holidays, and school-term indicators were not available as features; these explain much of the day-to-day variance in bike counts.
- Recursive multi-step forecasting means small per-day errors can compound over the seven-day horizon.
- The five consecutive zero-count days in November 2026 (13–17 Nov) are retained as valid observations but flagged for possible counter outage; they are not assumed to be sensor failure without corroborating evidence.

## Reproduction

Run: `python workflow/main.py` (or `python -m workflow.main`). Outputs: `reports/task1_insights.md`, `reports/task2_forecast.md`, `reports/task2_forecast.csv`, `figures/*.png`, `workflow/best_forecast_model.joblib`, `outputs/model_comparison.csv`, `outputs/daily_forecast.csv`, `outputs/validation_predictions.csv`, `outputs/zero_count_sensitivity.csv`.
