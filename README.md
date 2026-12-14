# Fremont Bridge Bicycle Counter — Data Science Assignment

**Kovai.co Data Science Intern Recruitment Task**

Time series forecasting on Seattle's Fremont Bridge bicycle counter.

**Python version:** 3.10+

## Project structure

```
kovaiassignment/
├── workflow/
│   ├── __init__.py
│   ├── config.py                      # Paths, columns, date windows
│   ├── data.py                        # Load, clean, filter, aggregate, quality summary
│   ├── data_quality.py                # Data quality report
│   ├── eda.py                         # Task 1: insights + visualizations
│   ├── forecast.py                    # Task 2: daily forecasting (7 days)
│   ├── forecast_hourly.py             # Task 2 stretch: hourly forecasting (168 hours)
│   ├── report_task2.py                # Task 2 technical report writer
│   ├── report_task2_hourly.py         # Task 2 stretch report writer
│   ├── main.py                        # Full pipeline orchestrator
│   ├── best_forecast_model.joblib     # Serialized best daily model
│   └── best_hourly_model.joblib       # Serialized best hourly model
├── reports/
│   ├── task1_insights.md              # Task 1: data insights report (1-2 pages)
│   ├── task2_forecast.md              # Task 2: technical forecasting report (1-2 pages)
│   ├── task2_hourly_forecast.md       # Optional stretch: hourly forecast report
│   ├── data_quality.md                # Data quality report
│   ├── task2_forecast.csv             # Daily forecast vs baseline (7 rows)
│   ├── task2_hourly_forecast.csv      # Hourly forecast vs baseline (168 rows)
│   └── ...
├── figures/
│   ├── task1_daily_timeseries.png
│   ├── task1_monthly_average.png
│   ├── task1_weekday_boxplot.png
│   ├── task1_day_of_week.png
│   ├── task1_monthly_seasonality.png
│   ├── task1_distribution.png
│   ├── task1_boxplot.png
│   ├── task1_rolling_average.png
│   ├── task1_missing_values.png
│   ├── task1_anomalies.png
│   ├── task1_hourly_pattern.png
│   ├── task1_weekday_pattern.png
│   ├── task1_monthly_trend.png
│   ├── task1_sidewalk_split.png
│   ├── task2_forecast.png
│   └── task2_hourly_forecast.png
├── outputs/
│   └── data_quality_report.csv
├── requirements.txt                   # Python dependencies
├── README.md                          # This file
├── .gitignore                         # Git ignore rules
├── Data Science Campus Drive.pptx     # Assignment brief
└── Fremont_Bridge_-_Combined_Bicycle_and_Scooter_Counter.csv  # Raw dataset
```

## Data source

City of Seattle open data portal — Fremont Bridge Combined Bicycle and Scooter Counter.

- Dataset page: https://cos-data.seattle.gov/d/65db-xm6k
- Direct CSV: https://cos-data.seattle.gov/api/views/65db-xm6k/rows.csv?accessType=DOWNLOAD

## Setup

```bash
# Clone or download this repository
cd kovaiassignment

# Install dependencies (Python 3.10+)
pip install -r requirements.txt

# Run the complete pipeline
python -m workflow.main
```

## Tasks

### Task 1 — Data Insights
- Analysis window: 1 January 2023 to 30 November 2026
- Exploratory data analysis on hourly bicycle counts
- Report: `reports/task1_insights.md`
- Key areas: descriptive statistics, daily/weekly/monthly patterns, weekday vs weekend,
  seasonality, anomalies, missing-value treatment, incomplete-day handling

### Task 2 — Time Series Forecasting (daily)
- Target: daily total bicycle crossings (`Total` column only)
- Forecast horizon: 1–7 December 2026 (7 days)
- Baseline: Seasonal Naive (same weekday, previous week)
- Models compared: Seasonal Naive, Linear Regression, XGBoost, LightGBM, ETS, SARIMA
- All models validated using rolling-origin validation (4 origins, 7-day recursive horizon)
- Report: `reports/task2_forecast.md`
- Forecast CSV: `reports/task2_forecast.csv`

### Optional stretch — Hourly forecasting
- Forecast horizon: 1–7 December 2026, every hour (168 predictions)
- Report: `reports/task2_hourly_forecast.md`
- Forecast CSV: `reports/task2_hourly_forecast.csv`

## Key technical decisions

- **Date filtering:** Uses an exclusive upper boundary (`2026-12-01`) so that all 24 hours
  of 30 November 2026 are included in training, and no 1 December data leaks into training.
- **Missing values:** Dropped (< 0.03 % of rows). Imputation would invent synthetic traffic.
- **Incomplete days:** Days with fewer than 24 hourly readings are flagged and EXCLUDED from
  descriptive statistics and model training.
- **Zero counts:** The 5 consecutive zero-count days in November 2026 are retained as valid
  observations but flagged for investigation; not assumed to be sensor failure.
- **Annual comparisons:** Full calendar years only (365 or 366 days for leap years); partial
  years (2023, 2024, 2026) are not used for growth calculations.
- **Validation:** Rolling-origin validation (4 origins, 7-day recursive horizon). All models
  evaluated on identical dates. No random shuffling. Seasonal Naive baseline evaluated on
  the same validation dates as all other models.
- **Model selection:** Best model chosen by lowest validation sMAPE, then refit on all
  training data.
- **Hourly index:** Complete chronological hourly index preserved; missing timestamps kept
  as NaN; DST transitions handled explicitly.

## Outputs

| File | Description |
|------|-------------|
| `reports/task1_insights.md` | Task 1 insights report |
| `reports/task2_forecast.md` | Task 2 technical forecasting report |
| `reports/task2_hourly_forecast.md` | Optional stretch hourly report |
| `reports/data_quality.md` | Data quality report |
| `reports/task2_forecast.csv` | 7-day daily forecast vs baseline |
| `reports/task2_hourly_forecast.csv` | 168-hour hourly forecast vs baseline |
| `figures/*.png` | All visualizations |
| `workflow/best_forecast_model.joblib` | Best daily model (serialized) |
| `workflow/best_hourly_model.joblib` | Best hourly model (serialized) |
| `outputs/daily_forecast.csv` | 7-day daily forecast |
| `outputs/model_comparison.csv` | Model validation comparison |
| `outputs/validation_predictions.csv` | Seasonal Naive vs Best Model forecasts |
| `outputs/zero_count_sensitivity.csv` | Zero-count sensitivity analysis |
| `outputs/data_quality_report.csv` | Data quality metrics |

## Limitations

- True values for 1–7 December 2026 are not available at submission time (training ends
  30 Nov 2026), so out-of-sample accuracy on the horizon cannot be measured.
- Weather, events, holidays, and school-term indicators were not available as features.
- Recursive multi-step forecasting means small per-step errors can compound over the horizon.
- Zero-count days require investigation to distinguish genuine low traffic from sensor issues.
