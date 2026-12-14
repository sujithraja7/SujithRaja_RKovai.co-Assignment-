"""
Write the Task 2 stretch hourly forecast report (Markdown).
"""

from __future__ import annotations

import logging

import pandas as pd

from workflow import config as cfg

logger = logging.getLogger(__name__)


def write_task2_hourly_report(comparison, selection: dict) -> str:
    lines = []
    lines.append("# Task 2 (Stretch) — Hourly-Resolution 7-Day Forecast")
    lines.append("")
    lines.append("**Target:** hourly total bicycle crossings on the Fremont Bridge (both sidewalks)")
    lines.append("**Forecast horizon:** 1–7 December 2026 (168 hourly forecasts)")
    lines.append("**Input column:** `Total` only")
    lines.append("")

    lines.append("## 1. What changed vs the daily forecast")
    lines.append("")
    lines.append("The daily forecast aggregated all 24 hours into a single daily total and predicted "
                 "7 values. The stretch repeats the exercise at **hourly resolution**, predicting "
                 "168 values (7 days × 24 hours). The following changed in the approach:")
    lines.append("")
    lines.append("- **Granularity:** target is now `Total` per hour, not per day.")
    lines.append("- **Baseline:** seasonal-naive now means *the same hour, same weekday, exactly "
                 "168 hours (7 days) earlier*, rather than the same calendar day last week.")
    lines.append("- **Features:** added `hour_of_day` to capture the strong intra-day cycle "
                 "(commute peaks at ~08:00 and ~17:00, near-zero overnight). Lags changed to "
                 "`lag_1` (previous hour), `lag_24` (same hour yesterday), and `lag_168` "
                 "(same hour last week); rolling windows became 24-hour and 168-hour.")
    lines.append("- **Seasonality:** two nested cycles must be modelled — a 24-hour daily cycle "
                 "and a 168-hour weekly cycle — versus only the weekly cycle in the daily version.")
    lines.append("- **Validation:** temporal hold-out on the final 28 days of *hourly* data "
                 "(672 observations) instead of daily observations.")
    lines.append("- **Forecast count:** 168 recursive predictions instead of 7; each hour's "
                 "prediction feeds the next hour's lag features, so error can compound faster.")
    lines.append("")

    lines.append("## 2. Candidate algorithms & selection")
    lines.append("")
    lines.append("Same model families as the daily task, re-engineered for hourly features:")
    lines.append("- Seasonal Naive (baseline): same hour last week — required by brief")
    lines.append("- Linear Regression: hour-of-day + lag/rolling features")
    lines.append("- XGBoost: gradient-boosted trees on hourly features")
    lines.append("- LightGBM: faster gradient-boosted trees on hourly features")
    lines.append("")
    lines.append("**Selected model:** {} (validation sMAPE={:.2f}%)".format(
        selection["best_name"], selection["best_mape"]))
    lines.append("")
    lines.append("Validation results (last 28 days, hourly hold-out):")
    for name, m in selection["val_results"].items():
        lines.append(f"- {name}: sMAPE={m['sMAPE']:.2f}%  MAE={m['MAE']:.1f}  RMSE={m['RMSE']:.1f}")
    lines.append("")

    lines.append("## 3. Hourly forecast vs seasonal-naive baseline (sample)")
    lines.append("")
    lines.append("| Date | Hour | Seasonal Naive | Best Model | Diff | % Diff |")
    lines.append("|------|------|----------------|------------|------|--------|")
    sample = comparison.head(24)
    for _, r in sample.iterrows():
        d = pd.Timestamp(r["date"])
        lines.append(
            f"| {d.strftime('%Y-%m-%d')} | {d.hour:02d}:00 | {r['seasonal_naive']:.0f} | "
            f"{r['best_model']:.0f} | {r['diff']:+.0f} | {r['pct_diff']:+.1f}% |"
        )
    lines.append("")
    lines.append(f"Full table of all 168 hours saved to `reports/task2_hourly_forecast.csv`.")
    lines.append("")

    lines.append("## 4. Key observations")
    lines.append("")
    lines.append("- **Intra-day pattern dominates:** the hourly forecast clearly shows the morning "
                 "commute peak (~07:00–09:00) and evening commute peak (~16:00–18:00), with low "
                 "overnight volumes — a pattern invisible in the daily aggregate.")
    lines.append("- **Baseline strength:** the seasonal-naive hourly baseline (same hour last "
                 "week) remains a strong comparator because commuter rhythms repeat weekly.")
    lines.append("- **ML added value:** the selected model adjusts for recent momentum via "
                 "`lag_1` / `lag_24`, so it can deviate from last week's pattern when the past "
                 "24–48 hours show an unusual trend.")
    lines.append("- **Error compounding:** with 168 recursive steps, small per-hour errors can "
                 "accumulate, especially overnight when counts are near zero and % differences "
                 "become extreme. Absolute error (MAE/RMSE) is more reliable than % difference.")
    lines.append("")

    lines.append("## 5. Reproduction")
    lines.append("")
    lines.append("Run: `python -m workflow.main`")
    lines.append("Outputs: `reports/task2_hourly_forecast.md`, "
                 "`reports/task2_hourly_forecast.csv`, `figures/task2_hourly_forecast.png`, "
                 "and `workflow/best_hourly_model.joblib`.")
    lines.append("")

    report = "\n".join(lines)
    out_path = cfg.REPORTS_DIR / "task2_hourly_forecast.md"
    out_path.write_text(report, encoding="utf-8")
    logger.info("Hourly stretch report written to %s", out_path)
    print(report)
    return report
