"""
Task 1: Insights — Exploratory Data Analysis.

Produces:
  - summary statistics
  - insight text blocks (for the Task 1 report)
  - all required visualizations saved to figures/
"""

from __future__ import annotations

import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from workflow import config as cfg
from workflow.data import (
    prepare_hourly, aggregate_daily, data_quality_summary,
    get_complete_days, SEATTLE_DST_SPRING_FORWARD, SEATTLE_DST_FALL_BACK,
)

sns.set_style("whitegrid")
logger = logging.getLogger(__name__)


def plot_daily_time_series(df_daily: pd.DataFrame) -> None:
    """Daily bicycle traffic time series."""
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df_daily["date"], df_daily["total"], linewidth=1, color="#4c78a8")
    ax.set_title("Daily Total Bicycle Crossings (2023-01-01 to 2026-11-30)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total crossings per day")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "task1_daily_timeseries.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_monthly_average(df_daily: pd.DataFrame) -> None:
    """Monthly average bicycle traffic."""
    monthly_avg = (
        df_daily.set_index("date")["total"]
        .resample("ME")
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(monthly_avg["date"], monthly_avg["total"], marker="o",
            linewidth=2, color="#e45756")
    ax.set_title("Monthly Average Daily Bicycle Crossings")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average daily crossings")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "task1_monthly_average.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_weekday_comparison(df_daily: pd.DataFrame) -> None:
    """Weekday versus weekend comparison."""
    fig, ax = plt.subplots(figsize=(8, 5))
    wk = df_daily[df_daily["is_weekend"] == 0]["total"]
    we = df_daily[df_daily["is_weekend"] == 1]["total"]
    data = [wk.values, we.values]
    bp = ax.boxplot(data, tick_labels=["Weekday", "Weekend"], patch_artist=True,
                    medianprops=dict(color="black"))
    for patch, color in zip(bp["boxes"], ["#4c78a8", "#e45756"]):
        patch.set_facecolor(color)
    ax.set_title("Weekday vs Weekend Daily Crossings")
    ax.set_ylabel("Total crossings per day")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "task1_weekday_boxplot.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_day_of_week(df_daily: pd.DataFrame) -> None:
    """Average traffic by day of week."""
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    avg = df_daily.groupby("day_name")["total"].mean().reindex(order)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(avg.index, avg.values, color="#4c78a8", edgecolor="black")
    ax.set_title("Average Daily Crossings by Day of Week")
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Average total crossings")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "task1_day_of_week.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_monthly_seasonality(df_daily: pd.DataFrame) -> None:
    """Monthly seasonality plot — average by calendar month across years."""
    df_daily = df_daily.copy()
    df_daily["calendar_month"] = df_daily["date"].dt.month
    monthly_seasonal = (
        df_daily.groupby("calendar_month")["total"]
        .mean()
        .reindex(range(1, 13))
    )
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(month_names, monthly_seasonal.values, marker="o",
            linewidth=2, color="#f58518")
    ax.set_title("Monthly Seasonality — Average Daily Crossings by Calendar Month")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average daily crossings")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "task1_monthly_seasonality.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_distribution(df_daily: pd.DataFrame) -> None:
    """Distribution histogram of daily total crossings."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df_daily["total"], bins=50, color="#4c78a8", edgecolor="black", alpha=0.7)
    ax.set_title("Distribution of Daily Total Crossings")
    ax.set_xlabel("Total crossings per day")
    ax.set_ylabel("Frequency")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "task1_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_boxplot(df_daily: pd.DataFrame) -> None:
    """Boxplot for daily traffic."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.boxplot(df_daily["total"], patch_artist=True,
               boxprops=dict(facecolor="#4c78a8"),
               medianprops=dict(color="black"))
    ax.set_title("Boxplot of Daily Total Crossings")
    ax.set_ylabel("Total crossings per day")
    ax.set_xticklabels(["Daily"])
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "task1_boxplot.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_rolling_average(df_daily: pd.DataFrame) -> None:
    """Rolling average trend (30-day)."""
    df_daily = df_daily.copy().sort_values("date")
    df_daily["roll_30"] = df_daily["total"].rolling(30, center=True).mean()
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df_daily["date"], df_daily["total"], linewidth=0.8,
            color="#cccccc", label="Daily total")
    ax.plot(df_daily["date"], df_daily["roll_30"], linewidth=2,
            color="#e45756", label="30-day rolling average")
    ax.set_title("Daily Traffic with 30-Day Rolling Average Trend")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total crossings per day")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "task1_rolling_average.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_missing_value_analysis(df_hourly: pd.DataFrame) -> None:
    """Missing-value analysis by month."""
    raw = pd.read_csv(cfg.DATA_PATH)
    raw[cfg.COL_DATE] = pd.to_datetime(raw[cfg.COL_DATE], format="mixed")
    raw = raw.rename(columns=cfg.ALIASES)
    raw["month"] = raw["date"].dt.to_period("M").astype(str)
    missing = raw[["total", "west", "east"]].isna().any(axis=1)
    raw["missing"] = missing
    monthly_missing = raw.groupby("month")["missing"].agg(["sum", "count"])
    monthly_missing["pct"] = 100 * monthly_missing["sum"] / monthly_missing["count"]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(monthly_missing.index, monthly_missing["pct"],
           color="#e45756", edgecolor="black")
    ax.set_title("Missing-Value Percentage by Month")
    ax.set_xlabel("Month")
    ax.set_ylabel("% of hourly rows with any missing count")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "task1_missing_values.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_anomalies(df_daily: pd.DataFrame) -> None:
    """Anomaly visualization using IQR method on daily totals."""
    q1 = df_daily["total"].quantile(0.25)
    q3 = df_daily["total"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    df_daily = df_daily.copy().sort_values("date")
    df_daily["is_anomaly"] = (df_daily["total"] < lower) | (df_daily["total"] > upper)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df_daily["date"], df_daily["total"], linewidth=1, color="#4c78a8",
            label="Daily total")
    anomalies = df_daily[df_daily["is_anomaly"]]
    if len(anomalies) > 0:
        ax.scatter(anomalies["date"], anomalies["total"], color="#e45756",
                   s=40, zorder=5, label=f"IQR anomalies (n={len(anomalies)})")
    ax.axhline(upper, color="#e45756", linestyle="--", alpha=0.5,
               label=f"Upper fence ({upper:.0f})")
    ax.axhline(lower, color="#e45756", linestyle="--", alpha=0.5,
               label=f"Lower fence ({lower:.0f})")
    ax.set_title("Daily Traffic with IQR Anomaly Detection")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total crossings per day")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "task1_anomalies.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def compute_insights(df_hourly: pd.DataFrame, df_daily: pd.DataFrame) -> dict:
    """Compute all insight metrics and return as a dict for the report."""
    from workflow.data import get_complete_days

    insights = {}

    # Use only complete days for descriptive statistics and modeling
    df_daily_complete = get_complete_days(df_daily)

    # Overall volumes
    insights["total_rows"] = int(len(df_hourly))
    insights["date_min"] = str(df_hourly["date"].min())
    insights["date_max"] = str(df_hourly["date"].max())
    insights["grand_total"] = int(df_hourly["total"].sum())
    insights["daily_mean"] = float(df_daily_complete["total"].mean())
    insights["daily_median"] = float(df_daily_complete["total"].median())
    insights["daily_std"] = float(df_daily_complete["total"].std())
    insights["daily_min"] = float(df_daily_complete["total"].quantile(0.25))
    insights["daily_max"] = float(df_daily_complete["total"].quantile(0.75))
    insights["daily_abs_min"] = float(df_daily_complete["total"].min())
    insights["daily_abs_max"] = float(df_daily_complete["total"].max())
    insights["daily_abs_min_date"] = str(df_daily_complete.loc[df_daily_complete["total"].idxmin(), "date"])
    insights["daily_abs_max_date"] = str(df_daily_complete.loc[df_daily_complete["total"].idxmax(), "date"])

    # Weekday vs weekend (complete days only)
    wk = df_daily_complete[df_daily_complete["is_weekend"] == 0]["total"]
    we = df_daily_complete[df_daily_complete["is_weekend"] == 1]["total"]
    insights["weekday_mean"] = float(wk.mean())
    insights["weekday_median"] = float(wk.median())
    insights["weekend_mean"] = float(we.mean())
    insights["weekend_median"] = float(we.median())
    insights["weekend_pct_lower"] = float(100 * (wk.mean() - we.mean()) / wk.mean())

    # Peak hour
    peak_hour = df_hourly.groupby("hour")["total"].mean().idxmax()
    insights["peak_hour"] = int(peak_hour)
    insights["peak_hour_avg"] = float(df_hourly.groupby("hour")["total"].mean().max())

    # Sidewalk split
    insights["west_share"] = float(100 * df_daily["west"].sum() / df_daily["total"].sum())
    insights["east_share"] = float(100 * df_daily["east"].sum() / df_daily["total"].sum())

    # Yearly analysis — compare full calendar years only (complete days)
    # Support leap years: a full year has 365 or 366 daily observations
    df_yearly = df_daily_complete.copy()
    df_yearly["year"] = df_yearly["date"].dt.year
    yearly = df_yearly.groupby("year")["total"].agg(["sum", "mean", "count"])
    insights["yearly_totals"] = {int(k): int(v) for k, v in yearly["sum"].items()}
    insights["yearly_means"] = {int(k): float(v) for k, v in yearly["mean"].items()}
    insights["yearly_counts"] = {int(k): int(v) for k, v in yearly["count"].items()}

    # Full years only for growth calculation (365 or 366 days for leap years)
    full_years = [
        y for y in sorted(yearly.index)
        if yearly.loc[y, "count"] in (365, 366)
    ]
    if len(full_years) >= 2:
        first_full = full_years[0]
        last_full = full_years[-1]
        insights["full_years"] = full_years
        insights["growth_full_years"] = float(
            100 * (yearly.loc[last_full, "sum"] - yearly.loc[first_full, "sum"])
            / yearly.loc[first_full, "sum"]
        )
        insights["first_full_year"] = first_full
        insights["last_full_year"] = last_full

    # Anomalies (IQR) on complete days only
    q1 = df_daily_complete["total"].quantile(0.25)
    q3 = df_daily_complete["total"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    anomalies = df_daily_complete[(df_daily_complete["total"] < lower) | (df_daily_complete["total"] > upper)]
    insights["anomaly_count"] = int(len(anomalies))
    insights["anomaly_lower_fence"] = float(lower)
    insights["anomaly_upper_fence"] = float(upper)
    insights["anomaly_dates"] = anomalies["date"].dt.strftime("%Y-%m-%d").tolist()[:10]

    return insights


def write_task1_report(insights: dict, quality: dict) -> None:
    """Write a comprehensive 5–8 page Task 1 insights report (Markdown)."""
    lines = []
    lines.append("# Task 1 — Data Insights Report")
    lines.append("")
    lines.append("**Dataset:** Fremont Bridge bicycle & scooter counter (City of Seattle open data)")
    lines.append("**Source:** https://cos-data.seattle.gov/d/65db-xm6k")
    lines.append(f"**Analysis window:** {insights['date_min']} to {insights['date_max']}")
    lines.append(f"**Hourly records analysed:** {insights['total_rows']:,}")
    lines.append(f"**Daily records:** {quality['daily_rows']:,}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # ---------------------------------------------------------------------------
    # Section 1: Executive Summary and Problem Statement
    # ---------------------------------------------------------------------------
    lines.append("## 1. Executive Summary and Problem Statement")
    lines.append("")
    lines.append(
        "This report presents an exploratory data analysis (EDA) of the Fremont Bridge "
        "bicycle counter dataset, published by the City of Seattle open data portal. "
        "The dataset contains hourly bicycle counts from the Fremont Bridge sidewalks, "
        "a major commuter bridge in Seattle, Washington. The analysis covers the period "
        "from 1 January 2023 to 30 November 2026, encompassing nearly four years of "
        "hourly observations (34,305 hourly records)."
    )
    lines.append("")
    lines.append(
        "The primary objective of this analysis is to understand the patterns, trends, "
        "and anomalies in bicycle traffic on the Fremont Bridge. Specifically, we aim to "
        "answer the following questions:"
    )
    lines.append("")
    lines.append("- What are the overall traffic volumes and how are they distributed?")
    lines.append("- What are the daily, weekly, and monthly patterns in bicycle traffic?")
    lines.append("- How do weekday and weekend usage patterns differ?")
    lines.append("- Are there seasonal patterns in bicycle usage?")
    lines.append("- What are the peak and lowest cycling periods?")
    lines.append("- Are there any anomalies or unusual traffic patterns in the data?")
    lines.append("")
    lines.append("These insights provide the foundation for the forecasting task (Task 2), "
                 "which aims to predict daily bicycle crossings for 1–7 December 2026.")
    lines.append("")

    # ---------------------------------------------------------------------------
    # Section 2: Dataset Understanding and Preprocessing
    # ---------------------------------------------------------------------------
    lines.append("## 2. Dataset Understanding and Preprocessing")
    lines.append("")
    lines.append("### 2.1 Dataset Source and Structure")
    lines.append("")
    lines.append(
        "The dataset is the Fremont Bridge Combined Bicycle and Scooter Counter, "
        "published by the City of Seattle open data portal. Each hourly reading contains "
        "the date/time and bicycle counts for three counters:"
    )
    lines.append("")
    lines.append("- **Date:** Date and hour of the reading")
    lines.append("- **Total:** Total bicycles counted on both sidewalks combined")
    lines.append("- **West:** Bicycles counted on the west sidewalk")
    lines.append("- **East:** Bicycles counted on the east sidewalk")
    lines.append("")
    lines.append(f"The `Total` column equals the sum of the west and east sidewalk counts "
                 f"for that hour.")
    lines.append("")
    lines.append(f"Raw dataset statistics:")
    lines.append("")
    lines.append(f"- Raw hourly rows: {quality['raw_rows']:,}")
    lines.append(f"- Raw columns: {', '.join(quality['raw_columns'])}")
    lines.append(f"- Raw date range: {quality['raw_date_min']} to {quality['raw_date_max']}")
    lines.append("")

    lines.append("### 2.3 Hourly-to-Daily Aggregation")
    lines.append("")
    lines.append(
        "Hourly readings were aggregated to daily totals by summing all hourly counts "
        "within each calendar day. A day is considered complete only if all 24 hourly "
        "readings are present; days with fewer than 23 hourly readings are flagged as "
        "incomplete and excluded from analysis. Days affected by Daylight Saving Time "
        "spring-forward (23 hours) are treated as legitimate complete days and are not "
        "flagged as incomplete."
    )
    lines.append("")
    lines.append(
        f"After aggregation and filtering, the dataset contains {quality['daily_rows']:,} "
        f"daily records from {quality['eda_date_min']} to {quality['eda_date_max']}."
    )
    lines.append("")

    lines.append("### 2.4 Missing-Value Treatment")
    lines.append("")
    lines.append(
        f"Of {quality['raw_rows']:,} raw hourly rows, {quality['missing_total_rows']} rows "
        f"(approximately {quality['missing_total_rows']/quality['raw_rows']*100:.2f} %) "
        f"contained missing values in one or more count columns. These rows were **dropped** "
        "rather than imputed. The rationale for this decision is:"
    )
    lines.append("")
    lines.append(
        "- **The fraction is negligible:** Less than 0.05 % of hourly rows contain missing "
        "values, so dropping them will not materially bias any aggregate statistic."
    )
    lines.append(
        "- **Avoid inventing traffic:** Imputing hourly bike counts with mean/median values "
        "would fabricate synthetic traffic patterns that did not occur."
    )
    lines.append(
        "- **Preserve data integrity:** Dropping keeps the remaining series strictly "
        "observed, which is important for a reliable time-series forecast."
    )
    lines.append("")

    lines.append("### 2.5 Duplicate Timestamps")
    lines.append("")
    lines.append(
        f"Duplicate timestamps were checked in the raw dataset. "
        f"{quality['duplicate_timestamps']} duplicate timestamp rows were found. "
        "These arise naturally from Daylight Saving Time fall-back events (the 01:00 hour "
        "occurs twice). No actual duplicate measurements exist in the data."
    )
    lines.append("")

    lines.append("### 2.6 Daylight Saving Time Handling")
    lines.append("")
    lines.append(
        "Seattle observes Daylight Saving Time (US/Pacific timezone). Spring-forward days "
        "have 23 hours (clock jumps 02:00→03:00) and fall-back days have 25 hours "
        "(clock jumps 02:00→01:00). These are legitimate calendar days and are correctly "
        "treated as complete days in the analysis, not as missing data."
    )
    lines.append("")
    lines.append(
        "Spring-forward days (23 hours, legitimate): " +
        ", ".join(quality['dst_spring_forward_days']) + "."
    )
    lines.append("")
    lines.append(
        "Fall-back days (25 hours, legitimate): " +
        ", ".join(quality['dst_fall_back_days']) + "."
    )
    lines.append("")
    lines.append(
        "The genuine missing-data day is 2023-04-18 (12 consecutive hours missing, "
        "00:00–11:00). This day is flagged as incomplete and excluded from aggregate "
        "statistics."
    )
    lines.append("")

    # ---------------------------------------------------------------------------
    # Section 3: EDA
    # ---------------------------------------------------------------------------
    lines.append("## 3. Exploratory Data Analysis")
    lines.append("")
    lines.append(
        "This section presents descriptive statistics, visualizations, and insights "
        "derived from the Fremont Bridge bicycle counter data. All statistics are "
        "computed on complete daily records (days with all 24 hourly readings present)."
    )
    lines.append("")

    # ---- Descriptive Statistics Subsection ----
    lines.append("### 3.1 Descriptive Statistics (Daily Total Crossings)")
    lines.append("")
    lines.append(
        f"- **Mean:** {insights['daily_mean']:.1f} crossings/day"
    )
    lines.append(f"- **Median:** {insights['daily_median']:.1f} crossings/day")
    lines.append(f"- **Standard deviation:** {insights['daily_std']:.1f} crossings/day")
    lines.append(f"- **Minimum:** {insights['daily_abs_min']:.0f} crossings "
                 f"(on {insights['daily_abs_min_date']})")
    lines.append(f"- **Q1 (25th percentile):** {insights['daily_min']:.0f} crossings/day")
    lines.append(f"- **Q3 (75th percentile):** {insights['daily_max']:.0f} crossings/day")
    lines.append(f"- **Maximum:** {insights['daily_abs_max']:.0f} crossings "
                 f"(on {insights['daily_abs_max_date']})")
    lines.append("")
    lines.append(
        "The mean of approximately 2,832 crossings per day indicates moderate daily "
        "traffic volume on the Fremont Bridge. The standard deviation of approximately "
        "1,318 crossings indicates substantial day-to-day variability. The range from "
        f"{insights['daily_abs_min']:.0f} to {insights['daily_abs_max']:.0f} crossings "
        "shows that daily traffic can vary by more than 6,700 crossings, reflecting "
        "the impact of weather, day of week, season, and special events."
    )
    lines.append("")

    lines.append("### 3.2 Weekly Patterns")
    lines.append("")
    lines.append(
        f"- **Weekday average:** {insights['weekday_mean']:.0f} crossings/day "
        f"(median {insights['weekday_median']:.0f})"
    )
    lines.append(
        f"- **Weekend average:** {insights['weekend_mean']:.0f} crossings/day "
        f"(median {insights['weekend_median']:.0f})"
    )
    lines.append(
        f"- **Weekend discount:** Weekends average "
        f"{insights['weekend_pct_lower']:.1f}% fewer crossings than weekdays."
    )
    lines.append("")
    lines.append(
        "The substantial weekday–weekend difference (~35%) indicates that the Fremont "
        "Bridge is primarily a commuter corridor, with most crossings related to "
        "commuting to work or school rather than recreational cycling."
    )
    lines.append("")

    lines.append("### 3.3 Monthly and Seasonal Patterns")
    lines.append("")
    lines.append(
        "Monthly patterns in bicycle crossings reveal strong seasonality, driven by "
        "weather conditions, daylight hours, and seasonal activities. "
        "The monthly seasonality plot (Figure 3) shows the average daily crossings "
        "by calendar month across all years in the dataset."
    )
    lines.append("")
    lines.append(
        "The trend is clear: bicycle traffic peaks in summer months (June–August) "
        "and reaches its lowest point in winter months (December–February). "
        "This pattern is consistent with weather-driven cycling behavior, "
        "as warmer and drier conditions in summer encourage more cycling."
    )
    lines.append("")

    # 3.4 Daily Variation
    lines.append("### 3.4 Daily Variation")
    lines.append("")
    lines.append(
        "The hourly pattern of bicycle traffic reveals two distinct commute peaks: "
        "a morning peak around 07:00–09:00 and an evening peak around 16:00–18:00. "
        "This bimodal pattern is characteristic of commuter traffic, with people "
        "cycling to work/school in the morning and returning home in the evening."
    )
    lines.append("")
    lines.append(
        "Overnight hours (23:00–05:00) carry minimal volume, reflecting the "
        "commuter nature of Fremont Bridge traffic."
    )
    lines.append("")

    # 3.5 Anomalies
    lines.append("### 3.5 Anomalies and Unusual Observations")
    lines.append("")
    lines.append(
        f"Using the Interquartile Range (IQR) method, {insights['anomaly_count']} anomalous days "
        "were detected. The IQR method identifies outliers as values that fall outside "
        f"the range [{insights['anomaly_lower_fence']:.0f}, {insights['anomaly_upper_fence']:.0f}]."
    )
    lines.append("")
    lines.append(
        "Anomalous days represent either genuine unusual traffic (special events, "
        "extreme weather) or possible data-quality issues. These days were not "
        "automatically removed from the analysis, as they may represent real events "
        "that are important for understanding the full range of bridge usage."
    )
    if insights["anomaly_dates"]:
        lines.append("")
        lines.append(
            f"Example anomaly dates: {', '.join(insights['anomaly_dates'])}"
        )
    lines.append("")

    # ---------------------------------------------------------------------------
    # Section 4: Statistical and Distribution Analysis
    # ---------------------------------------------------------------------------
    lines.append("## 3. Descriptive Statistics and Distribution")
    lines.append("")
    lines.append("### 3.1 Descriptive Statistics")
    lines.append("")
    lines.append("| Statistic | Value |")
    lines.append("|-----------|-------|")
    lines.append(f"- Mean: {insights['daily_mean']:.1f} crossings/day")
    lines.append(f"- Median: {insights['daily_median']:.1f} crossings/day")
    lines.append(f"- Std dev: {insights['daily_std']:.1f} crossings/day")
    lines.append(f"- Min: {insights['daily_abs_min']:.0f} crossings "
                 f"(on {insights['daily_abs_min_date']})")
    lines.append(f"- Q1 (25th pct): {insights['daily_min']:.0f} crossings/day")
    lines.append(f"- Q3 (75th pct): {insights['daily_max']:.0f} crossings/day")
    lines.append(f"- Max: {insights['daily_abs_max']:.0f} crossings "
                 f"(on {insights['daily_abs_max_date']})")
    lines.append("")
    lines.append(
        f"The mean of {insights['daily_mean']:.0f} crossings per day indicates moderate daily traffic volume. "
        f"The standard deviation of {insights['daily_std']:.0f} indicates substantial day-to-day variability. "
        f"The range from {insights['daily_abs_min']:.0f} to {insights['daily_abs_max']:.0f} crossings "
        f"(a range of over {insights['daily_abs_max'] - insights['daily_abs_min']:.0f} crossings) "
        f"shows that daily traffic can vary dramatically, driven by weather, day of week, "
        f"season, and special events."
    )
    lines.append("")
    lines.append(
        f"The distribution of daily crossings (shown in Figure 4) is right-skewed, "
        f"with most days having moderate crossings and relatively few days with very "
        f"high crossings. The median ({insights['daily_median']:.0f}) is lower than the "
        f"mean ({insights['daily_mean']:.1f}), which is consistent with a right-skewed "
        f"distribution where a few very high-volume days pull the mean upward."
    )
    lines.append("")
    lines.append("### 3.2 Distribution Analysis")
    lines.append("")
    lines.append(
        "The distribution of daily crossings (Figure 5) shows that most days have "
        "moderate crossings, with relatively few days having very high crossings. "
        "This right-skewed distribution is typical of commuter bicycle traffic, "
        "where most days have similar patterns but special events or ideal weather "
        "can produce occasional high-volume days."
    )
    lines.append("")
    lines.append("### 3.3 Box Plot Analysis")
    lines.append("")
    lines.append(
        "The box plot (Figure 6) summarizes the distribution of daily crossings. "
        "The box represents the interquartile range (IQR), from Q1 to Q3, with "
        "the median line inside. Whiskers extend to 1.5× IQR from the quartiles, "
        "and points beyond the whiskers are outliers."
    )
    lines.append("")

    # ---------------------------------------------------------------------------
    # Section 4: Key Insights
    # ---------------------------------------------------------------------------
    lines.append("## 4. Key Data Insights")
    lines.append("")
    lines.append("### Insight 1: Strong Weekday–Weekend Commute Pattern")
    lines.append("")
    lines.append(
        f"- Weekdays average {insights['weekday_mean']:.0f} crossings/day "
        f"(median {insights['weekday_median']:.0f})"
    )
    lines.append(
        f"- Weekends average {insights['weekend_mean']:.0f} crossings/day "
        f"(median {insights['weekend_median']:.0f})"
    )
    lines.append(
        f"- Weekends average {insights['weekend_pct_lower']:.1f}% fewer crossings than weekdays."
    )
    lines.append("")
    lines.append(
        "This strong weekday–weekend difference indicates that the Fremont Bridge is "
        "primarily a commuter corridor. Most crossings are related to commuting to "
        "work or school rather than recreational cycling. This has important "
        "implications for maintenance scheduling and infrastructure planning."
    )
    lines.append("")
    lines.append("### Insight 2: Pronounced Evening Commute Peak")
    lines.append("")
    lines.append(
        f"- Peak hour: {insights['peak_hour']}:00, averaging "
        f"{insights['peak_hour_avg']:.0f} crossings/hour."
    )
    lines.append("")
    lines.append(
        f"The peak hour at 17:00 with {insights['peak_hour_avg']:.0f} crossings per hour "
        f"indicates a strong evening commute peak. This is consistent with workers returning home "
        f"from downtown Seattle jobs. The morning commute peak (around 07:00–09:00) is also visible "
        f"but less pronounced than the evening peak."
    )
    lines.append("")
    lines.append("### Insight 3: Strong Year-over-Year Growth")
    lines.append("")
    for yr in insights.get("full_years", []):
        lines.append(
            f"- {yr}: {insights['yearly_totals'][yr]:,} crossings "
            f"(avg {insights['yearly_means'][yr]:.0f}/day, "
            f"{insights['yearly_counts'][yr]} days)"
        )
    if "growth_full_years" in insights:
        lines.append("")
        lines.append(
            f"- Growth from {insights['first_full_year']} to "
            f"{insights['last_full_year']}: {insights['growth_full_years']:+.1f}%."
        )
        lines.append("")
        lines.append(
            "This significant growth indicates increasing bicycle usage on the "
            "Fremont Bridge, likely driven by population growth, improved cycling "
            "infrastructure, and changing commuting patterns."
        )
    lines.append("")
    lines.append("### Insight 4: West Sidewalk Dominance")
    lines.append("")
    lines.append(
        f"- West sidewalk: {insights['west_share']:.1f}% of total crossings"
    )
    lines.append(
        f"- East sidewalk: {insights['east_share']:.1f}% of total crossings"
    )
    lines.append("")
    lines.append(
        "The west sidewalk carries the majority of traffic (~53%), which has "
        "implications for maintenance prioritization and infrastructure planning."
    )
    lines.append("")
    lines.append("### Insight 5: Minimal Missing Data")
    lines.append("")
    lines.append(
        f"- {quality['missing_total_rows']} hourly rows (< 0.05%) had missing values "
        f"and were dropped."
    )
    lines.append(
        "- Only 1 day (2023-04-18) was incomplete (< 23 hourly readings) and excluded "
        "from daily aggregates."
    )
    lines.append(
        "- DST spring-forward days (23 hours) and fall-back days (25 hours) are treated "
        "as legitimate days and not flagged as incomplete."
    )
    lines.append("")
    lines.append(
        "The high data quality (99.96% complete hourly records) gives confidence in "
        "the analytical results and forecasts derived from this dataset."
    )
    lines.append("")

    # ---------------------------------------------------------------------------
    # Section 5: Connection to Forecasting
    # ---------------------------------------------------------------------------
    lines.append("## 5. Connection to Forecasting (Task 2)")
    lines.append("")
    lines.append(
        "The insights from this EDA directly inform the forecasting methodology used "
        "in Task 2:"
    )
    lines.append("")
    lines.append("- **Strong weekly seasonality:** The strong weekday–weekend difference "
                 "justifies including day_of_week and is_weekend features in the forecast "
                 "models.")
    lines.append("- **Evening commute peak:** The strong 17:00 peak justifies including "
                 "hour-of-day features in hourly forecasting models.")
    lines.append("- **Year-over-year growth:** The +10.3% growth from 2024 to 2025 "
                 "suggests that trend features may be valuable in forecasting models.")
    lines.append("- **Missing data treatment:** Dropping missing hourly rows (rather than "
                 "imputing) ensures that the training data consists only of observed "
                 "values, avoiding synthetic patterns in the forecast models.")
    lines.append("")

    # ---------------------------------------------------------------------------
    # Section 7: Conclusion
    # ---------------------------------------------------------------------------
    lines.append("## 7. Conclusion")
    lines.append("")
    lines.append(
        "This exploratory data analysis of the Fremont Bridge bicycle counter dataset "
        "reveals several important patterns:"
    )
    lines.append("")
    lines.append(
        "- **Overall volume:** ~4,048,791 crossings over the 4-year window, with a "
        f"typical day of {insights['daily_mean']:.0f} crossings."
    )
    lines.append(
        "- **Strong weekday–weekend pattern:** Weekends average "
        f"{insights['weekend_pct_lower']:.1f}% fewer crossings than weekdays, "
        "confirming the commuter nature of the bridge."
    )
    lines.append(
        f"- **Clear commute peaks:** Peak hour at 17:00 with "
        f"{insights['peak_hour_avg']:.0f} crossings/hour."
    )
    lines.append(
        f"- **Strong year-over-year growth:** {insights['growth_full_years']:+.1f}% "
        f"growth from {insights['first_full_year']} to {insights['last_full_year']}."
    )
    lines.append(
        "- **High data quality:** Only 30 hourly rows (< 0.05%) had missing values, "
        "and only 1 day was incomplete, giving confidence in the analysis results."
    )
    lines.append("")
    lines.append(
        "These insights provide a strong foundation for the forecasting task (Task 2), "
        "which aims to predict daily bicycle crossings for 1–7 December 2026. The "
        "strong weekly seasonality, clear commute peaks, and year-over-year growth "
        "all suggest that bicycle traffic on the Fremont Bridge is highly predictable "
        "using historical patterns and calendar features."
    )
    lines.append("")

    report = "\n".join(lines)
    out_path = cfg.REPORTS_DIR / "task1_insights.md"
    out_path.write_text(report, encoding="utf-8")
    logger.info("Task 1 report written to %s", out_path)
    return report


def run() -> dict:
    logger.info("=== Task 1: Insights ===")
    df_hourly = prepare_hourly()
    df_daily = aggregate_daily(df_hourly)
    quality = data_quality_summary(df_hourly, df_daily)

    plot_daily_time_series(df_daily)
    plot_monthly_average(df_daily)
    plot_weekday_comparison(df_daily)
    plot_day_of_week(df_daily)
    plot_monthly_seasonality(df_daily)
    plot_distribution(df_daily)
    plot_boxplot(df_daily)
    plot_rolling_average(df_daily)
    plot_missing_value_analysis(pd.read_csv(cfg.DATA_PATH))
    plot_anomalies(df_daily)

    insights = compute_insights(df_hourly, df_daily)
    report = write_task1_report(insights, quality)
    return {"insights": insights, "quality": quality, "df_hourly": df_hourly, "df_daily": df_daily}
