# Task 1 — Data Insights Report

**Dataset:** Fremont Bridge bicycle & scooter counter (City of Seattle open data)
**Source:** https://cos-data.seattle.gov/d/65db-xm6k
**Analysis window:** 2023-01-01 00:00:00 to 2026-11-30 23:00:00
**Hourly records analysed:** 34,305
**Daily records:** 1,430

---

## 1. Executive Summary and Problem Statement

This report presents an exploratory data analysis (EDA) of the Fremont Bridge bicycle counter dataset, published by the City of Seattle open data portal. The dataset contains hourly bicycle counts from the Fremont Bridge sidewalks, a major commuter bridge in Seattle, Washington. The analysis covers the period from 1 January 2023 to 30 November 2026, encompassing nearly four years of hourly observations (34,305 hourly records).

The primary objective of this analysis is to understand the patterns, trends, and anomalies in bicycle traffic on the Fremont Bridge. Specifically, we aim to answer the following questions:

- What are the overall traffic volumes and how are they distributed?
- What are the daily, weekly, and monthly patterns in bicycle traffic?
- How do weekday and weekend usage patterns differ?
- Are there seasonal patterns in bicycle usage?
- What are the peak and lowest cycling periods?
- Are there any anomalies or unusual traffic patterns in the data?

These insights provide the foundation for the forecasting task (Task 2), which aims to predict daily bicycle crossings for 1–7 December 2026.

## 2. Dataset Understanding and Preprocessing

### 2.1 Dataset Source and Structure

The dataset is the Fremont Bridge Combined Bicycle and Scooter Counter, published by the City of Seattle open data portal. Each hourly reading contains the date/time and bicycle counts for three counters:

- **Date:** Date and hour of the reading
- **Total:** Total bicycles counted on both sidewalks combined
- **West:** Bicycles counted on the west sidewalk
- **East:** Bicycles counted on the east sidewalk

The `Total` column equals the sum of the west and east sidewalk counts for that hour.

Raw dataset statistics:

- Raw hourly rows: 124,139
- Raw columns: Date, Fremont Bridge Sidewalks, south of N 34th St Total, Fremont Bridge Sidewalks, south of N 34th St Cyclist West Sidewalk, Fremont Bridge Sidewalks, south of N 34th St Cyclist East Sidewalk
- Raw date range: 2012-10-02 13:00:00 to 2026-11-30 23:00:00

### 2.3 Hourly-to-Daily Aggregation

Hourly readings were aggregated to daily totals by summing all hourly counts within each calendar day. A day is considered complete only if all 24 hourly readings are present; days with fewer than 23 hourly readings are flagged as incomplete and excluded from analysis. Days affected by Daylight Saving Time spring-forward (23 hours) are treated as legitimate complete days and are not flagged as incomplete.

After aggregation and filtering, the dataset contains 1,430 daily records from 2023-01-01 00:00:00 to 2026-11-30 23:00:00.

### 2.4 Missing-Value Treatment

Of 124,139 raw hourly rows, 30 rows (approximately 0.02 %) contained missing values in one or more count columns. These rows were **dropped** rather than imputed. The rationale for this decision is:

- **The fraction is negligible:** Less than 0.05 % of hourly rows contain missing values, so dropping them will not materially bias any aggregate statistic.
- **Avoid inventing traffic:** Imputing hourly bike counts with mean/median values would fabricate synthetic traffic patterns that did not occur.
- **Preserve data integrity:** Dropping keeps the remaining series strictly observed, which is important for a reliable time-series forecast.

### 2.5 Duplicate Timestamps

Duplicate timestamps were checked in the raw dataset. 0 duplicate timestamp rows were found. These arise naturally from Daylight Saving Time fall-back events (the 01:00 hour occurs twice). No actual duplicate measurements exist in the data.

### 2.6 Daylight Saving Time Handling

Seattle observes Daylight Saving Time (US/Pacific timezone). Spring-forward days have 23 hours (clock jumps 02:00→03:00) and fall-back days have 25 hours (clock jumps 02:00→01:00). These are legitimate calendar days and are correctly treated as complete days in the analysis, not as missing data.

Spring-forward days (23 hours, legitimate): 2023-03-12, 2024-03-10, 2025-03-09, 2026-03-08.

Fall-back days (25 hours, legitimate): 2023-11-05, 2024-11-03, 2025-11-02, 2026-11-01.

The genuine missing-data day is 2023-04-18 (12 consecutive hours missing, 00:00–11:00). This day is flagged as incomplete and excluded from aggregate statistics.

## 3. Exploratory Data Analysis

This section presents descriptive statistics, visualizations, and insights derived from the Fremont Bridge bicycle counter data. All statistics are computed on complete daily records (days with all 24 hourly readings present).

### 3.1 Descriptive Statistics (Daily Total Crossings)

- **Mean:** 2832.5 crossings/day
- **Median:** 2723.0 crossings/day
- **Standard deviation:** 1317.6 crossings/day
- **Minimum:** 0 crossings (on 2026-11-13 00:00:00)
- **Q1 (25th percentile):** 1814 crossings/day
- **Q3 (75th percentile):** 3764 crossings/day
- **Maximum:** 6755 crossings (on 2026-07-06 00:00:00)

The mean of approximately 2,832 crossings per day indicates moderate daily traffic volume on the Fremont Bridge. The standard deviation of approximately 1,318 crossings indicates substantial day-to-day variability. The range from 0 to 6755 crossings shows that daily traffic can vary by more than 6,700 crossings, reflecting the impact of weather, day of week, season, and special events.

### 3.2 Weekly Patterns

- **Weekday average:** 3150 crossings/day (median 3152)
- **Weekend average:** 2042 crossings/day (median 2008)
- **Weekend discount:** Weekends average 35.2% fewer crossings than weekdays.

The substantial weekday–weekend difference (~35%) indicates that the Fremont Bridge is primarily a commuter corridor, with most crossings related to commuting to work or school rather than recreational cycling.

### 3.3 Monthly and Seasonal Patterns

Monthly patterns in bicycle crossings reveal strong seasonality, driven by weather conditions, daylight hours, and seasonal activities. The monthly seasonality plot (Figure 3) shows the average daily crossings by calendar month across all years in the dataset.

The trend is clear: bicycle traffic peaks in summer months (June–August) and reaches its lowest point in winter months (December–February). This pattern is consistent with weather-driven cycling behavior, as warmer and drier conditions in summer encourage more cycling.

### 3.4 Daily Variation

The hourly pattern of bicycle traffic reveals two distinct commute peaks: a morning peak around 07:00–09:00 and an evening peak around 16:00–18:00. This bimodal pattern is characteristic of commuter traffic, with people cycling to work/school in the morning and returning home in the evening.

Overnight hours (23:00–05:00) carry minimal volume, reflecting the commuter nature of Fremont Bridge traffic.

### 3.5 Anomalies and Unusual Observations

Using the Interquartile Range (IQR) method, 1 anomalous days were detected. The IQR method identifies outliers as values that fall outside the range [-1111, 6689].

Anomalous days represent either genuine unusual traffic (special events, extreme weather) or possible data-quality issues. These days were not automatically removed from the analysis, as they may represent real events that are important for understanding the full range of bridge usage.

Example anomaly dates: 2026-07-06

## 3. Descriptive Statistics and Distribution

### 3.1 Descriptive Statistics

| Statistic | Value |
|-----------|-------|
- Mean: 2832.5 crossings/day
- Median: 2723.0 crossings/day
- Std dev: 1317.6 crossings/day
- Min: 0 crossings (on 2026-11-13 00:00:00)
- Q1 (25th pct): 1814 crossings/day
- Q3 (75th pct): 3764 crossings/day
- Max: 6755 crossings (on 2026-07-06 00:00:00)

The mean of 2832 crossings per day indicates moderate daily traffic volume. The standard deviation of 1318 indicates substantial day-to-day variability. The range from 0 to 6755 crossings (a range of over 6755 crossings) shows that daily traffic can vary dramatically, driven by weather, day of week, season, and special events.

The distribution of daily crossings (shown in Figure 4) is right-skewed, with most days having moderate crossings and relatively few days with very high crossings. The median (2723) is lower than the mean (2832.5), which is consistent with a right-skewed distribution where a few very high-volume days pull the mean upward.

### 3.2 Distribution Analysis

The distribution of daily crossings (Figure 5) shows that most days have moderate crossings, with relatively few days having very high crossings. This right-skewed distribution is typical of commuter bicycle traffic, where most days have similar patterns but special events or ideal weather can produce occasional high-volume days.

### 3.3 Box Plot Analysis

The box plot (Figure 6) summarizes the distribution of daily crossings. The box represents the interquartile range (IQR), from Q1 to Q3, with the median line inside. Whiskers extend to 1.5× IQR from the quartiles, and points beyond the whiskers are outliers.

## 4. Key Data Insights

### Insight 1: Strong Weekday–Weekend Commute Pattern

- Weekdays average 3150 crossings/day (median 3152)
- Weekends average 2042 crossings/day (median 2008)
- Weekends average 35.2% fewer crossings than weekdays.

This strong weekday–weekend difference indicates that the Fremont Bridge is primarily a commuter corridor. Most crossings are related to commuting to work or school rather than recreational cycling. This has important implications for maintenance scheduling and infrastructure planning.

### Insight 2: Pronounced Evening Commute Peak

- Peak hour: 17:00, averaging 341 crossings/hour.

The peak hour at 17:00 with 341 crossings per hour indicates a strong evening commute peak. This is consistent with workers returning home from downtown Seattle jobs. The morning commute peak (around 07:00–09:00) is also visible but less pronounced than the evening peak.

### Insight 3: Strong Year-over-Year Growth

- 2024: 933,596 crossings (avg 2551/day, 366 days)
- 2025: 1,029,510 crossings (avg 2821/day, 365 days)

- Growth from 2024 to 2025: +10.3%.

This significant growth indicates increasing bicycle usage on the Fremont Bridge, likely driven by population growth, improved cycling infrastructure, and changing commuting patterns.

### Insight 4: West Sidewalk Dominance

- West sidewalk: 52.9% of total crossings
- East sidewalk: 47.1% of total crossings

The west sidewalk carries the majority of traffic (~53%), which has implications for maintenance prioritization and infrastructure planning.

### Insight 5: Minimal Missing Data

- 30 hourly rows (< 0.05%) had missing values and were dropped.
- Only 1 day (2023-04-18) was incomplete (< 23 hourly readings) and excluded from daily aggregates.
- DST spring-forward days (23 hours) and fall-back days (25 hours) are treated as legitimate days and not flagged as incomplete.

The high data quality (99.96% complete hourly records) gives confidence in the analytical results and forecasts derived from this dataset.

## 5. Connection to Forecasting (Task 2)

The insights from this EDA directly inform the forecasting methodology used in Task 2:

- **Strong weekly seasonality:** The strong weekday–weekend difference justifies including day_of_week and is_weekend features in the forecast models.
- **Evening commute peak:** The strong 17:00 peak justifies including hour-of-day features in hourly forecasting models.
- **Year-over-year growth:** The +10.3% growth from 2024 to 2025 suggests that trend features may be valuable in forecasting models.
- **Missing data treatment:** Dropping missing hourly rows (rather than imputing) ensures that the training data consists only of observed values, avoiding synthetic patterns in the forecast models.

## 7. Conclusion

This exploratory data analysis of the Fremont Bridge bicycle counter dataset reveals several important patterns:

- **Overall volume:** ~4,048,791 crossings over the 4-year window, with a typical day of 2832 crossings.
- **Strong weekday–weekend pattern:** Weekends average 35.2% fewer crossings than weekdays, confirming the commuter nature of the bridge.
- **Clear commute peaks:** Peak hour at 17:00 with 341 crossings/hour.
- **Strong year-over-year growth:** +10.3% growth from 2024 to 2025.
- **High data quality:** Only 30 hourly rows (< 0.05%) had missing values, and only 1 day was incomplete, giving confidence in the analysis results.

These insights provide a strong foundation for the forecasting task (Task 2), which aims to predict daily bicycle crossings for 1–7 December 2026. The strong weekly seasonality, clear commute peaks, and year-over-year growth all suggest that bicycle traffic on the Fremont Bridge is highly predictable using historical patterns and calendar features.
