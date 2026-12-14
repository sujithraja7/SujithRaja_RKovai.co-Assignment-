# Data Quality Report

**Dataset:** Fremont Bridge bicycle & scooter counter (City of Seattle open data)
**Raw rows:** 124,139
**Raw columns:** Date, Fremont Bridge Sidewalks, south of N 34th St Total, Fremont Bridge Sidewalks, south of N 34th St Cyclist West Sidewalk, Fremont Bridge Sidewalks, south of N 34th St Cyclist East Sidewalk
**Raw date range:** 2012-10-02 13:00:00 to 2026-11-30 23:00:00

## 1. Record counts after cleaning

- Raw hourly rows: 124,139
- Rows in EDA window (2023-01-01 to 2026-11-30): 34,305
- Daily aggregates: 1,430

## 2. Missing values

- Missing `total` rows: 30
- Missing `west` rows: 30
- Missing `east` rows: 30
All rows with any missing count value were dropped (< 0.03 % of the dataset).

## 3. Duplicate timestamps

- Duplicate timestamps: 0

## 4. Data validity

- Negative count hours: 0
- Zero-count hours: 485
- Zero-count days: 5
- Incomplete days (genuinely missing sensor data): 1
  Incomplete dates: 2023-04-18

## 5. Zero-count day investigation

- Total zero-count days: 5
- Zero-count dates: 2026-11-13, 2026-11-14, 2026-11-15, 2026-11-16, 2026-11-17
- Consecutive zero-count runs:
  - 2026-11-13 to 2026-11-17 (5 day(s))
- November 2026 zero-count run: 2026-11-13 to 2026-11-17 (5 consecutive days)
  These 5 consecutive zero-count days (13–17 November 2026) do NOT coincide with a DST transition (Seattle DST fall-back in 2026 occurred on 1 November). They are retained as valid observations but flagged for possible counter outage; they are NOT automatically assumed to be sensor failure without corroborating evidence.

## 6. Seattle Daylight-Saving Time handling

Seattle observes DST (US/Pacific). Spring-forward days have 23 hours (clock jumps 02:00→03:00) and fall-back days have 25 hours (clock jumps 02:00→01:00). These are legitimate calendar days and are correctly handled:

- Spring-forward days (23 hours, legitimate):
  - 2023-03-12
  - 2024-03-10
  - 2025-03-09
  - 2026-03-08

- Fall-back days (25 hours, legitimate):
  - 2023-11-05
  - 2024-11-03
  - 2025-11-02
  - 2026-11-01

Missing-data day (genuine sensor gap): 2023-04-18 (12 consecutive hours missing, 00:00–11:00).

## 7. EDA window coverage

- Start: 2023-01-01 00:00:00
- End: 2026-11-30 23:00:00
Note: The window uses an exclusive upper boundary (2026-12-01) so that ALL 24 hours of 30 November 2026 are included.

## 8. Treatment decisions

- Missing values: dropped (negligible fraction; avoids inventing synthetic traffic).
- Incomplete days: flagged with `is_complete` / `n_hours` in daily output; EXCLUDED from descriptive statistics and model training to avoid treating partial-day totals as full-day observations.
- Duplicates: none found; pipeline reports count if any appear in future data.
- Zero counts: retained as valid observations (could represent genuine low traffic or sensor issues; investigated via anomaly analysis, not deleted).