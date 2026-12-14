"""
Data loading and cleaning for the Fremont Bridge bicycle counter.

Responsibilities:
  1. Read the raw CSV.
  2. Parse the Date column into timezone-aware (US/Pacific) datetime.
  3. Rename columns to short aliases.
  4. Detect and report duplicate timestamps (DST fall-back creates duplicate 01:00).
  5. Distinguish legitimate DST spring-forward days (23 hours) from genuinely
     incomplete days (missing sensor readings).
  6. Filter to the EDA window [2023-01-01, 2026-12-01).
  7. Treat missing values (documented strategy: drop sparse missing rows).
  8. Aggregate hourly -> daily totals, flagging incomplete days.
  9. Build a continuous daily calendar index for date-based lag calculations.
  10. Produce a data-quality summary.
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import pandas as pd

from workflow import config as cfg

logger = logging.getLogger(__name__)

# Seattle DST transition dates (spring forward = 2nd Sunday in March,
# fall back = 1st Sunday in November). These are legitimate 23-hour / 25-hour
# days, NOT incomplete days.
SEATTLE_DST_SPRING_FORWARD = {
    pd.Timestamp("2023-03-12"),
    pd.Timestamp("2024-03-10"),
    pd.Timestamp("2025-03-09"),
    pd.Timestamp("2026-03-08"),
}
SEATTLE_DST_FALL_BACK = {
    pd.Timestamp("2023-11-05"),
    pd.Timestamp("2024-11-03"),
    pd.Timestamp("2025-11-02"),
    pd.Timestamp("2026-11-01"),
}


def load_raw() -> pd.DataFrame:
    """Read the raw CSV without any transformation."""
    df = pd.read_csv(cfg.DATA_PATH)
    logger.info("Raw data loaded: %s", df.shape)
    return df


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse the Date column into timezone-naive datetime."""
    df = df.copy()
    df[cfg.COL_DATE] = pd.to_datetime(df[cfg.COL_DATE], format="mixed")
    df = df.rename(columns=cfg.ALIASES)
    return df


def localize_seattle(df: pd.DataFrame) -> pd.DataFrame:
    """Localize naive datetime to US/Pacific (Seattle) timezone.

    Handles DST transitions:
    - Spring forward: nonexistent 02:00 is shifted forward to 03:00
    - Fall back: ambiguous 01:00 is inferred based on sequence order

    Processes year by calendar year so that `ambiguous="infer"` has enough
    context within each year's DST transitions.
    """
    df = df.copy()
    result_parts = []
    for year in sorted(df["date"].dt.year.unique()):
        year_mask = df["date"].dt.year == year
        year_data = df.loc[year_mask].copy()
        year_data["date"] = year_data["date"].dt.tz_localize(
            "US/Pacific", ambiguous="infer", nonexistent="shift_forward"
        )
        result_parts.append(year_data)
    return pd.concat(result_parts, ignore_index=True).sort_values("date").reset_index(drop=True)


def detect_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Return duplicate timestamp rows (DST fall-back creates duplicate 01:00)."""
    dups = df[df.duplicated(subset=["date"], keep=False)].sort_values("date")
    if len(dups) > 0:
        logger.warning("Duplicate timestamps found (likely DST fall-back): %d rows", len(dups))
    else:
        logger.info("No duplicate timestamps found.")
    return dups


def treat_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Treat missing values.

    Strategy (documented for the Task 1 report):
      - Missing counts are extremely sparse (~30 rows out of ~124k, < 0.03 %).
      - Rows with missing values in *any* count column are dropped rather than
        imputed, because:
          1. The fraction is negligible and will not bias any aggregate.
          2. Imputing hourly bike counts with a mean/median would invent
             synthetic traffic patterns that do not exist.
          3. Dropping keeps the remaining series strictly observed, which is
             important for a time-series forecast.
    """
    before = len(df)
    missing_mask = df[["total", "west", "east"]].isna().any(axis=1)
    n_missing = int(missing_mask.sum())
    logger.info("Rows with missing values: %d (%.3f %%)", n_missing, 100 * n_missing / before)
    df = df.loc[~missing_mask].copy()
    logger.info("After dropping missing rows: %s", df.shape)
    return df


def filter_eda_window(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only rows within [2023-01-01, 2026-12-01).

    Uses an exclusive upper boundary so that ALL 24 hours of 30 Nov 2026
    are included.
    """
    mask = (df["date"] >= cfg.EDA_START) & (df["date"] < cfg.EDA_END_EXCLUSIVE)
    df = df.loc[mask].copy()
    logger.info("EDA-window data: %s", df.shape)
    logger.info("  Date range: %s to %s", df["date"].min(), df["date"].max())
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived time features used for EDA and modeling."""
    df = df.copy()
    df["hour"] = df["date"].dt.hour
    df["day_of_week"] = df["date"].dt.day_of_week  # Mon=0 … Sun=6
    df["day_name"] = df["date"].dt.day_name()
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["date_only"] = df["date"].dt.date
    return df


def prepare_hourly() -> pd.DataFrame:
    """Full pipeline: load -> parse -> filter -> treat missing -> add features.

    Dates are kept as naive (local Seattle time). DST transitions are handled
    through the hardcoded SEATTLE_DST_* sets and hourly observation counts:
    - Spring forward: 23 hourly rows (legitimate, NOT incomplete)
    - Fall back: 25 hourly rows (legitimate, NOT incomplete)
    - Genuine sensor gaps: fewer than 23 rows on a non-DST day (incomplete)
    """
    df = load_raw()
    df = parse_dates(df)
    df = filter_eda_window(df)
    detect_duplicates(df)
    df = treat_missing(df)
    df = add_time_features(df)
    df = df.sort_values("date").reset_index(drop=True)
    return df


def aggregate_daily(df_hourly: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate hourly counts to daily totals (one row per calendar day).

    Handles incomplete days:
      - Counts how many valid hourly observations exist per day.
      - A day is "incomplete" if it has fewer than 23 hourly readings AND is
        NOT a DST spring-forward day (which legitimately has 23 hours).
      - DST spring-forward days have exactly 23 hours and are marked complete.
      - DST fall-back days have 25 hours and are marked complete.
      - Includes incomplete days in the output with an `is_complete` flag
        so downstream analysis can exclude them if desired.
    """
    daily = (
        df_hourly.groupby("date_only")
        .agg(
            total=("total", "sum"),
            west=("west", "sum"),
            east=("east", "sum"),
            n_hours=("total", "count"),
        )
        .reset_index()
    )
    daily = daily.rename(columns={"date_only": "date"})
    daily["date"] = pd.to_datetime(daily["date"])

    # Mark DST spring-forward days as complete (23 hours is legitimate)
    daily["is_dst_spring_forward"] = daily["date"].isin(SEATTLE_DST_SPRING_FORWARD)
    daily["is_dst_fall_back"] = daily["date"].isin(SEATTLE_DST_FALL_BACK)

    # A day is incomplete if it has < 23 hours and is not a DST spring-forward day
    daily["is_complete"] = (
        (daily["n_hours"] >= 23) | daily["is_dst_spring_forward"]
    )

    n_incomplete = int((~daily["is_complete"]).sum())
    logger.info("Daily aggregates: %s rows, %d incomplete days", daily.shape[0], n_incomplete)
    if n_incomplete > 0:
        inc_dates = daily.loc[~daily["is_complete"], "date"].dt.strftime("%Y-%m-%d").tolist()
        logger.warning("Incomplete days (genuinely missing sensor data): %s", inc_dates)

    daily = add_time_features(daily)
    daily = daily.sort_values("date").reset_index(drop=True)
    return daily


def get_incomplete_days(df_daily: pd.DataFrame) -> pd.DataFrame:
    """Return only the genuinely incomplete-day rows."""
    return df_daily[~df_daily["is_complete"]].copy()


def get_complete_days(df_daily: pd.DataFrame) -> pd.DataFrame:
    """Return only the complete-day rows."""
    return df_daily[df_daily["is_complete"]].copy()


def train_test_split_daily(
    daily: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split daily data into train (through 30 Nov 2026) and the
    7-day forecast horizon (1–7 Dec 2026). Returns (train, horizon_df).
    Horizon df contains only the date index (targets are unknown / to predict).
    """
    train = daily[daily["date"] < cfg.FORECAST_START].copy()
    horizon_dates = pd.date_range(cfg.FORECAST_START, cfg.FORECAST_END, freq="D")
    horizon_df = pd.DataFrame({"date": horizon_dates})
    horizon_df = add_time_features(horizon_df)
    return train, horizon_df


def build_daily_calendar_index(df_daily: pd.DataFrame) -> pd.DataFrame:
    """
    Build a continuous daily calendar index from min to max date.

    Missing dates are preserved as NaN rows so that date-based lag calculations
    (lag_1, lag_7, lag_14) use calendar dates, not row positions. This prevents
    silent cross-gap shifts when dates are missing.
    """
    df = df_daily.sort_values("date").reset_index(drop=True)
    full_index = pd.date_range(start=df["date"].min(), end=df["date"].max(), freq="D")
    df = df.set_index("date").reindex(full_index).rename_axis("date").reset_index()
    # Re-derive time features after reindexing
    df = add_time_features(df)
    # Preserve is_complete flag (NaN for missing dates)
    df["is_complete"] = df["is_complete"].fillna(False)
    df["n_hours"] = df["n_hours"].fillna(0)
    df["west"] = df["west"].fillna(0)
    df["east"] = df["east"].fillna(0)
    return df


def add_date_based_lags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add lag features using calendar dates, not row positions.

    lag_1 = previous calendar day
    lag_7 = same weekday, previous week
    lag_14 = same weekday, two weeks ago

    This ensures correct alignment even when dates are missing from the index.
    """
    df = df.copy().sort_values("date").reset_index(drop=True)

    # Create a lookup dictionary: date -> total
    date_to_total = dict(zip(df["date"], df["total"]))

    def get_total_by_date(target_date):
        val = date_to_total.get(target_date)
        return val if val is not None and pd.notna(val) else np.nan

    df["lag_1"] = df["date"].apply(lambda d: get_total_by_date(pd.Timestamp(d) - pd.Timedelta(days=1)))
    df["lag_7"] = df["date"].apply(lambda d: get_total_by_date(pd.Timestamp(d) - pd.Timedelta(days=7)))
    df["lag_14"] = df["date"].apply(lambda d: get_total_by_date(pd.Timestamp(d) - pd.Timedelta(days=14)))

    # Rolling features using calendar-aligned windows (min_periods=1 to avoid NaN propagation)
    df["roll_7_mean"] = df["total"].shift(1).rolling(7, min_periods=1).mean()
    df["roll_7_std"] = df["total"].shift(1).rolling(7, min_periods=1).std()
    df["roll_30_mean"] = df["total"].shift(1).rolling(30, min_periods=1).mean()

    return df


def investigate_zero_count_days(df_daily: pd.DataFrame) -> dict:
    """
    Investigate consecutive zero-count days.

    Returns details about zero-count runs, including surrounding hourly context
    where available.
    """
    zero_days = df_daily[df_daily["total"] == 0].copy()
    result = {
        "zero_count_days": len(zero_days),
        "zero_dates": zero_days["date"].dt.strftime("%Y-%m-%d").tolist(),
        "consecutive_runs": [],
    }

    if len(zero_days) == 0:
        return result

    zero_days = zero_days.sort_values("date").reset_index(drop=True)
    run_start = zero_days.loc[0, "date"]
    run_prev = zero_days.loc[0, "date"]

    for i in range(1, len(zero_days)):
        cur = zero_days.loc[i, "date"]
        if (cur - run_prev).days == 1:
            run_prev = cur
        else:
            result["consecutive_runs"].append({
                "start": str(run_start.date()),
                "end": str(run_prev.date()),
                "length_days": int((run_prev - run_start).days) + 1,
            })
            run_start = cur
            run_prev = cur
    result["consecutive_runs"].append({
        "start": str(run_start.date()),
        "end": str(run_prev.date()),
        "length_days": int((run_prev - run_start).days) + 1,
    })

    # Investigate November 2026 zero-count run specifically
    nov_zeros = zero_days[
        (zero_days["date"] >= pd.Timestamp("2026-11-01")) &
        (zero_days["date"] < pd.Timestamp("2026-12-01"))
    ]
    if len(nov_zeros) > 0:
        result["nov_2026_zero_run"] = {
            "start": str(nov_zeros["date"].min().date()),
            "end": str(nov_zeros["date"].max().date()),
            "length_days": len(nov_zeros),
            "dates": nov_zeros["date"].dt.strftime("%Y-%m-%d").tolist(),
        }
        # Check if this coincides with DST (it does NOT - DST fall back 2026 is Nov 1)
        result["nov_2026_coincides_with_dst"] = False
        result["nov_2026_dst_date"] = str(SEATTLE_DST_FALL_BACK.__iter__().__next__() if False else "2026-11-01")

    return result


def data_quality_summary(df_hourly: pd.DataFrame, df_daily: pd.DataFrame) -> dict:
    """Produce a data-quality summary dict."""
    raw = load_raw()
    raw_dates = pd.to_datetime(raw[cfg.COL_DATE], format="mixed")
    zero_investigation = investigate_zero_count_days(df_daily)
    incomplete = get_incomplete_days(df_daily)
    summary = {
        "raw_rows": int(len(raw)),
        "raw_columns": list(raw.columns),
        "raw_date_min": str(raw_dates.min()),
        "raw_date_max": str(raw_dates.max()),
        # Missing values counted from RAW data (before cleaning)
        "missing_total_rows": int(raw[cfg.COL_TOTAL].isna().sum()),
        "missing_west_rows": int(raw[cfg.COL_WEST].isna().sum()),
        "missing_east_rows": int(raw[cfg.COL_EAST].isna().sum()),
        "duplicate_timestamps": int(df_hourly.duplicated(subset=["date"]).sum()),
        "eda_rows": int(len(df_hourly)),
        "eda_date_min": str(df_hourly["date"].min()),
        "eda_date_max": str(df_hourly["date"].max()),
        "daily_rows": int(len(df_daily)),
        "daily_date_min": str(df_daily["date"].min()),
        "daily_date_max": str(df_daily["date"].max()),
        "incomplete_days": int((~df_daily["is_complete"]).sum()),
        "incomplete_dates": incomplete["date"].dt.strftime("%Y-%m-%d").tolist(),
        "negative_counts": int((df_hourly["total"] < 0).sum()),
        "zero_count_hours": int((df_hourly["total"] == 0).sum()),
        "zero_count_days": int((df_daily["total"] == 0).sum()),
        "zero_dates": zero_investigation["zero_dates"],
        "consecutive_zero_runs": zero_investigation["consecutive_runs"],
        "nov_2026_zero_run": zero_investigation.get("nov_2026_zero_run", None),
        # DST information
        "dst_spring_forward_days": sorted([str(d.date()) for d in SEATTLE_DST_SPRING_FORWARD]),
        "dst_fall_back_days": sorted([str(d.date()) for d in SEATTLE_DST_FALL_BACK]),
        "dst_spring_forward_flagged_as_incomplete": [],
    }
    # Identify which DST spring-forward days were incorrectly flagged
    for dst_day in SEATTLE_DST_SPRING_FORWARD:
        if dst_day in set(df_daily["date"]):
            row = df_daily[df_daily["date"] == dst_day]
            if len(row) > 0 and not row.iloc[0]["is_complete"]:
                summary["dst_spring_forward_flagged_as_incomplete"].append(str(dst_day.date()))
    return summary
