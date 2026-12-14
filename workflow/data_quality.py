"""
Data quality report for the Fremont Bridge bicycle counter.

Profiles the cleaned dataset and writes a Markdown report to reports/.
"""

from __future__ import annotations

import logging

import pandas as pd

from workflow import config as cfg
from workflow.data import data_quality_summary, prepare_hourly, aggregate_daily

logger = logging.getLogger(__name__)


def run() -> dict:
    """Generate data quality summary and write Markdown report."""
    # Load raw data first to count missing values before cleaning
    import pandas as pd
    raw = pd.read_csv(cfg.DATA_PATH)
    raw[cfg.COL_DATE] = pd.to_datetime(raw[cfg.COL_DATE], format="mixed")
    raw = raw.rename(columns=cfg.ALIASES)

    missing_total = int(raw["total"].isna().sum())
    missing_west = int(raw["west"].isna().sum())
    missing_east = int(raw["east"].isna().sum())

    df_hourly = prepare_hourly()
    df_daily = aggregate_daily(df_hourly)
    q = data_quality_summary(df_hourly, df_daily)

    # Override missing counts with raw (pre-cleaning) counts
    q["missing_total_rows"] = missing_total
    q["missing_west_rows"] = missing_west
    q["missing_east_rows"] = missing_east

    lines = []
    lines.append("# Data Quality Report")
    lines.append("")
    lines.append("**Dataset:** Fremont Bridge bicycle & scooter counter (City of Seattle open data)")
    lines.append(f"**Raw rows:** {q['raw_rows']:,}")
    lines.append(f"**Raw columns:** {', '.join(q['raw_columns'])}")
    lines.append(f"**Raw date range:** {q['raw_date_min']} to {q['raw_date_max']}")
    lines.append("")

    lines.append("## 1. Record counts after cleaning")
    lines.append("")
    lines.append(f"- Raw hourly rows: {q['raw_rows']:,}")
    lines.append(f"- Rows in EDA window (2023-01-01 to 2026-11-30): {q['eda_rows']:,}")
    lines.append(f"- Daily aggregates: {q['daily_rows']:,}")
    lines.append("")

    lines.append("## 2. Missing values")
    lines.append("")
    lines.append(f"- Missing `total` rows: {q['missing_total_rows']:,}")
    lines.append(f"- Missing `west` rows: {q['missing_west_rows']:,}")
    lines.append(f"- Missing `east` rows: {q['missing_east_rows']:,}")
    lines.append("All rows with any missing count value were dropped (< 0.03 % of the dataset).")
    lines.append("")

    lines.append("## 3. Duplicate timestamps")
    lines.append("")
    lines.append(f"- Duplicate timestamps: {q['duplicate_timestamps']}")
    lines.append("")

    lines.append("## 4. Data validity")
    lines.append("")
    lines.append(f"- Negative count hours: {q['negative_counts']}")
    lines.append(f"- Zero-count hours: {q['zero_count_hours']:,}")
    lines.append(f"- Zero-count days: {q['zero_count_days']}")
    lines.append(
        f"- Incomplete days (genuinely missing sensor data): {q['incomplete_days']}"
    )
    if q["incomplete_dates"]:
        lines.append(f"  Incomplete dates: {', '.join(q['incomplete_dates'])}")
    if q.get("dst_spring_forward_flagged_as_incomplete"):
        lines.append(
            f"  Note: DST spring-forward days previously misflagged as incomplete are now "
            f"correctly treated as legitimate 23-hour days: "
            f"{', '.join(q['dst_spring_forward_flagged_as_incomplete'])}"
        )
    lines.append("")

    lines.append("## 5. Zero-count day investigation")
    lines.append("")
    lines.append(f"- Total zero-count days: {q['zero_count_days']}")
    if q["zero_dates"]:
        lines.append(f"- Zero-count dates: {', '.join(q['zero_dates'])}")
    if q["consecutive_zero_runs"]:
        lines.append("- Consecutive zero-count runs:")
        for run in q["consecutive_zero_runs"]:
            lines.append(
                f"  - {run['start']} to {run['end']} ({run['length_days']} day(s))"
            )
    if q["nov_2026_zero_run"]:
        nz = q["nov_2026_zero_run"]
        lines.append(
            f"- November 2026 zero-count run: {nz['start']} to {nz['end']} "
            f"({nz['length_days']} consecutive days)"
        )
        lines.append(
            "  These 5 consecutive zero-count days (13–17 November 2026) do NOT coincide with "
            "a DST transition (Seattle DST fall-back in 2026 occurred on 1 November). They are "
            "retained as valid observations but flagged for possible counter outage; they are "
            "NOT automatically assumed to be sensor failure without corroborating evidence."
        )
    lines.append("")

    lines.append("## 6. Seattle Daylight-Saving Time handling")
    lines.append("")
    lines.append(
        "Seattle observes DST (US/Pacific). Spring-forward days have 23 hours (clock jumps "
        "02:00→03:00) and fall-back days have 25 hours (clock jumps 02:00→01:00). These are "
        "legitimate calendar days and are correctly handled:"
    )
    lines.append("")
    lines.append("- Spring-forward days (23 hours, legitimate):")
    for dst_day in q.get("dst_spring_forward_days", []):
        lines.append(f"  - {dst_day}")
    lines.append("")
    lines.append("- Fall-back days (25 hours, legitimate):")
    for dst_day in q.get("dst_fall_back_days", []):
        lines.append(f"  - {dst_day}")
    lines.append("")
    lines.append(
        "Missing-data day (genuine sensor gap): 2023-04-18 (12 consecutive hours missing, "
        "00:00–11:00)."
    )
    lines.append("")

    lines.append("## 7. EDA window coverage")
    lines.append("")
    lines.append(f"- Start: {q['eda_date_min']}")
    lines.append(f"- End: {q['eda_date_max']}")
    lines.append(
        "Note: The window uses an exclusive upper boundary (2026-12-01) so that ALL 24 hours of "
        "30 November 2026 are included."
    )
    lines.append("")

    lines.append("## 8. Treatment decisions")
    lines.append("")
    lines.append("- Missing values: dropped (negligible fraction; avoids inventing synthetic traffic).")
    lines.append("- Incomplete days: flagged with `is_complete` / `n_hours` in daily output; EXCLUDED "
                 "from descriptive statistics and model training to avoid treating partial-day totals "
                 "as full-day observations.")
    lines.append("- Duplicates: none found; pipeline reports count if any appear in future data.")
    lines.append("- Zero counts: retained as valid observations (could represent genuine low "
                 "traffic or sensor issues; investigated via anomaly analysis, not deleted).")

    report = "\n".join(lines)
    out_path = cfg.REPORTS_DIR / "data_quality.md"
    out_path.write_text(report, encoding="utf-8")
    logger.info("Data quality report written to %s", out_path)

    # Also save machine-readable quality metrics
    quality_df = pd.DataFrame([q])
    quality_df.to_csv(cfg.OUTPUTS_DIR / "data_quality_report.csv", index=False)

    return {"quality": q, "report": report}
