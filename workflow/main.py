"""
End-to-end orchestrator for the Fremont Bridge data-science assignment.

Run:  python workflow/main.py
"""

from __future__ import annotations

import logging

from workflow import config as cfg
from workflow.data_quality import run as run_data_quality
from workflow.eda import run as run_eda
from workflow.forecast import run as run_forecast
from workflow.forecast_hourly import run as run_forecast_hourly
from workflow.report_task2 import write_task2_report
from workflow.report_task2_hourly import write_task2_hourly_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s: %(message)s",
)

logger = logging.getLogger("main")


def main() -> None:
    logger.info("Starting full workflow. Root=%s", cfg.ROOT)

    # ---- Data quality report ----
    quality = run_data_quality()

    # ---- Task 1: Insights ----
    insights = run_eda()

    # ---- Task 2: Forecast ----
    result = run_forecast()

    # ---- Task 2 report ----
    write_task2_report(result["comparison"], result["selection"])

    # ---- Task 2 stretch: Hourly 7-day forecast ----
    hourly_result = run_forecast_hourly()
    write_task2_hourly_report(hourly_result["comparison"], hourly_result["selection"])

    logger.info("Workflow complete.")
    logger.info("Reports: %s", cfg.REPORTS_DIR)
    logger.info("Figures: %s", cfg.FIGURES_DIR)


if __name__ == "__main__":
    main()
