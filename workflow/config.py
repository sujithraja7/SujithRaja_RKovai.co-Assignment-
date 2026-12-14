"""
Configuration: paths, constants, and column names for the Fremont Bridge
bicycle-counter workflow (Task 1 Insights + Task 2 Forecast).
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

# ---------------------------------------------------------------------------
# Root paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Fremont_Bridge_-_Combined_Bicycle_and_Scooter_Counter.csv"
PPTX_PATH = ROOT / "Data Science Campus Drive.pptx"

FIGURES_DIR = ROOT / "figures"
REPORTS_DIR = ROOT / "reports"
OUTPUTS_DIR = ROOT / "outputs"

for _d in (FIGURES_DIR, REPORTS_DIR, OUTPUTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Column names (as they appear in the CSV header)
# ---------------------------------------------------------------------------
COL_DATE = "Date"
COL_TOTAL = "Fremont Bridge Sidewalks, south of N 34th St Total"
COL_WEST = "Fremont Bridge Sidewalks, south of N 34th St Cyclist West Sidewalk"
COL_EAST = "Fremont Bridge Sidewalks, south of N 34th St Cyclist East Sidewalk"

# Short aliases used internally
ALIASES = {
    COL_DATE: "date",
    COL_TOTAL: "total",
    COL_WEST: "west",
    COL_EAST: "east",
}

# ---------------------------------------------------------------------------
# Analysis windows (per PPT requirements)
# Use exclusive upper boundary so Nov 30 2026 is fully included (all 24 hours).
# start = 2023-01-01 00:00:00, end = 2026-12-01 00:00:00  -> [start, end)
# ---------------------------------------------------------------------------
EDA_START = pd.Timestamp("2023-01-01")
EDA_END_EXCLUSIVE = pd.Timestamp("2026-12-01")  # first timestamp NOT included

FORECAST_START = pd.Timestamp("2026-12-01")
FORECAST_END = pd.Timestamp("2026-12-07")  # last forecast day (inclusive)
FORECAST_END_EXCLUSIVE = pd.Timestamp("2026-12-08")  # for date_range end

FORECAST_HORIZON_DAYS = 7
HOURLY_HORIZON_HOURS = 7 * 24  # 168

# ---------------------------------------------------------------------------
# Random seed for reproducibility
# ---------------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------------
# Validation hold-out sizes
# ---------------------------------------------------------------------------
DAILY_VALIDATION_DAYS = 28
HOURLY_VALIDATION_DAYS = 28
