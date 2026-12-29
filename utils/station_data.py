"""
Script Name: station_data.py
Purpose: Read IEM routine METAR for LGIO, six fields, live or from the stored copy.
Author(s): Christos Giannaros, One Weather Lab, UoI <chris.giannaros@uoi.gr>
Last updated: 2026-12-29
Version: 0.4.0
License: MIT

DataFrame column schema returned by `read_station_metar`:

| Column | Units | Description |
|---|---|---|
| station | - | ICAO identifier of the station, LGIO |
| valid | UTC | time of the METAR report, timezone-naive UTC timestamp |
| temperature_celsius | degC | air temperature, converted from IEM's `tmpf` in degF |
| dew_point_celsius | degC | dew point, converted from IEM's `dwpf` in degF |
| relative_humidity_percent | % | relative humidity (`relh`), computed by IEM |
| wind_direction_degrees | degree | wind direction (`drct`), NaN if variable, 0 if calm |
| wind_speed_knots | kt | wind speed (`sknt`), 0 for calm |
| altimeter_inhg | inHg | altimeter setting (`alti`) |

IEM computes `relh` from temperature and dew point, since METARs carry no humidity group.
Quality control drops reports by temperature only, so a report with a missing wind direction is
kept. The other fields are checked and logged, never dropped: dew point above temperature,
relative humidity outside 0 to 100 %, wind direction outside 0 to 360 degrees and negative wind
speed.
"""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------
from __future__ import annotations

import io
import logging
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from .configuration import IEM_ATTRIBUTION, LGIO_STATION_ID, TEMPERATURE_RANGE_C
from .fallback import _check_window_covered, _read_with_fallback

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
# [IEM request]
IEM_ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
IEM_TIMEOUT_S = 60  # seconds before the live request is abandoned
IEM_ROUTINE_REPORT_TYPE = 3  # IEM report_type for routine METAR, specials excluded
IEM_FIELDS = ("tmpf", "dwpf", "relh", "drct", "sknt", "alti")  # order of the answer's columns
IEM_HEADER = "station,valid," + ",".join(IEM_FIELDS)  # first line of a valid IEM answer

# [Companion field checks]
HUMIDITY_RANGE_PERCENT = (0.0, 100.0)  # physical limits of relative humidity
DIRECTION_RANGE_DEGREES = (0.0, 360.0)  # compass limits of wind direction

# [Stored copy]
STATION_SUBSET_FILE = "iem_lgio_metar_2026_07.csv"

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
LOG = logging.getLogger("owl.python_foundations.station_data")

# -----------------------------------------------------------------------------
# Functions
# -----------------------------------------------------------------------------
# [Internal helpers]


def _fahrenheit_to_celsius(temperature_fahrenheit: pd.Series) -> pd.Series:
    """
    Convert temperature from degrees Fahrenheit to degrees Celsius.

    $T_C = (T_F - 32) \\cdot 5/9$, rounded to one decimal. METARs give whole degrees
    Celsius, which IEM stores in degrees Fahrenheit. Without rounding, 22 °C returns as
    21.999999999999996 and falls below a limit of 22.

    Parameters
    ----------
    temperature_fahrenheit : pandas.Series
        Temperature, degF.

    Returns
    -------
    pandas.Series
        Temperature, degC.
    """
    return ((temperature_fahrenheit - 32.0) * 5.0 / 9.0).round(1)


def _build_iem_url(*, start: str, end: str) -> str:
    """
    Build the IEM `asos.py` request for LGIO routine METAR, the six fields of `IEM_FIELDS`.

    Parameters
    ----------
    start : str
        First day, ISO date, UTC.
    end : str
        Last day, ISO date, UTC, read as the whole day.

    Returns
    -------
    str
        Request URL.
    """
    first_day = pd.Timestamp(start)
    # asos.py ends its window before the day it is given, so the day after `end` is sent.
    day_after_end = pd.Timestamp(end) + pd.Timedelta(days=1)
    query = {
        "station": LGIO_STATION_ID,
        "data": IEM_FIELDS,
        "year1": first_day.year,
        "month1": first_day.month,
        "day1": first_day.day,
        "year2": day_after_end.year,
        "month2": day_after_end.month,
        "day2": day_after_end.day,
        "tz": "Etc/UTC",
        "format": "onlycomma",
        "latlon": "no",
        "missing": "M",
        "trace": "T",
        "direct": "no",
        "report_type": IEM_ROUTINE_REPORT_TYPE,
    }
    return f"{IEM_ASOS_URL}?{urllib.parse.urlencode(query, doseq=True)}"


def _fetch_iem_text(*, start: str, end: str) -> str:
    """
    Fetch LGIO routine METAR from IEM as CSV text.

    Parameters
    ----------
    start : str
        First day, ISO date, UTC.
    end : str
        Last day, ISO date, UTC, read as the whole day.

    Returns
    -------
    str
        IEM's CSV answer, header line first.
    """
    url = _build_iem_url(start=start, end=end)
    with urllib.request.urlopen(url, timeout=IEM_TIMEOUT_S) as response:
        text = response.read().decode("utf-8")
    # IEM answers a refused request with HTTP 200 and an explanatory text, not CSV.
    if not text.startswith(IEM_HEADER):
        raise ValueError(f"IEM answer is not the expected CSV: {text[:200]!r}")
    return text


def _parse_iem_csv(text: str) -> pd.DataFrame:
    """
    Parse IEM CSV text, live answer or stored copy, into the column schema.

    Parameters
    ----------
    text : str
        IEM CSV text; lines starting with `#` hold metadata of the stored copy and are skipped.

    Returns
    -------
    pandas.DataFrame
        The column schema of this module's docstring; missing values are NaN.
    """
    raw = pd.read_csv(io.StringIO(text), comment="#", na_values=["M"])
    return pd.DataFrame(
        {
            "station": raw["station"],
            "valid": pd.to_datetime(raw["valid"]),
            "temperature_celsius": _fahrenheit_to_celsius(raw["tmpf"]),
            "dew_point_celsius": _fahrenheit_to_celsius(raw["dwpf"]),
            "relative_humidity_percent": raw["relh"],
            "wind_direction_degrees": raw["drct"],
            "wind_speed_knots": raw["sknt"],
            "altimeter_inhg": raw["alti"],
        }
    )


def _read_station_subset(*, start: str, end: str, data_dir: Path) -> pd.DataFrame:
    """
    Read the stored copy of the LGIO reports and keep the requested days.

    Parameters
    ----------
    start : str
        First day, ISO date, UTC.
    end : str
        Last day, ISO date, UTC, read as the whole day.
    data_dir : pathlib.Path
        Folder holding the stored copy.

    Returns
    -------
    pandas.DataFrame
        Reports of the requested days, in the column schema.
    """
    subset_path = data_dir / STATION_SUBSET_FILE
    reports = _parse_iem_csv(subset_path.read_text(encoding="utf-8"))
    _check_window_covered(
        times=pd.DatetimeIndex(reports["valid"]),
        start=start,
        end=end,
        subset_name=STATION_SUBSET_FILE,
    )
    day_after_end = pd.Timestamp(end) + pd.Timedelta(days=1)
    in_window = (reports["valid"] >= pd.Timestamp(start)) & (reports["valid"] < day_after_end)
    return reports.loc[in_window].reset_index(drop=True)


def _apply_temperature_qc(reports: pd.DataFrame) -> pd.DataFrame:
    """
    Drop reports with a missing temperature or one outside the plausible range.

    Parameters
    ----------
    reports : pandas.DataFrame
        Reports in the column schema.

    Returns
    -------
    pandas.DataFrame
        Reports whose temperature lies in `TEMPERATURE_RANGE_C`.
    """
    temperature = reports["temperature_celsius"]
    n_missing = int(temperature.isna().sum())
    in_range = temperature.between(*TEMPERATURE_RANGE_C)
    n_out_of_range = int((~in_range).sum()) - n_missing
    if n_missing or n_out_of_range:
        LOG.warning(
            "[WARN] QC dropped %d report(s) with missing temperature and %d outside "
            "%.0f to %.0f degC.",
            n_missing,
            n_out_of_range,
            *TEMPERATURE_RANGE_C,
        )
    return reports.loc[in_range].reset_index(drop=True)


def _log_companion_field_checks(reports: pd.DataFrame) -> None:
    """
    Log reports whose dew point, humidity or wind values are physically impossible, without
    dropping them.

    Missing values are not counted: a missing wind direction marks variable wind.

    Parameters
    ----------
    reports : pandas.DataFrame
        Reports in the column schema, after temperature QC.

    Returns
    -------
    None
    """
    n_dew_point = int((reports["dew_point_celsius"] > reports["temperature_celsius"]).sum())
    n_humidity = int((~reports["relative_humidity_percent"].dropna().between(
        *HUMIDITY_RANGE_PERCENT)).sum())
    n_direction = int((~reports["wind_direction_degrees"].dropna().between(
        *DIRECTION_RANGE_DEGREES)).sum())
    n_speed = int((reports["wind_speed_knots"] < 0).sum())
    if n_dew_point or n_humidity or n_direction or n_speed:
        LOG.warning(
            "[WARN] Kept, not dropped: %d report(s) with dew point above temperature, "
            "%d with relative humidity outside %.0f to %.0f %%, %d with wind direction "
            "outside %.0f to %.0f degrees, %d with negative wind speed.",
            n_dew_point,
            n_humidity,
            *HUMIDITY_RANGE_PERCENT,
            n_direction,
            *DIRECTION_RANGE_DEGREES,
            n_speed,
        )


# [Readers]


def read_station_metar(
    *, start: str, end: str, data_dir: Path | str, live: bool = True
) -> pd.DataFrame:
    """
    Read IEM routine METAR for LGIO, live or from the stored copy.

    Parameters
    ----------
    start : str
        First day, ISO date, UTC.
    end : str
        Last day, ISO date, UTC, read as the whole day.
    data_dir : pathlib.Path or str
        Folder holding the stored copy, used when the live read fails or is skipped.
    live : bool, optional
        If False, read the stored copy without trying IEM. Default True.

    Returns
    -------
    pandas.DataFrame
        One row per routine report that passes QC, in the column schema of this module's
        docstring; ``attrs`` carries `source` and `attribution`.
    """
    reports = _read_with_fallback(
        source_name=f"IEM routine METAR for {LGIO_STATION_ID}",
        read_live=lambda: _parse_iem_csv(_fetch_iem_text(start=start, end=end)),
        read_subset=lambda: _read_station_subset(start=start, end=end, data_dir=Path(data_dir)),
        live=live,
    )
    source = reports.attrs["source"]
    reports = _apply_temperature_qc(reports)
    reports.attrs.update(source=source, attribution=IEM_ATTRIBUTION)
    _log_companion_field_checks(reports)
    LOG.info(
        "[OK] %d reports, %.1f to %.1f degC; dew point %.1f to %.1f degC; humidity %.1f to "
        "%.1f %%; wind speed %.0f to %.0f kt; altimeter %.2f to %.2f inHg.",
        len(reports),
        reports["temperature_celsius"].min(),
        reports["temperature_celsius"].max(),
        reports["dew_point_celsius"].min(),
        reports["dew_point_celsius"].max(),
        reports["relative_humidity_percent"].min(),
        reports["relative_humidity_percent"].max(),
        reports["wind_speed_knots"].min(),
        reports["wind_speed_knots"].max(),
        reports["altimeter_inhg"].min(),
        reports["altimeter_inhg"].max(),
    )
    return reports
