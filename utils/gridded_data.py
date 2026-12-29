"""
Script Name: gridded_data.py
Purpose: Read GFS analysis 2 m temperature at the Ioannina cell and over the Greek region, live or
    from the stored copy.
Author(s): Christos Giannaros, One Weather Lab, UoI <chris.giannaros@uoi.gr>
Last updated: 2026-12-29
Version: 0.2.1
License: MIT

Both readers return model analysis, not station observations. `read_gfs_analysis_field`
returns an xarray.Dataset with one variable:

    temperature_2m  (time, latitude, longitude)  float32  degC
        2 m temperature of the GFS analysis, hourly UTC, latitude from north to south,
        longitude from west to east, NaN where quality control masked a value.

The Dataset's `attrs` carry `source` ("live read" or "stored copy") and `attribution`.
"""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------
from __future__ import annotations

import logging
from pathlib import Path

import dynamical_catalog
import pandas as pd
import xarray as xr

from .configuration import (
    GFS_ATTRIBUTION,
    GFS_CELL_LAT,
    GFS_CELL_LON,
    GREECE_EXTENT,
    TEMPERATURE_RANGE_C,
)
from .fallback import _check_window_covered, _read_with_fallback

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
# [dynamical.org dataset]
GFS_DATASET_ID = "noaa-gfs-analysis"
GFS_VARIABLE = "temperature_2m"  # 2 m temperature, degree_Celsius in the dataset
GFS_SOURCE_NAME = f"{GFS_DATASET_ID} on dynamical.org"  # named in the logged source line
GFS_LONG_NAME = "GFS analysis 2 m temperature (model analysis)"  # label that keeps the status

# [Stored copies]
GFS_SUBSET_FILE = "gfs_analysis_t2m_ioannina_2021_06_08.csv"
GFS_FIELD_SUBSET_FILE = "gfs_analysis_t2m_greece_2021_06_08.nc"

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
LOG = logging.getLogger("owl.python_foundations.gridded_data")

# -----------------------------------------------------------------------------
# Functions
# -----------------------------------------------------------------------------
# [Internal helpers]


def _read_gfs_point_live(*, start: str, end: str) -> xr.DataArray:
    """
    Read GFS analysis 2 m temperature at the Ioannina cell from dynamical.org.

    Parameters
    ----------
    start : str
        First day, ISO date, UTC.
    end : str
        Last day, ISO date, UTC, read as the whole day.

    Returns
    -------
    xarray.DataArray
        Hourly 2 m temperature, degC, dimension `time`.
    """
    dataset = dynamical_catalog.open(GFS_DATASET_ID)
    return (
        dataset[GFS_VARIABLE]
        .sel(latitude=GFS_CELL_LAT, longitude=GFS_CELL_LON)
        .sel(time=slice(start, end))
        .load()
    )


def _read_gfs_point_subset(*, start: str, end: str, data_dir: Path) -> xr.DataArray:
    """
    Read the stored copy of the GFS analysis at the Ioannina cell and keep the requested days.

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
    xarray.DataArray
        Hourly 2 m temperature, degC, dimension `time`.
    """
    table = pd.read_csv(
        data_dir / GFS_SUBSET_FILE,
        comment="#",
        parse_dates=["time"],
        dtype={GFS_VARIABLE: "float32"},
    )
    times = pd.DatetimeIndex(table["time"])
    _check_window_covered(times=times, start=start, end=end, subset_name=GFS_SUBSET_FILE)
    temperature = xr.DataArray(
        table[GFS_VARIABLE].to_numpy(),
        dims="time",
        coords={"time": times, "latitude": GFS_CELL_LAT, "longitude": GFS_CELL_LON},
        name=GFS_VARIABLE,
    )
    return temperature.sel(time=slice(start, end))


def _read_gfs_field_live(*, start: str, end: str) -> xr.DataArray:
    """
    Read GFS analysis 2 m temperature over `GREECE_EXTENT` from dynamical.org.

    Parameters
    ----------
    start : str
        First day, ISO date, UTC.
    end : str
        Last day, ISO date, UTC, read as the whole day.

    Returns
    -------
    xarray.DataArray
        Hourly 2 m temperature, degC, dimensions `time`, `latitude`, `longitude`.
    """
    lon_min, lon_max, lat_min, lat_max = GREECE_EXTENT
    dataset = dynamical_catalog.open(GFS_DATASET_ID)
    # The archive stores latitude from north to south, so the slice runs from lat_max to lat_min.
    return (
        dataset[GFS_VARIABLE]
        .sel(latitude=slice(lat_max, lat_min), longitude=slice(lon_min, lon_max))
        .sel(time=slice(start, end))
        .load()
    )


def _read_gfs_field_subset(*, start: str, end: str, data_dir: Path) -> xr.DataArray:
    """
    Read the stored copy of the GFS analysis field and keep the requested days.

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
    xarray.DataArray
        Hourly 2 m temperature, degC, dimensions `time`, `latitude`, `longitude`.
    """
    with xr.open_dataset(data_dir / GFS_FIELD_SUBSET_FILE) as stored:
        temperature = stored[GFS_VARIABLE].load()
    _check_window_covered(
        times=pd.DatetimeIndex(temperature["time"].to_numpy()),
        start=start,
        end=end,
        subset_name=GFS_FIELD_SUBSET_FILE,
    )
    return temperature.sel(time=slice(start, end))


def _apply_temperature_qc(temperature: xr.DataArray) -> xr.DataArray:
    """
    Mask temperatures outside the plausible range as NaN.

    Parameters
    ----------
    temperature : xarray.DataArray
        2 m temperature, degC.

    Returns
    -------
    xarray.DataArray
        The same values, NaN where outside `TEMPERATURE_RANGE_C`.
    """
    low, high = TEMPERATURE_RANGE_C
    in_range = (temperature >= low) & (temperature <= high)
    n_out_of_range = int((~in_range & temperature.notnull()).sum())
    if n_out_of_range:
        LOG.warning(
            "[WARN] QC masked %d value(s) outside %.0f to %.0f degC.", n_out_of_range, low, high
        )
    return temperature.where(in_range)


# [Readers]


def read_gfs_analysis_point(
    *, start: str, end: str, data_dir: Path | str, live: bool = True
) -> xr.DataArray:
    """
    Read GFS analysis 2 m temperature at 39.75 N 20.75 E, live or from the stored copy.

    The values are model analysis for a 0.25 degree cell, not station observations.

    Parameters
    ----------
    start : str
        First day, ISO date, UTC.
    end : str
        Last day, ISO date, UTC, read as the whole day.
    data_dir : pathlib.Path or str
        Folder holding the stored copy, used when the live read fails or is skipped.
    live : bool, optional
        If False, read the stored copy without trying dynamical.org. Default True.

    Returns
    -------
    xarray.DataArray
        Hourly 2 m temperature, degC, dimension `time` (UTC); ``attrs`` carries `units`,
        `long_name`, `source` and `attribution`.
    """
    temperature = _read_with_fallback(
        source_name=GFS_SOURCE_NAME,
        read_live=lambda: _read_gfs_point_live(start=start, end=end),
        read_subset=lambda: _read_gfs_point_subset(
            start=start, end=end, data_dir=Path(data_dir)
        ),
        live=live,
    )
    source = temperature.attrs["source"]
    temperature = _apply_temperature_qc(temperature)
    temperature.attrs = {
        "units": "degC",
        "long_name": GFS_LONG_NAME,
        "source": source,
        "attribution": GFS_ATTRIBUTION,
    }
    LOG.info(
        "[OK] %d hourly values, %.1f to %.1f degC.",
        temperature.sizes["time"],
        float(temperature.min()),
        float(temperature.max()),
    )
    return temperature


def read_gfs_analysis_field(
    *, start: str, end: str, data_dir: Path | str, live: bool = True
) -> xr.Dataset:
    """
    Read GFS analysis 2 m temperature over the Greek region, live or from the stored copy.

    The values are model analysis on a 0.25 degree grid, not station observations. The region
    is `GREECE_EXTENT`, 19.0 to 29.5 E and 34.5 to 42.0 N, so that 31 latitudes by 43
    longitudes of cells enclose Greece and parts of its neighbours.

    Parameters
    ----------
    start : str
        First day, ISO date, UTC.
    end : str
        Last day, ISO date, UTC, read as the whole day.
    data_dir : pathlib.Path or str
        Folder holding the stored copy, used when the live read fails or is skipped.
    live : bool, optional
        If False, read the stored copy without trying dynamical.org. Default True.

    Returns
    -------
    xarray.Dataset
        Variable `temperature_2m`, degC, dimensions `time` (hourly, UTC), `latitude` (north to
        south) and `longitude` (west to east); the variable's ``attrs`` carry `units` and
        `long_name`, and the Dataset's ``attrs`` carry `source` and `attribution`.
    """
    temperature = _read_with_fallback(
        source_name=GFS_SOURCE_NAME,
        read_live=lambda: _read_gfs_field_live(start=start, end=end),
        read_subset=lambda: _read_gfs_field_subset(
            start=start, end=end, data_dir=Path(data_dir)
        ),
        live=live,
    )
    source = temperature.attrs["source"]
    temperature = _apply_temperature_qc(temperature)
    temperature.attrs = {
        "units": "degC",
        "long_name": GFS_LONG_NAME,
    }
    # The coordinates are listed in a fixed order, since a Dataset takes its dimension order
    # from them and a live read hands them over in an order that changes between runs.
    field = xr.Dataset(
        {GFS_VARIABLE: temperature.variable},
        coords={name: temperature[name] for name in ("time", "latitude", "longitude")}
        | {name: temperature[name] for name in temperature.coords if name not in temperature.dims},
        attrs={"source": source, "attribution": GFS_ATTRIBUTION},
    )
    LOG.info(
        "[OK] %s hourly values on %d x %d cells, %.1f to %.1f degC.",
        f"{temperature.sizes['time']:,}",
        temperature.sizes["latitude"],
        temperature.sizes["longitude"],
        float(temperature.min()),
        float(temperature.max()),
    )
    return field
