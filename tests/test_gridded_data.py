"""
Script Name: test_gridded_data.py
Purpose: Verify the readers of the GFS analysis against an independent reading of the archive.
Author(s): Christos Giannaros, One Weather Lab, UoI <chris.giannaros@uoi.gr>
Last updated: 2026-12-29
Version: 0.3.0
License: MIT
"""

# --- Imports ---
import logging
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from utils.configuration import (
    GFS_ATTRIBUTION,
    GFS_CELL_LAT,
    GFS_CELL_LON,
    HEAT_EVENT_END,
    HEAT_EVENT_START,
    IOANNINA_LAT,
    IOANNINA_LON,
)
from utils.gridded_data import (
    GFS_FIELD_SUBSET_FILE,
    GFS_SUBSET_FILE,
    read_gfs_analysis_field,
    read_gfs_analysis_point,
)

# --- Configuration ---
FIXTURES_DIR = Path(__file__).parent / "fixtures"
HOT_DAY_THRESHOLD_C = 35.0  # daily maximum that makes a hot day

# --- Functions ---
# [Failure cases]
# Failures guarded:
# 1. The stored copy of the June-August 2021 GFS analysis does not hold what an independent
#    reading of the dynamical.org archive on 2026-10-20 found at 39.75 N 20.75 E: 27 days with
#    daily max >= 35 degC, an 11-day run ending 2021-08-05, 40.3 degC on 2021-08-10 to one
#    decimal, rounded half up.
# 2. The stored copy is read at the wrong cell or with hours lost, which changes the daily
#    maxima.
# 3. A temperature outside -90 to 60 degC survives QC.
# 4. A fallback read runs silently, or the result loses its attribution or its model-analysis
#    label.
# 5. The Greek-region field's crop does not hold the 39.75 N 20.75 E cell, so the field and the
#    point values disagree about the same hours (a separate comparison found the largest
#    absolute difference to be 0.0).
# 6. The field loses its dimension order (time, latitude, longitude), including the order of the
#    Dataset's own dimensions, its north-to-south latitude or its 2,208 hourly steps, which
#    notebook 05 teaches and indexes by.
# 7. The field's cell near Ioannina misses the 27 days, 11-day run and 40.3 degC peak of the
#    independent reading.
# 8. The field's stored file loses its attribution, which its source requires, or a window
#    outside the stored dates is served without a word.
#
# Daily maxima and runs are computed here only to prove the fixture holds the measured data.
# The notebooks compute their own. The field's fixture is a 3 x 3 crop of the stored copy
# that holds the 39.75 N 20.75 E cell, so the tests read one small file.


def _longest_run(daily_max):
    """Return the length and last day of the longest run of days with daily max >= threshold."""
    longest, run, longest_end = 0, 0, None
    for day, is_hot in (daily_max >= HOT_DAY_THRESHOLD_C).items():
        run = run + 1 if is_hot else 0
        if run > longest:
            longest, longest_end = run, day
    return longest, longest_end


@pytest.fixture(scope="module")
def summer_2021():
    return read_gfs_analysis_point(
        start=HEAT_EVENT_START, end=HEAT_EVENT_END, data_dir=FIXTURES_DIR, live=False
    )


@pytest.fixture(scope="module")
def daily_max(summer_2021):
    return summer_2021.resample(time="1D").max().to_series()


def test_summer_2021_is_complete(summer_2021):
    # June to August: 92 days of 24 hourly values, 2,208 values, as the independent reading
    # found.
    assert summer_2021.sizes["time"] == 2208
    assert int(summer_2021.isnull().sum()) == 0


def test_hot_day_count_matches_independent_reading(daily_max):
    # Expected value: an independent reading of the dynamical.org archive on 2026-10-20.
    assert int((daily_max >= HOT_DAY_THRESHOLD_C).sum()) == 27


def test_longest_hot_run_matches_independent_reading(daily_max):
    # Expected value: 11 days ending 2021-08-05, from the same independent reading.
    longest, longest_end = _longest_run(daily_max)
    assert longest == 11
    assert longest_end == pd.Timestamp("2021-08-05")


def test_peak_day_matches_independent_reading(daily_max):
    # Expected value: the independent reading found 40.25 degC on 08-10, which formatting that
    # rounds half to even shows as 40.2. Rounding half up gives 40.3.
    peak = Decimal(str(float(daily_max[pd.Timestamp("2021-08-10")])))
    assert peak == Decimal("40.25")
    assert peak.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP) == Decimal("40.3")


def test_no_temperature_outside_physical_range(summer_2021):
    values = summer_2021.to_numpy()
    assert np.all((values >= -90.0) & (values <= 60.0))


def test_qc_masks_impossible_temperature(tmp_path):
    (tmp_path / GFS_SUBSET_FILE).write_text(
        "# attribution: test\n"
        "time,temperature_2m\n"
        "2021-06-01 00:00,75.0\n"
        "2021-06-01 01:00,20.0\n",
        encoding="utf-8",
    )
    temperature = read_gfs_analysis_point(
        start="2021-06-01", end="2021-06-01", data_dir=tmp_path, live=False
    )
    assert np.isnan(temperature.to_numpy()[0])
    assert temperature.to_numpy()[1] == pytest.approx(20.0)


def test_fallback_names_source_and_attribution(summer_2021, caplog):
    caplog.set_level(logging.INFO)
    read_gfs_analysis_point(
        start=HEAT_EVENT_START, end=HEAT_EVENT_END, data_dir=FIXTURES_DIR, live=False
    )
    assert "Source: stored copy" in caplog.text
    assert summer_2021.attrs["source"] == "stored copy"
    assert summer_2021.attrs["attribution"] == GFS_ATTRIBUTION
    assert "model analysis" in summer_2021.attrs["long_name"]


# [Greek-region field]


@pytest.fixture(scope="module")
def field_2021():
    return read_gfs_analysis_field(
        start=HEAT_EVENT_START, end=HEAT_EVENT_END, data_dir=FIXTURES_DIR, live=False
    )


@pytest.fixture(scope="module")
def ioannina_cell(field_2021):
    return field_2021["temperature_2m"].sel(
        latitude=IOANNINA_LAT, longitude=IOANNINA_LON, method="nearest"
    )


@pytest.fixture(scope="module")
def ioannina_daily_max(ioannina_cell):
    return ioannina_cell.resample(time="1D").max().to_series()


def test_field_layout_is_time_latitude_longitude(field_2021):
    # Expected value: 2,208 hours of June to August 2021, as an independent reading found.
    # Latitude runs from north to south in the archive.
    temperature = field_2021["temperature_2m"]
    assert temperature.dims == ("time", "latitude", "longitude")
    # The Dataset's own dimension order, which notebook 05 displays, followed the hash seed
    # of the run when the coordinates arrived from a live read in changing order.
    assert tuple(field_2021.sizes) == ("time", "latitude", "longitude")
    assert temperature.sizes["time"] == 2208
    assert np.all(np.diff(field_2021["latitude"].to_numpy()) < 0)
    assert np.all(np.diff(field_2021["longitude"].to_numpy()) > 0)


def test_field_nearest_cell_to_ioannina_is_the_independent_reading_cell(ioannina_cell):
    # Expected value: 39.75 N 20.75 E, the cell of the independent reading of 2026-10-20.
    assert float(ioannina_cell["latitude"]) == GFS_CELL_LAT
    assert float(ioannina_cell["longitude"]) == GFS_CELL_LON


def test_field_hot_day_count_matches_independent_reading(ioannina_daily_max):
    # Expected value: an independent reading of the dynamical.org archive on 2026-10-20.
    assert int((ioannina_daily_max >= HOT_DAY_THRESHOLD_C).sum()) == 27


def test_field_longest_hot_run_matches_independent_reading(ioannina_daily_max):
    # Expected value: 11 days ending 2021-08-05, from the same independent reading.
    longest, longest_end = _longest_run(ioannina_daily_max)
    assert longest == 11
    assert longest_end == pd.Timestamp("2021-08-05")


def test_field_peak_day_matches_independent_reading(ioannina_daily_max):
    # Expected value: 40.25 degC on 2021-08-10, 40.3 degC rounded half up.
    peak = Decimal(str(float(ioannina_daily_max.max())))
    assert ioannina_daily_max.idxmax() == pd.Timestamp("2021-08-10")
    assert peak == Decimal("40.25")
    assert peak.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP) == Decimal("40.3")


def test_field_cell_equals_point_subset_hour_by_hour(ioannina_cell, summer_2021):
    # Expected value: the point values, read on their own. A separate comparison of the two
    # reads found the largest absolute difference to be 0.0.
    np.testing.assert_array_equal(ioannina_cell.to_numpy(), summer_2021.to_numpy())
    np.testing.assert_array_equal(ioannina_cell["time"].to_numpy(), summer_2021["time"].to_numpy())


def test_field_has_no_temperature_outside_physical_range(field_2021):
    # Near-surface air temperature stays within -90 to 60 degC, and no value is missing.
    values = field_2021["temperature_2m"].to_numpy()
    assert not np.isnan(values).any()
    assert np.all((values >= -90.0) & (values <= 60.0))


def test_field_qc_masks_impossible_temperature(tmp_path):
    temperature = xr.DataArray(
        np.array([[[75.0, 20.0]]], dtype="float32"),
        dims=("time", "latitude", "longitude"),
        coords={
            "time": pd.to_datetime(["2021-06-01 00:00"]),
            "latitude": [40.0],
            "longitude": [20.5, 20.75],
        },
        name="temperature_2m",
    )
    temperature.to_dataset().to_netcdf(tmp_path / GFS_FIELD_SUBSET_FILE)
    field = read_gfs_analysis_field(
        start="2021-06-01", end="2021-06-01", data_dir=tmp_path, live=False
    )
    values = field["temperature_2m"].to_numpy()
    assert np.isnan(values[0, 0, 0])
    assert values[0, 0, 1] == pytest.approx(20.0)


def test_field_fallback_names_source_and_attribution(caplog):
    caplog.set_level(logging.INFO)
    field = read_gfs_analysis_field(
        start=HEAT_EVENT_START, end=HEAT_EVENT_END, data_dir=FIXTURES_DIR, live=False
    )
    assert "Source: stored copy" in caplog.text
    assert field.attrs["source"] == "stored copy"
    assert field.attrs["attribution"] == GFS_ATTRIBUTION
    assert field["temperature_2m"].attrs["units"] == "degC"
    assert "model analysis" in field["temperature_2m"].attrs["long_name"]


def test_field_subset_file_carries_attribution():
    # The stored file states its source and attribution in its own metadata.
    with xr.open_dataset(FIXTURES_DIR / GFS_FIELD_SUBSET_FILE) as stored:
        assert stored.attrs["attribution"] == GFS_ATTRIBUTION
        assert "not observations" in stored.attrs["source"]


def test_field_window_outside_the_subset_is_refused():
    with pytest.raises(ValueError, match="not inside the stored copy"):
        read_gfs_analysis_field(
            start="2021-05-31", end=HEAT_EVENT_END, data_dir=FIXTURES_DIR, live=False
        )
