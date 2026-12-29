"""
Script Name: test_station_data.py
Purpose: Verify the reader of the LGIO reports against an independent reading of the archive.
Author(s): Christos Giannaros, One Weather Lab, UoI <chris.giannaros@uoi.gr>
Last updated: 2026-12-29
Version: 0.3.0
License: MIT
"""

# --- Imports ---
import logging
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest
from utils.configuration import STATION_END, STATION_START
from utils.fallback import _read_with_fallback
from utils.station_data import STATION_SUBSET_FILE, _build_iem_url, read_station_metar

# --- Configuration ---
FIXTURES_DIR = Path(__file__).parent / "fixtures"

# --- Functions ---
# [Failure cases]
# Failures guarded:
# 1. The stored copy of the July 2026 LGIO reports does not hold the routine METAR of an
#    independent reading of the IEM archive on 2026-10-20: 737 rows, 10.0 to 38.0 degC, mean
#    24.8 degC.
# 2. The degF to degC conversion is wrong, which shifts the range and the mean above.
# 3. A temperature outside -90 to 60 degC, or a missing one, survives QC.
# 4. A fallback read runs silently instead of naming its source.
# 5. A window outside the stored dates returns a partial month instead of an error.
# 6. A live answer with no data is taken as a live read instead of falling back.
# 7. The six-field stored copy loses a report, or drops a report with a missing wind direction,
#    which only variable wind leaves missing (350 reports in an independent reading).
# 8. Calm reports (speed 0, direction 0) are lost or read as missing (57 in the same reading).
# 9. Dew point, relative humidity, wind speed or altimeter setting is read in the wrong column
#    or unit: dew point 6.0 to 21.0 degC, altimeter setting 29.74 to 30.15 inHg (same reading).
# 10. The request leaves out a field, or the first three columns of the stored copy move away
#     from station, valid, tmpf, which notebook 02 reads by position.
# 11. A dew point above the temperature, a humidity outside 0 to 100 %, a direction outside
#     0 to 360 degrees or a negative speed passes without a log line, or its report is dropped
#     (QC drops reports by temperature only).


@pytest.fixture(scope="module")
def july_reports():
    return read_station_metar(
        start=STATION_START, end=STATION_END, data_dir=FIXTURES_DIR, live=False
    )


def test_july_2026_matches_independent_reading(july_reports):
    # Expected values: an independent reading of the IEM asos.py archive on 2026-10-20.
    temperature = july_reports["temperature_celsius"]
    assert len(july_reports) == 737
    assert temperature.min() == pytest.approx(10.0, abs=1e-6)
    assert temperature.max() == pytest.approx(38.0, abs=1e-6)
    assert round(temperature.mean(), 1) == 24.8


def test_converted_temperatures_are_the_reported_whole_degrees(july_reports):
    # Counts of the stored °F values: 36 reports of 68.0, 29 each of 69.8, 71.6 and 73.4 °F,
    # which are 20, 21, 22 and 23 °C in the METARs.
    temperatures = july_reports["temperature_celsius"]
    counts = [int((temperatures == value).sum()) for value in (20.0, 21.0, 22.0, 23.0)]
    assert counts == [36, 29, 29, 29]
    assert (temperatures == temperatures.round()).all()


def test_no_temperature_outside_physical_range(july_reports):
    temperature = july_reports["temperature_celsius"]
    assert temperature.notna().all()
    assert temperature.between(-90.0, 60.0).all()


def test_qc_drops_missing_and_impossible_temperatures(tmp_path):
    # 212.00 degF is 100 degC. M is IEM's missing marker. 68.00 degF is 20 degC.
    (tmp_path / STATION_SUBSET_FILE).write_text(
        "# attribution: test\n"
        "station,valid,tmpf,dwpf,relh,drct,sknt,alti\n"
        "LGIO,2026-07-01 00:50,212.00,50.00,10.00,90.00,5.00,29.92\n"
        "LGIO,2026-07-01 01:50,M,50.00,10.00,90.00,5.00,29.92\n"
        "LGIO,2026-07-01 02:50,68.00,50.00,10.00,M,5.00,29.92\n",
        encoding="utf-8",
    )
    reports = read_station_metar(
        start="2026-07-01", end="2026-07-01", data_dir=tmp_path, live=False
    )
    assert reports["temperature_celsius"].tolist() == pytest.approx([20.0])
    # QC is by temperature only: the kept report has a missing wind direction.
    assert reports["wind_direction_degrees"].isna().tolist() == [True]


def test_fallback_names_its_source(july_reports, caplog):
    caplog.set_level(logging.INFO)
    read_station_metar(start=STATION_START, end=STATION_END, data_dir=FIXTURES_DIR, live=False)
    assert "Source: stored copy" in caplog.text
    assert july_reports.attrs["source"] == "stored copy"
    assert "Iowa Environmental Mesonet" in july_reports.attrs["attribution"]


def test_window_outside_subset_is_refused():
    with pytest.raises(ValueError, match="not inside the stored copy"):
        read_station_metar(
            start="2026-06-30", end=STATION_END, data_dir=FIXTURES_DIR, live=False
        )


def test_empty_live_answer_falls_back(caplog):
    caplog.set_level(logging.INFO)
    # A live source that answers with a header and no rows has failed, not succeeded.
    subset = pd.DataFrame({"temperature_celsius": [20.0]})
    data = _read_with_fallback(
        source_name="an empty source",
        read_live=lambda: pd.DataFrame({"temperature_celsius": []}),
        read_subset=lambda: subset,
        live=True,
    )
    assert data.attrs["source"] == "stored copy"
    assert "returned no data" in caplog.text


def test_july_2026_extended_fields_match_independent_reading(july_reports):
    # Expected values: a separate standard-library script that does not use utils/.
    assert july_reports["wind_direction_degrees"].isna().sum() == 350
    calm = (july_reports["wind_speed_knots"] == 0) & (july_reports["wind_direction_degrees"] == 0)
    assert calm.sum() == 57
    dew_point = july_reports["dew_point_celsius"]
    assert dew_point.min() == pytest.approx(6.0, abs=1e-6)
    assert dew_point.max() == pytest.approx(21.0, abs=1e-6)
    altimeter = july_reports["altimeter_inhg"]
    assert altimeter.min() == pytest.approx(29.74, abs=1e-6)
    assert altimeter.max() == pytest.approx(30.15, abs=1e-6)
    humidity = july_reports["relative_humidity_percent"]
    assert humidity.min() == pytest.approx(18.57, abs=1e-6)
    assert humidity.max() == pytest.approx(100.0, abs=1e-6)
    assert july_reports["wind_speed_knots"].max() == pytest.approx(19.0, abs=1e-6)
    assert july_reports[
        ["dew_point_celsius", "relative_humidity_percent", "wind_speed_knots", "altimeter_inhg"]
    ].notna().all().all()


def test_request_asks_for_the_six_fields_in_order():
    url = _build_iem_url(start="2026-07-01", end="2026-07-31")
    fields = parse_qs(urlsplit(url).query)["data"]
    assert fields == ["tmpf", "dwpf", "relh", "drct", "sknt", "alti"]


def test_subset_keeps_notebook_02_column_positions():
    # Notebook 02 reads the stored copy line by line and takes fields 1 and 2 as time and tmpf.
    lines = (FIXTURES_DIR / STATION_SUBSET_FILE).read_text(encoding="utf-8").splitlines()
    header = next(line for line in lines if not line.startswith("#"))
    assert header.split(",")[:3] == ["station", "valid", "tmpf"]


def test_implausible_companion_fields_are_logged_not_dropped(tmp_path, caplog):
    # Row 1: dew point 80 degF above temperature 68 degF. Row 2: humidity 150. Row 3: direction
    # 400. Row 4: speed -1. Row 5 is clean. All five reports keep their place.
    (tmp_path / STATION_SUBSET_FILE).write_text(
        "station,valid,tmpf,dwpf,relh,drct,sknt,alti\n"
        "LGIO,2026-07-01 00:50,68.00,80.00,50.00,90.00,5.00,29.92\n"
        "LGIO,2026-07-01 01:50,68.00,50.00,150.00,90.00,5.00,29.92\n"
        "LGIO,2026-07-01 02:50,68.00,50.00,50.00,400.00,5.00,29.92\n"
        "LGIO,2026-07-01 03:50,68.00,50.00,50.00,90.00,-1.00,29.92\n"
        "LGIO,2026-07-01 04:50,68.00,50.00,50.00,M,5.00,29.92\n",
        encoding="utf-8",
    )
    reports = read_station_metar(
        start="2026-07-01", end="2026-07-01", data_dir=tmp_path, live=False
    )
    assert len(reports) == 5
    assert "1 report(s) with dew point above temperature" in caplog.text
    assert "1 with relative humidity outside 0 to 100 %" in caplog.text
    assert "1 with wind direction outside 0 to 360 degrees" in caplog.text
    assert "1 with negative wind speed" in caplog.text


def test_clean_july_subset_logs_no_plausibility_warning(july_reports, caplog):
    caplog.set_level(logging.INFO)
    read_station_metar(start=STATION_START, end=STATION_END, data_dir=FIXTURES_DIR, live=False)
    assert "dew point above temperature" not in caplog.text
    assert "altimeter" in caplog.text  # the final line gives the range of each companion field
