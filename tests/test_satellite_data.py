"""
Script Name: test_satellite_data.py
Purpose: Verify the readers of the IMERG, FCI and Sentinel-2 data, the unit conversion and the
    NDVI against independent values.
Author(s): Christos Giannaros, One Weather Lab, UoI <chris.giannaros@uoi.gr>
Last updated: 2026-12-29
Version: 0.3.0
License: MIT
"""

# --- Imports ---
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from utils.configuration import (
    FCI_ATTRIBUTION,
    IMERG_ATTRIBUTION,
    IOANNINA_LAT,
    IOANNINA_LON,
    PRECIPITATION_EVENT_END,
    PRECIPITATION_EVENT_START,
    SENTINEL2_ATTRIBUTION,
    SENTINEL2_BASIN_WINDOW,
    SENTINEL2_CITY_CENTRE_BOX,
    SENTINEL2_REFLECTANCE_SCALE,
)
from utils.satellite_data import (
    IMERG_SUBSET_FILE,
    SENTINEL2_SUBSET_FILE,
    half_hour_rate_to_mm,
    ndvi,
    read_fci_subset,
    read_imerg_box,
    read_sentinel2_window,
)

# --- Configuration ---
FIXTURES_DIR = Path(__file__).parent / "fixtures"
DATA_DIR = Path(__file__).parents[1] / "data"  # the shipped stored copies, read by one test only
SENTINEL2_CROP_FILE = "sentinel2_city_centre_2026_07_31.nc"  # city-centre box, red and nir
SENTINEL2_SCENE_ID = "S2C_34SDJ_20260731_0_L2A"  # the one scene the stored copies hold

# --- Functions ---
# [Failure cases]
# Failures guarded:
# 1. The stored copy of the February 2026 IMERG rates does not hold the precipitation that an
#    independent reading of the dynamical.org archive on 2026-10-20 measured over the box
#    39.5-39.8 N, 20.7-21.0 E: box mean 109 mm over the three days ending 2026-02-17 and 65 mm
#    on 2026-02-15.
# 2. The half-hour rate is converted to precipitation with the wrong factor: kg m-2 s-1 times 1800 s
#    (the conversion's one home).
# 3. The quality-index variable is read as precipitation, or the box holds the wrong cells.
# 4. Negative precipitation survives QC.
# 5. A fallback read runs silently, or the result loses its attribution or licence.
# 6. A stored FCI scan is not an hourly scan, or its timestamp does not fall strictly
#    on the hour.
# 7. The stored FCI grid does not cover Ioannina and Epirus, misses the 45 x 80 grid shape, or
#    holds a mirrored or shifted part of the scan.
# 8. The stored FCI scans lose their attribution or their licence.
# 9. An FCI brightness temperature falls outside the physical range (190 to 320 K) or has NaNs.
# 10. Requesting an invalid channel does not raise a ValueError.
# 11. The city-centre crop of Sentinel-2 scene S2C_34SDJ_20260731_0_L2A does not hold the
#     57,276 pixels of an independent reading of the scene, or its NDVI median is not 0.15.
# 12. NDVI leaves [-1, 1], wraps around because unsigned integers were subtracted, shows a
#     no-data pixel as an index, or accepts a negative reflectance without complaint.
# 13. The reader of the stored Sentinel-2 window cuts a different window from the one a live
#     read cuts, answers for a scene or a band it does not hold, or reaches beyond the stored
#     window.
# 14. A Sentinel-2 fallback read runs silently, or a Sentinel-2 file loses its attribution.
# 15. The shipped basin window loses a band, changes its data type, or no longer reproduces the
#     city-centre median of 0.15 that the independent reading found.
#
# Box means and sums are computed here only to prove the fixture holds the measured data.
# The notebooks compute their own.


@pytest.fixture(scope="module")
def precipitation_event():
    return read_imerg_box(
        start=PRECIPITATION_EVENT_START, end=PRECIPITATION_EVENT_END, data_dir=FIXTURES_DIR, live=False
    )


@pytest.fixture(scope="module")
def box_mean_mm(precipitation_event):
    return half_hour_rate_to_mm(precipitation_event).mean(["latitude", "longitude"])


@pytest.fixture(scope="module")
def fci_event():
    return read_fci_subset(data_dir=FIXTURES_DIR)


def test_box_holds_three_by_three_cells(precipitation_event):
    # The box of the independent reading is 3 x 3 cells of 0.1 degree. Three days hold 144
    # half hours.
    assert dict(precipitation_event.sizes) == {"time": 144, "latitude": 3, "longitude": 3}
    assert precipitation_event["latitude"].to_numpy() == pytest.approx([39.75, 39.65, 39.55])
    assert precipitation_event["longitude"].to_numpy() == pytest.approx([20.75, 20.85, 20.95])


def test_three_day_total_matches_independent_reading(box_mean_mm):
    # Expected value: an independent reading of the archive on 2026-10-20, 3-day window ending
    # 2026-02-17.
    assert round(float(box_mean_mm.sum())) == 109


def test_wettest_day_matches_independent_reading(box_mean_mm):
    # Expected value: an independent reading of the archive on 2026-10-20, 1-day window ending
    # 2026-02-15.
    assert round(float(box_mean_mm.sel(time="2026-02-15").sum())) == 65


def test_half_hour_rate_to_mm_uses_1800_s():
    # 1 kg m-2 s-1 equals 1 mm/s, so a half hour at 0.001 mm/s leaves 1.8 mm.
    precipitation = half_hour_rate_to_mm(xr.DataArray([0.0, 0.001]))
    assert precipitation.to_numpy() == pytest.approx([0.0, 1.8])
    assert precipitation.attrs["units"] == "mm"


def test_no_negative_precipitation(precipitation_event):
    assert int((precipitation_event < 0).sum()) == 0
    assert int(precipitation_event.isnull().sum()) == 0


def test_qc_masks_negative_rate(tmp_path):
    (tmp_path / IMERG_SUBSET_FILE).write_text(
        "# attribution: test\n"
        "time,latitude,longitude,precipitation_surface\n"
        "2026-02-15 00:00,39.75,20.75,-0.001\n"
        "2026-02-15 00:30,39.75,20.75,0.001\n",
        encoding="utf-8",
    )
    rate = read_imerg_box(start="2026-02-15", end="2026-02-15", data_dir=tmp_path, live=False)
    values = rate.to_numpy().ravel()
    assert np.isnan(values[0])
    assert values[1] == pytest.approx(0.001)


def test_fallback_names_source_attribution_and_licence(precipitation_event, caplog):
    caplog.set_level(logging.INFO)
    read_imerg_box(start=PRECIPITATION_EVENT_START, end=PRECIPITATION_EVENT_END, data_dir=FIXTURES_DIR, live=False)
    assert "Source: stored copy" in caplog.text
    assert precipitation_event.attrs["source"] == "stored copy"
    assert precipitation_event.attrs["attribution"] == IMERG_ATTRIBUTION
    assert precipitation_event.attrs["licence"] == "CC-BY-4.0"


# [FCI Level 1c tests]


def test_fci_hourly_timestamps_on_the_hour(fci_event):
    # Only hourly FCI scans are stored (72 hours for 15-17 Feb 2026).
    assert fci_event.sizes["time"] == 72
    times = pd.DatetimeIndex(fci_event["time"].to_numpy())
    assert (times.minute == 0).all()
    assert (times.second == 0).all()


def test_fci_grid_covers_epirus_and_ioannina(fci_event):
    # Encloses Epirus and places Ioannina near the grid centre
    assert dict(fci_event.sizes) == {"time": 72, "y": 45, "x": 80}
    lats = fci_event["latitude"].to_numpy()
    lons = fci_event["longitude"].to_numpy()
    assert lats.min() <= IOANNINA_LAT <= lats.max()
    assert lons.min() <= IOANNINA_LON <= lons.max()
    dist_sq = (lats - IOANNINA_LAT) ** 2 + (lons - IOANNINA_LON) ** 2
    min_dist_deg = float(np.sqrt(dist_sq.min()))
    assert min_dist_deg < 0.05


@pytest.mark.parametrize(
    ("scan_time", "latitude", "longitude"),
    [
        ("2026-02-15T01:00", 40.10, 20.03),
        ("2026-02-15T12:00", 39.43, 20.23),
        ("2026-02-16T12:00", 40.26, 20.55),
        ("2026-02-17T06:00", 39.42, 21.72),
        ("2026-02-17T14:00", 39.23, 20.53),
    ],
)
def test_fci_coldest_pixel_matches_independent_picture(fci_event, scan_time, latitude, longitude):
    # Expected values: the brightest pixel of the EUMETView picture of the same channel and time
    # over the same area, read on 2026-12-29. A mirrored or shifted cut of the scan fails here.
    scan = fci_event["ir_105"].sel(time=scan_time)
    coldest = scan.isel(scan.argmin(dim=["y", "x"]))
    assert float(coldest["latitude"]) == pytest.approx(latitude, abs=0.1)
    assert float(coldest["longitude"]) == pytest.approx(longitude, abs=0.1)


def test_fci_attribution_and_licence(fci_event):
    # The attribution text follows the pattern of the EUMETSAT Data Policy.
    assert fci_event.attrs["attribution"] == FCI_ATTRIBUTION
    assert "EUMETSAT" in fci_event.attrs["source"]
    assert "licence" in fci_event.attrs
    assert fci_event["ir_105"].attrs["units"] == "K"


def test_fci_physical_temperature_range(fci_event):
    # Plausible winter infrared brightness temperatures: 190 K to 320 K
    tb = fci_event["ir_105"].to_numpy()
    assert not np.isnan(tb).any()
    assert (tb >= 190.0).all()
    assert (tb <= 320.0).all()


def test_fci_channel_selection_and_validation():
    ds_ir = read_fci_subset(data_dir=FIXTURES_DIR, channels="ir_105")
    assert "ir_105" in ds_ir.data_vars
    with pytest.raises(ValueError, match="Requested channel"):
        read_fci_subset(data_dir=FIXTURES_DIR, channels="invalid_channel")


# [Sentinel-2 tests]


@pytest.fixture(scope="module")
def city_crop():
    return xr.open_dataset(FIXTURES_DIR / SENTINEL2_CROP_FILE).load()


@pytest.fixture
def subset_dir(tmp_path):
    # The reader cuts whatever window its stored file holds, so the stored crop stands in for
    # the basin file under the name the reader looks for.
    shutil.copyfile(FIXTURES_DIR / SENTINEL2_CROP_FILE, tmp_path / SENTINEL2_SUBSET_FILE)
    return tmp_path


def test_city_centre_crop_holds_the_independent_reading_pixels(city_crop):
    # Expected value: an independent reading of the scene, 57,276 pixels over the city-centre
    # box.
    assert city_crop["red"].size == 57_276
    assert city_crop["red"].dtype == np.uint16
    assert city_crop["nir"].dtype == np.uint16
    assert city_crop.attrs["scene_id"] == SENTINEL2_SCENE_ID


def test_city_centre_ndvi_median_matches_independent_reading(city_crop):
    # Expected value: an independent reading of scene S2C_34SDJ_20260731_0_L2A, median 0.15.
    index = ndvi(city_crop["red"], city_crop["nir"])
    assert round(float(index.median()), 2) == 0.15
    assert index.attrs["units"] == "1"


def test_ndvi_stays_between_minus_one_and_one(city_crop):
    # The index is a ratio of non-negative values, so it cannot leave [-1, 1].
    index = ndvi(city_crop["red"], city_crop["nir"])
    assert int(index.isnull().sum()) == 0
    assert float(index.min()) >= -1.0
    assert float(index.max()) <= 1.0


def test_ndvi_approaches_both_ends_without_leaving_them():
    # Worked by hand: (65535 - 1) / (65535 + 1) = 0.99997 and its negative.
    red = xr.DataArray(np.array([1, 65535], dtype=np.uint16))
    nir = xr.DataArray(np.array([65535, 1], dtype=np.uint16))
    values = ndvi(red, nir).to_numpy()
    assert values[0] == pytest.approx(65534 / 65536)
    assert values[1] == pytest.approx(-65534 / 65536)
    assert (np.abs(values) <= 1.0).all()


def test_ndvi_blanks_no_data():
    # Zero is the stored no-data value, so a zero in either band gives no index, not 1 or -1.
    red = xr.DataArray(np.array([0, 300, 0, 100], dtype=np.uint16))
    nir = xr.DataArray(np.array([300, 0, 0, 300], dtype=np.uint16))
    values = ndvi(red, nir).to_numpy()
    assert np.isnan(values[:3]).all()
    assert values[3] == pytest.approx(0.5)


def test_ndvi_does_not_wrap_unsigned_integers():
    # Worked by hand: (100 - 200) / (100 + 200) = -1/3. Subtracting in uint16 gives 65436.
    red = xr.DataArray(np.array([200], dtype=np.uint16))
    nir = xr.DataArray(np.array([100], dtype=np.uint16))
    assert float(ndvi(red, nir)[0]) == pytest.approx(-1.0 / 3.0)


def test_ndvi_of_reflectance_matches_the_definition():
    # Worked by hand: (0.3 - 0.1) / (0.3 + 0.1) = 0.5, whatever the scale of the inputs.
    red = xr.DataArray(np.array([0.1]))
    nir = xr.DataArray(np.array([0.3]))
    assert float(ndvi(red, nir)[0]) == pytest.approx(0.5)
    assert float(ndvi(red * SENTINEL2_REFLECTANCE_SCALE, nir * SENTINEL2_REFLECTANCE_SCALE)[0]) == (
        pytest.approx(0.5)
    )


def test_ndvi_rejects_negative_reflectance():
    red = xr.DataArray(np.array([-0.1]))
    nir = xr.DataArray(np.array([0.3]))
    with pytest.raises(ValueError, match="negative"):
        ndvi(red, nir)


def test_subset_read_returns_the_stored_window(city_crop, subset_dir):
    scene = read_sentinel2_window(
        item_id=SENTINEL2_SCENE_ID,
        bands=["red", "nir"],
        bbox=SENTINEL2_CITY_CENTRE_BOX,
        data_dir=subset_dir,
        live=False,
    )
    assert dict(scene.sizes) == {"y": 222, "x": 258}
    assert list(scene.data_vars) == ["red", "nir"]
    assert scene["red"].dtype == np.uint16
    np.testing.assert_array_equal(scene["red"].to_numpy(), city_crop["red"].to_numpy())
    np.testing.assert_array_equal(scene["x"].to_numpy(), city_crop["x"].to_numpy())
    np.testing.assert_array_equal(scene["y"].to_numpy(), city_crop["y"].to_numpy())


def test_subset_read_cuts_a_box_inside_its_window(city_crop, subset_dir):
    # A box of 0.01 degree inside the crop is about 86 columns by 111 rows of 10 m pixels.
    lon_min, _lon_max, lat_min, _lat_max = SENTINEL2_CITY_CENTRE_BOX
    inner_box = (lon_min + 0.01, lon_min + 0.02, lat_min + 0.005, lat_min + 0.015)
    scene = read_sentinel2_window(
        item_id=SENTINEL2_SCENE_ID,
        bands=["nir"],
        bbox=inner_box,
        data_dir=subset_dir,
        live=False,
    )
    assert 80 <= scene.sizes["x"] <= 90
    assert 105 <= scene.sizes["y"] <= 115
    # The cut is a block of the stored array, at the stored coordinates.
    inside = city_crop["nir"].sel(x=scene["x"], y=scene["y"])
    np.testing.assert_array_equal(scene["nir"].to_numpy(), inside.to_numpy())


def test_subset_read_names_source_and_attribution(subset_dir, caplog):
    caplog.set_level(logging.INFO)
    # The fallback says so, and the result carries the attribution.
    scene = read_sentinel2_window(
        item_id=SENTINEL2_SCENE_ID,
        bands=["red", "nir"],
        bbox=SENTINEL2_CITY_CENTRE_BOX,
        data_dir=subset_dir,
        live=False,
    )
    assert "Source: stored copy" in caplog.text
    assert scene.attrs["source"] == "stored copy"
    assert scene.attrs["attribution"] == SENTINEL2_ATTRIBUTION
    assert SENTINEL2_ATTRIBUTION == "Contains modified Copernicus Sentinel data 2026"


def test_crop_fixture_carries_the_attribution(city_crop):
    # The file itself carries the attribution its source requires.
    assert city_crop.attrs["attribution"] == SENTINEL2_ATTRIBUTION


def test_subset_read_refuses_another_scene(subset_dir):
    with pytest.raises(ValueError, match="holds scene"):
        read_sentinel2_window(
            item_id="S2B_34SDJ_20260410_0_L2A",
            bands=["red", "nir"],
            bbox=SENTINEL2_CITY_CENTRE_BOX,
            data_dir=subset_dir,
            live=False,
        )


def test_subset_read_refuses_a_band_it_lacks(subset_dir):
    with pytest.raises(ValueError, match="green"):
        read_sentinel2_window(
            item_id=SENTINEL2_SCENE_ID,
            bands=["red", "green"],
            bbox=SENTINEL2_CITY_CENTRE_BOX,
            data_dir=subset_dir,
            live=False,
        )


def test_subset_read_refuses_a_box_beyond_its_window(subset_dir):
    # The crop holds the city-centre box only, so a box twice as wide reaches beyond it.
    lon_min, lon_max, lat_min, lat_max = SENTINEL2_CITY_CENTRE_BOX
    wide_box = (lon_min - 0.03, lon_max + 0.03, lat_min, lat_max)
    with pytest.raises(ValueError, match="window"):
        read_sentinel2_window(
            item_id=SENTINEL2_SCENE_ID,
            bands=["red", "nir"],
            bbox=wide_box,
            data_dir=subset_dir,
            live=False,
        )


def test_shipped_basin_window_holds_the_scene():
    # Reads the file the notebook falls back to, not a copy: its four bands, its type, its
    # attribution, and the city-centre median of the independent reading, cut from it.
    basin = read_sentinel2_window(
        item_id=SENTINEL2_SCENE_ID,
        bands=["red", "green", "blue", "nir"],
        bbox=SENTINEL2_BASIN_WINDOW,
        data_dir=DATA_DIR,
        live=False,
    )
    assert dict(basin.sizes) == {"y": 1111, "x": 1031}
    assert all(basin[band].dtype == np.uint16 for band in basin.data_vars)
    assert basin.attrs["attribution"] == SENTINEL2_ATTRIBUTION
    city = read_sentinel2_window(
        item_id=SENTINEL2_SCENE_ID,
        bands=["red", "nir"],
        bbox=SENTINEL2_CITY_CENTRE_BOX,
        data_dir=DATA_DIR,
        live=False,
    )
    assert city["red"].size == 57_276
    assert round(float(ndvi(city["red"], city["nir"]).median()), 2) == 0.15
