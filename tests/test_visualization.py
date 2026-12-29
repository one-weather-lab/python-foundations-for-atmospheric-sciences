"""
Script Name: test_visualization.py
Purpose: Verify the figures returned by the drawing functions of the notebooks.
Author(s): Christos Giannaros, One Weather Lab, UoI <chris.giannaros@uoi.gr>
Last updated: 2026-12-29
Version: 0.3.0
License: MIT
"""

# --- Imports ---
import cartopy.crs as ccrs
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from cartopy.mpl.geoaxes import GeoAxes
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.figure import Figure
from utils.configuration import GREECE_EXTENT
from utils.visualization import (
    draw_map,
    draw_precipitation_and_temperature,
    draw_precipitation_panels,
    draw_scan,
    draw_scene,
)

# --- Configuration ---
matplotlib.use("Agg")  # no window is opened

# --- Functions ---
# [Failure cases]
# Failures guarded:
# 1. A drawing function does not return its figure and axes, which the notebooks use to add to
#    or save a plot.
# 2. The colour limits passed to draw_map do not reach the drawn mesh, so two maps meant to
#    share a colour scale do not.
# 3. draw_map or draw_scan shows the extent of the data or of the whole globe instead of the
#    requested region.
# 4. draw_scene puts the image edges on the pixel centres, which shifts and shrinks the image by
#    half a pixel on every side.
# 5. draw_scene draws a colour bar when no label is given, or none when one is.
# 6. The legend of draw_precipitation_and_temperature does not name both series.
#
# All fields are small made-up arrays. No test renders a map, because drawing coastlines and
# borders downloads them.


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def small_field():
    # Covers far less than GREECE_EXTENT, so a map that followed its data would be too small.
    return xr.DataArray(
        np.array([[10.0, 20.0, 30.0], [15.0, 25.0, 35.0]]),
        dims=("latitude", "longitude"),
        coords={"latitude": [39.0, 39.5], "longitude": [21.0, 21.5, 22.0]},
    )


@pytest.fixture
def small_scan():
    longitude, latitude = np.meshgrid([20.0, 20.5, 21.0, 21.5], [39.0, 39.4, 39.8])
    return xr.DataArray(
        np.linspace(210.0, 280.0, 12).reshape(3, 4),
        dims=("y", "x"),
        coords={"latitude": (("y", "x"), latitude), "longitude": (("y", "x"), longitude)},
    )


@pytest.fixture
def small_image():
    # Pixel centres 10 m apart, rows north to south.
    return xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        dims=("y", "x"),
        coords={"y": [230.0, 220.0, 210.0], "x": [100.0, 110.0, 120.0, 130.0]},
    )


@pytest.fixture
def event_times():
    return pd.date_range("2026-02-15", periods=4, freq="30min")


def test_draw_map_returns_figure_and_map(small_field):
    figure, axes = draw_map(small_field, title="t", colorbar_label="degC")
    assert isinstance(figure, Figure)
    assert isinstance(axes, GeoAxes)


def test_draw_map_colour_limits_reach_the_mesh(small_field):
    _, axes = draw_map(small_field, title="t", colorbar_label="degC", vmin=0.0, vmax=50.0)
    (mesh,) = [item for item in axes.collections if isinstance(item, QuadMesh)]
    assert mesh.get_clim() == (0.0, 50.0)


def test_draw_map_shows_the_greek_region(small_field):
    _, axes = draw_map(small_field, title="t", colorbar_label="degC")
    west, east, south, north = GREECE_EXTENT
    # The map is in a conic projection, where the view is the rectangle around the four projected
    # corners of the region. The curved southern edge dips below it at the middle longitude, by
    # about 0.1 degree of latitude.
    corners = axes.projection.transform_points(
        ccrs.PlateCarree(),
        np.array([west, east, east, west]),
        np.array([south, south, north, north]),
    )
    # 1 m of tolerance for rounding in the projection.
    assert axes.get_xlim() == pytest.approx((corners[:, 0].min(), corners[:, 0].max()), abs=1.0)
    assert axes.get_ylim() == pytest.approx((corners[:, 1].min(), corners[:, 1].max()), abs=1.0)


def test_draw_scan_returns_figure_and_map_of_the_scan_extent(small_scan):
    figure, axes = draw_scan(small_scan, title="t")
    assert isinstance(figure, Figure)
    assert isinstance(axes, GeoAxes)
    assert axes.get_extent(crs=ccrs.PlateCarree()) == pytest.approx((20.0, 21.5, 39.0, 39.8))


def test_draw_scene_places_edges_half_a_pixel_beyond_the_centres(small_image):
    figure, axes = draw_scene(small_image, title="t")
    assert isinstance(figure, Figure)
    assert isinstance(axes, Axes)
    # Worked by hand: centres 100 to 130 and 210 to 230, pixels of 10 m.
    assert axes.images[0].get_extent() == pytest.approx([95.0, 135.0, 205.0, 235.0])


def test_draw_scene_draws_a_colour_bar_only_with_a_label(small_image):
    unlabelled, _ = draw_scene(small_image, title="t")
    assert len(unlabelled.axes) == 1
    labelled, _ = draw_scene(small_image, title="t", colorbar_label="value")
    assert len(labelled.axes) == 2


def test_draw_precipitation_panels_returns_figure_and_two_plots(event_times):
    half_hourly = xr.DataArray([0.0, 1.0, 2.5, 0.5], dims="time", coords={"time": event_times})
    accumulated = xr.DataArray(
        np.array([[50.0, 60.0], [70.0, 80.0]]),
        dims=("latitude", "longitude"),
        coords={"latitude": [39.75, 39.65], "longitude": [20.75, 20.85]},
    )
    figure, (series_axes, map_axes) = draw_precipitation_panels(
        half_hourly=half_hourly, accumulated=accumulated, title="Precipitation"
    )
    assert isinstance(figure, Figure)
    assert isinstance(series_axes, Axes)
    assert isinstance(map_axes, Axes)


def test_draw_precipitation_and_temperature_legend_names_both_series(event_times):
    hourly_precipitation = xr.DataArray([0.0, 1.0, 2.5, 0.5], dims="time", coords={"time": event_times})
    brightness = xr.DataArray(
        [260.0, 240.0, 220.0, 250.0], dims="time", coords={"time": event_times}
    )
    figure, (precipitation_axes, temperature_axes) = draw_precipitation_and_temperature(
        hourly_precipitation=hourly_precipitation, brightness=brightness, title="Both series"
    )
    assert isinstance(figure, Figure)
    assert isinstance(precipitation_axes, Axes)
    assert isinstance(temperature_axes, Axes)
    names = [text.get_text() for text in precipitation_axes.get_legend().get_texts()]
    assert names == [
        "Hourly precipitation, IMERG Late Run",
        "Brightness temperature at 10.5 µm, FCI",
    ]
