"""
Script Name: visualization.py
Purpose: Build the maps, satellite images and two-variable plots of the gridded and satellite
    data notebooks.
Author(s): Christos Giannaros, One Weather Lab, UoI <chris.giannaros@uoi.gr>
Last updated: 2026-12-29
Version: 0.1.0
License: MIT
"""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------
from __future__ import annotations

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import xarray as xr
from cartopy.mpl.geoaxes import GeoAxes
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .configuration import GREECE_EXTENT, IOANNINA_LAT, IOANNINA_LON

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DATA_CRS = ccrs.PlateCarree()  # coordinates of every field drawn here, regular longitude-latitude
MAP_RESOLUTION = "50m"  # Natural Earth scale of coastlines and borders
TIME_AXIS_FORMAT = "%d %b %H:%M"  # UTC, on the time axes
HALF_HOUR_DAYS = 1 / 48  # width of a half-hour bar, days
HOUR_DAYS = 1 / 24  # width of an hour bar, days
DEPTH_COLOR = "tab:blue"
TEMPERATURE_COLOR = "tab:red"
PLACE_STYLE = {
    "marker": "*",
    "markersize": 14,
    "color": "red",
    "markeredgecolor": "white",
    "linestyle": "none",
    "label": "Ioannina",
}

# -----------------------------------------------------------------------------
# Functions
# -----------------------------------------------------------------------------
# [Internal helpers]


def _add_map_features(axes: GeoAxes, *, extent: tuple[float, float, float, float]) -> None:
    """
    Add coastlines, borders, Ioannina and labelled grid lines to a map.

    Parameters
    ----------
    axes : cartopy.mpl.geoaxes.GeoAxes
        Map to complete.
    extent : tuple of float
        (lon_min, lon_max, lat_min, lat_max), WGS84 degrees.

    Returns
    -------
    None
    """
    axes.coastlines(resolution=MAP_RESOLUTION)
    axes.add_feature(cfeature.BORDERS.with_scale(MAP_RESOLUTION), linewidth=0.5)
    axes.plot(IOANNINA_LON, IOANNINA_LAT, transform=DATA_CRS, **PLACE_STYLE)
    grid_lines = axes.gridlines(draw_labels=True, linewidth=0.4, color="gray", alpha=0.6)
    grid_lines.top_labels = False
    grid_lines.right_labels = False
    grid_lines.x_inline = False
    grid_lines.y_inline = False
    # Coastlines and borders cover the globe, so the extent is set after them.
    axes.set_extent(extent, crs=DATA_CRS)


def _format_time_axis(axes: Axes) -> None:
    """
    Label the horizontal axis of a time plot in UTC.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Plot whose horizontal axis holds times.

    Returns
    -------
    None
    """
    axes.xaxis.set_major_formatter(mdates.DateFormatter(TIME_AXIS_FORMAT))
    axes.tick_params(axis="x", rotation=30)
    axes.set_xlabel("Time (UTC)")


# [Maps]


def draw_map(
    field: xr.DataArray,
    *,
    title: str,
    colorbar_label: str,
    cmap: str = "YlOrRd",
    vmin: float | None = None,
    vmax: float | None = None,
) -> tuple[Figure, GeoAxes]:
    """
    Draw a latitude-longitude field on a map of the Greek region.

    Parameters
    ----------
    field : xarray.DataArray
        Values on a regular grid with the coordinates latitude and longitude.
    title : str
        Title of the map.
    colorbar_label : str
        Label of the colour bar, with units.
    cmap : str, optional
        Name of the Matplotlib colour map. Default "YlOrRd".
    vmin, vmax : float, optional
        Values at the two ends of the colour bar. By default the extremes of the field.

    Returns
    -------
    tuple of (matplotlib.figure.Figure, cartopy.mpl.geoaxes.GeoAxes)
        The figure and its map.
    """
    west, east, south, north = GREECE_EXTENT
    projection = ccrs.LambertConformal(
        central_longitude=(west + east) / 2, central_latitude=(south + north) / 2
    )
    figure, axes = plt.subplots(figsize=(9, 7), subplot_kw={"projection": projection})
    mesh = axes.pcolormesh(
        field["longitude"],
        field["latitude"],
        field.values,
        shading="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        transform=DATA_CRS,
    )
    _add_map_features(axes, extent=GREECE_EXTENT)
    figure.colorbar(mesh, ax=axes, shrink=0.8, label=colorbar_label)
    axes.set_title(title)
    return figure, axes


def draw_scan(scan: xr.DataArray, *, title: str) -> tuple[Figure, GeoAxes]:
    """
    Draw one infrared scan on a map, cold cloud tops in white.

    Parameters
    ----------
    scan : xarray.DataArray
        Brightness temperature in K, with latitude and longitude given for every pixel.
    title : str
        Title of the map.

    Returns
    -------
    tuple of (matplotlib.figure.Figure, cartopy.mpl.geoaxes.GeoAxes)
        The figure and its map.
    """
    longitude, latitude = scan["longitude"], scan["latitude"]
    figure, axes = plt.subplots(figsize=(8, 6), subplot_kw={"projection": DATA_CRS})
    mesh = axes.pcolormesh(longitude, latitude, scan, cmap="gray_r", transform=DATA_CRS)
    _add_map_features(
        axes,
        extent=(
            float(longitude.min()),
            float(longitude.max()),
            float(latitude.min()),
            float(latitude.max()),
        ),
    )
    figure.colorbar(mesh, ax=axes, shrink=0.8, label="Brightness temperature (K)")
    axes.set_title(title)
    return figure, axes


def draw_scene(
    image: xr.DataArray,
    *,
    title: str,
    colorbar_label: str | None = None,
    cmap: str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
) -> tuple[Figure, Axes]:
    """
    Draw a Sentinel-2 window in its own map coordinates.

    Parameters
    ----------
    image : xarray.DataArray
        Values with the coordinates x and y in metres. A third dimension of length 3 holds the
        red, green and blue parts of a colour image.
    title : str
        Title of the image.
    colorbar_label : str, optional
        Label of the colour bar. Without it no colour bar is drawn.
    cmap : str, optional
        Name of the Matplotlib colour map, for an image of single values.
    vmin, vmax : float, optional
        Values at the two ends of the colour bar. By default the extremes of the image.

    Returns
    -------
    tuple of (matplotlib.figure.Figure, matplotlib.axes.Axes)
        The figure and its plot.
    """
    # The coordinates give pixel centres, so the image edges lie half a pixel beyond them.
    half_pixel = abs(float(image["x"][1] - image["x"][0])) / 2
    edges = (
        float(image["x"].min()) - half_pixel,
        float(image["x"].max()) + half_pixel,
        float(image["y"].min()) - half_pixel,
        float(image["y"].max()) + half_pixel,
    )
    figure, axes = plt.subplots(figsize=(8, 8))
    drawn = axes.imshow(image.values, extent=edges, cmap=cmap, vmin=vmin, vmax=vmax)
    if colorbar_label is not None:
        figure.colorbar(drawn, ax=axes, shrink=0.8, label=colorbar_label)
    axes.set_xlabel("Easting (m, UTM zone 34N)")
    axes.set_ylabel("Northing (m, UTM zone 34N)")
    axes.set_title(title)
    return figure, axes


# [Rain plots]


def draw_rain_panels(
    *, box_depth: xr.DataArray, cell_depth: xr.DataArray
) -> tuple[Figure, tuple[Axes, Axes]]:
    """
    Draw half-hourly rain depth through time beside the depth of each grid cell.

    Parameters
    ----------
    box_depth : xarray.DataArray
        Mean depth over the box per half hour, mm, along time.
    cell_depth : xarray.DataArray
        Depth of the whole period in each cell, mm, by latitude and longitude.

    Returns
    -------
    tuple of (matplotlib.figure.Figure, tuple of matplotlib.axes.Axes)
        The figure and its two plots, time series first.
    """
    figure, (series_axes, cell_axes) = plt.subplots(
        1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [2, 1]}
    )
    # A value covers the half hour that starts at its time.
    series_axes.bar(
        box_depth["time"].values,
        box_depth.values,
        width=HALF_HOUR_DAYS,
        align="edge",
        color=DEPTH_COLOR,
    )
    _format_time_axis(series_axes)
    series_axes.set_ylabel("Box-mean depth per half hour (mm)")
    series_axes.set_title("Half-hourly rain depth over the box")

    mesh = cell_axes.pcolormesh(
        cell_depth["longitude"], cell_depth["latitude"], cell_depth, shading="nearest"
    )
    figure.colorbar(mesh, ax=cell_axes, label="Three-day depth (mm)")
    cell_axes.plot(IOANNINA_LON, IOANNINA_LAT, **PLACE_STYLE)
    cell_axes.set_xticks(cell_depth["longitude"].values)
    cell_axes.set_yticks(cell_depth["latitude"].values)
    cell_axes.set_xlabel("Longitude (degrees east)")
    cell_axes.set_ylabel("Latitude (degrees north)")
    cell_axes.set_title("Three-day depth in each cell")
    cell_axes.legend(loc="lower left")
    figure.tight_layout()
    return figure, (series_axes, cell_axes)


def draw_depth_and_temperature(
    *, hourly_depth: xr.DataArray, brightness: xr.DataArray
) -> tuple[Figure, tuple[Axes, Axes]]:
    """
    Draw hourly rain depth and brightness temperature against one time axis.

    Parameters
    ----------
    hourly_depth : xarray.DataArray
        Mean depth over the box per hour, mm, along time.
    brightness : xarray.DataArray
        Mean brightness temperature over the box, K, along time.

    Returns
    -------
    tuple of (matplotlib.figure.Figure, tuple of matplotlib.axes.Axes)
        The figure and its two vertical axes, depth first.
    """
    figure, depth_axes = plt.subplots(figsize=(10, 4.5))
    bars = depth_axes.bar(
        hourly_depth["time"].values,
        hourly_depth.values,
        width=HOUR_DAYS,
        align="edge",
        color=DEPTH_COLOR,
        label="Box-mean depth (mm per hour)",
    )
    _format_time_axis(depth_axes)
    depth_axes.set_ylabel("Box-mean depth per hour (mm)")
    temperature_axes = depth_axes.twinx()
    (line,) = temperature_axes.plot(
        brightness["time"].values,
        brightness.values,
        color=TEMPERATURE_COLOR,
        label="Box-mean brightness temperature (K)",
    )
    temperature_axes.set_ylabel("Box-mean brightness temperature (K)")
    # Both series fill the plot area, so the legend sits below it.
    depth_axes.legend(
        handles=[bars, line], loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2
    )
    depth_axes.set_title("Rain depth and cloud-top temperature over the box")
    figure.tight_layout()
    return figure, (depth_axes, temperature_axes)
