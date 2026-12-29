"""
Script Name: satellite_data.py
Purpose: Read IMERG late precipitation, MTG FCI scans over Epirus and Sentinel-2 imagery of the
    Ioannina basin, live or from stored copies.
Author(s): Christos Giannaros, One Weather Lab, UoI <chris.giannaros@uoi.gr>
Last updated: 2026-12-29
Version: 0.3.1
License: MIT
"""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------
from __future__ import annotations

import logging
from pathlib import Path

import dynamical_catalog
import numpy as np
import pandas as pd
import pystac_client
import rasterio
import xarray as xr
from rasterio.transform import Affine, from_origin
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds

from .configuration import (
    FCI_ATTRIBUTION,
    IMERG_ATTRIBUTION,
    IMERG_BOX,
    IMERG_LICENCE,
    SENTINEL2_ATTRIBUTION,
    SENTINEL2_REFLECTANCE_SCALE,
)
from .fallback import _check_window_covered, _read_with_fallback

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
# [dynamical.org dataset]
IMERG_DATASET_ID = "nasa-imerg-analysis-late"
# Mean precipitation rate over the half hour, kg m-2 s-1 (equal to mm/s). The dataset's
# other variable, precipitation_quality_index_surface, is a quality index, not precipitation.
IMERG_VARIABLE = "precipitation_surface"

# [MTG FCI dataset]
FCI_DATASET_ID = "EO:EUM:DAT:0662"
# Clean-window infrared channel used for cloud-top and surface temperature
FCI_DEFAULT_CHANNEL = "ir_105"

# [Sentinel-2 L2A on Earth Search]
SENTINEL2_STAC_URL = "https://earth-search.aws.element84.com/v1"
SENTINEL2_COLLECTION = "sentinel-2-l2a"
# Without these, GDAL lists the bucket folder on every open and asks for sidecar files.
SENTINEL2_GDAL_OPTIONS = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
}
SENTINEL2_SOURCE_CRS = "EPSG:4326"  # coordinates of the boxes passed to the readers

# [Stored copies]
IMERG_SUBSET_FILE = "imerg_late_ioannina_box_2026_02_15_17.csv"
FCI_SUBSET_FILE = "fci_epirus_2026_02_15_17.nc"
SENTINEL2_SUBSET_FILE = "sentinel2_ioannina_basin_2026_07_31.nc"

# [Units]
HALF_HOUR_S = 1800.0  # length of one IMERG time step, seconds

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
LOG = logging.getLogger("owl.python_foundations.satellite_data")

# -----------------------------------------------------------------------------
# Functions
# -----------------------------------------------------------------------------
# [Internal helpers]


def _read_imerg_box_live(*, start: str, end: str) -> xr.DataArray:
    """
    Read IMERG late precipitation rate over the Ioannina box from dynamical.org.

    Parameters
    ----------
    start : str
        First day, ISO date, UTC.
    end : str
        Last day, ISO date, UTC, read as the whole day.

    Returns
    -------
    xarray.DataArray
        Half-hourly precipitation rate, kg m-2 s-1, dimensions `time`, `latitude`,
        `longitude`.
    """
    lon_min, lon_max, lat_min, lat_max = IMERG_BOX
    dataset = dynamical_catalog.open(IMERG_DATASET_ID)
    # Latitude runs north to south in this dataset, so its slice runs from lat_max down.
    return (
        dataset[IMERG_VARIABLE]
        .sel(
            latitude=slice(lat_max, lat_min),
            longitude=slice(lon_min, lon_max),
            time=slice(start, end),
        )
        .load()
    )


def _read_imerg_box_subset(*, start: str, end: str, data_dir: Path) -> xr.DataArray:
    """
    Read the stored copy of the IMERG rates and keep the requested days.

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
        Half-hourly precipitation rate, kg m-2 s-1, dimensions `time`, `latitude`,
        `longitude`, latitude north to south as in the live dataset.
    """
    table = pd.read_csv(
        data_dir / IMERG_SUBSET_FILE,
        comment="#",
        parse_dates=["time"],
        dtype={IMERG_VARIABLE: "float32"},
    )
    _check_window_covered(
        times=pd.DatetimeIndex(table["time"]),
        start=start,
        end=end,
        subset_name=IMERG_SUBSET_FILE,
    )
    rate = table.set_index(["time", "latitude", "longitude"])[IMERG_VARIABLE].to_xarray()
    return rate.sortby("latitude", ascending=False).sel(time=slice(start, end))


def _window_for_bbox(
    *, bbox: tuple[float, float, float, float], crs: str, transform: Affine
) -> Window:
    """
    Find the pixel window of a longitude-latitude box on a raster grid.

    Offsets are rounded down and lengths to the nearest whole pixel, as rasterio 1.5.2 does when
    called without arguments (its `op` keyword is ignored). A box therefore gives the same
    window on a whole tile and on any window cut from the tile's pixel grid.

    Parameters
    ----------
    bbox : tuple of float
        (lon_min, lon_max, lat_min, lat_max), WGS84 degrees.
    crs : str
        Coordinate reference system of the raster, for example "EPSG:32634".
    transform : affine.Affine
        Transform of the raster, in the units of `crs`.

    Returns
    -------
    rasterio.windows.Window
        Window in whole pixels.
    """
    lon_min, lon_max, lat_min, lat_max = bbox
    west, south, east, north = transform_bounds(
        SENTINEL2_SOURCE_CRS, crs, lon_min, lat_min, lon_max, lat_max
    )
    window = from_bounds(west, south, east, north, transform=transform)
    return window.round_offsets().round_lengths()


def _stack_bands(
    *,
    arrays: list[np.ndarray],
    bands: list[str],
    transform: Affine,
    crs: str,
) -> xr.DataArray:
    """
    Stack band windows of one grid into one array with map coordinates in metres.

    Parameters
    ----------
    arrays : list of numpy.ndarray
        One window per band, all of one shape, rows north to south.
    bands : list of str
        Band names, in the order of `arrays`.
    transform : affine.Affine
        Transform of the window.
    crs : str
        Coordinate reference system of the window.

    Returns
    -------
    xarray.DataArray
        Stored integers with dimensions `band`, `y`, `x`; `x` and `y` are pixel centres in
        metres of `crs`.
    """
    if len({array.shape for array in arrays}) != 1:
        raise ValueError(f"Bands {bands} are not on one grid; use bands of one resolution.")
    n_rows, n_columns = arrays[0].shape
    x_centres = transform.c + (np.arange(n_columns) + 0.5) * transform.a
    y_centres = transform.f + (np.arange(n_rows) + 0.5) * transform.e
    stack = xr.DataArray(
        np.stack(arrays),
        dims=("band", "y", "x"),
        coords={"band": bands, "y": y_centres, "x": x_centres},
    )
    stack["x"].attrs = {"units": "m", "long_name": "easting"}
    stack["y"].attrs = {"units": "m", "long_name": "northing"}
    stack.attrs["crs"] = crs
    return stack


def _read_sentinel2_live(
    *, item_id: str, bands: list[str], bbox: tuple[float, float, float, float]
) -> xr.DataArray:
    """
    Read a window of a Sentinel-2 L2A scene from Earth Search, one request series per band.

    Parameters
    ----------
    item_id : str
        Scene identifier, for example "S2C_34SDJ_20260731_0_L2A".
    bands : list of str
        Earth Search asset names, for example "red".
    bbox : tuple of float
        (lon_min, lon_max, lat_min, lat_max), WGS84 degrees.

    Returns
    -------
    xarray.DataArray
        Stored integers with dimensions `band`, `y`, `x`, as `_stack_bands` returns them.
    """
    catalog = pystac_client.Client.open(SENTINEL2_STAC_URL)
    search = catalog.search(collections=[SENTINEL2_COLLECTION], ids=[item_id])
    item = next(iter(search.items()), None)
    if item is None:
        raise LookupError(f"Scene {item_id} is not in {SENTINEL2_COLLECTION} on Earth Search.")
    arrays = []
    with rasterio.Env(**SENTINEL2_GDAL_OPTIONS):
        for band in bands:
            with rasterio.open(item.assets[band].href) as source:
                window = _window_for_bbox(
                    bbox=bbox, crs=str(source.crs), transform=source.transform
                )
                arrays.append(source.read(1, window=window))
                window_transform = source.window_transform(window)
                crs = str(source.crs)
    return _stack_bands(arrays=arrays, bands=bands, transform=window_transform, crs=crs)


def _read_sentinel2_subset(
    *,
    item_id: str,
    bands: list[str],
    bbox: tuple[float, float, float, float],
    data_dir: Path,
) -> xr.DataArray:
    """
    Cut a window out of the stored copy of the Sentinel-2 scene, on the grid of the live read.

    Parameters
    ----------
    item_id : str
        Scene identifier; the stored copy holds one scene only.
    bands : list of str
        Band names held by the stored copy.
    bbox : tuple of float
        (lon_min, lon_max, lat_min, lat_max), WGS84 degrees, inside the stored window.
    data_dir : pathlib.Path
        Folder holding the stored copy.

    Returns
    -------
    xarray.DataArray
        Stored integers with dimensions `band`, `y`, `x`, as `_stack_bands` returns them.
    """
    stored = xr.open_dataset(data_dir / SENTINEL2_SUBSET_FILE).load()
    if item_id != stored.attrs["scene_id"]:
        raise ValueError(
            f"The stored copy holds scene {stored.attrs['scene_id']} only, not {item_id}. "
            "Another scene needs the live read."
        )
    missing = [band for band in bands if band not in stored.data_vars]
    if missing:
        raise ValueError(
            f"Band(s) {missing} are not in {SENTINEL2_SUBSET_FILE}. "
            f"Available bands: {list(stored.data_vars)}"
        )
    x_step = float(stored["x"][1] - stored["x"][0])
    y_step = float(stored["y"][0] - stored["y"][1])
    transform = from_origin(
        float(stored["x"][0]) - x_step / 2, float(stored["y"][0]) + y_step / 2, x_step, y_step
    )
    window = _window_for_bbox(bbox=bbox, crs=stored.attrs["crs"], transform=transform)
    row_stop = window.row_off + window.height
    column_stop = window.col_off + window.width
    if (
        window.row_off < 0
        or window.col_off < 0
        or row_stop > stored.sizes["y"]
        or column_stop > stored.sizes["x"]
    ):
        raise ValueError(
            f"The box {bbox} reaches beyond the window held by {SENTINEL2_SUBSET_FILE}."
        )
    cut = stored[bands].isel(
        y=slice(window.row_off, row_stop), x=slice(window.col_off, column_stop)
    )
    stack = cut.to_array(dim="band")
    stack.attrs["crs"] = stored.attrs["crs"]
    return stack


def _apply_precipitation_qc(rate: xr.DataArray) -> xr.DataArray:
    """
    Mask negative precipitation rates as NaN.

    Parameters
    ----------
    rate : xarray.DataArray
        Precipitation rate, kg m-2 s-1.

    Returns
    -------
    xarray.DataArray
        The same values, NaN where negative.
    """
    n_negative = int((rate < 0).sum())
    if n_negative:
        LOG.warning("[WARN] QC masked %d negative precipitation rate(s).", n_negative)
    return rate.where(~(rate < 0))


# [Readers]


def read_imerg_box(
    *, start: str, end: str, data_dir: Path | str, live: bool = True
) -> xr.DataArray:
    """
    Read IMERG late precipitation rate over the IMERG box, live or from the stored copy.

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
        Half-hourly mean precipitation rate, kg m-2 s-1, dimensions `time` (UTC, start of
        each half hour), `latitude`, `longitude` (0.1 degree cell centres); ``attrs``
        carries `units`, `long_name`, `source`, `attribution` and `licence`.
    """
    rate = _read_with_fallback(
        source_name=f"{IMERG_DATASET_ID} on dynamical.org",
        read_live=lambda: _read_imerg_box_live(start=start, end=end),
        read_subset=lambda: _read_imerg_box_subset(start=start, end=end, data_dir=Path(data_dir)),
        live=live,
    )
    source = rate.attrs["source"]
    rate = _apply_precipitation_qc(rate)
    rate.name = IMERG_VARIABLE
    rate.attrs = {
        "units": "kg m-2 s-1",
        "long_name": "IMERG late mean precipitation rate over the half hour",
        "source": source,
        "attribution": IMERG_ATTRIBUTION,
        "licence": IMERG_LICENCE,
    }
    LOG.info(
        "[OK] %d half hours over %d x %d cells.",
        rate.sizes["time"],
        rate.sizes["latitude"],
        rate.sizes["longitude"],
    )
    return rate


def read_fci_subset(
    *,
    data_dir: Path | str,
    channels: list[str] | str | None = None,
) -> xr.Dataset:
    """
    Read the stored copy of the MTG FCI Level 1c scans over Epirus.

    Parameters
    ----------
    data_dir : pathlib.Path or str
        Folder holding the stored copy.
    channels : list of str, str, or None, optional
        Channel or channels to load. If None, all available data channels
        in the stored copy are returned (defaults to ir_105).

    Returns
    -------
    xarray.Dataset
        Dataset holding the requested channel(s) as brightness temperature in Kelvin,
        with coordinates `time` (strictly on the hour, UTC), `y`, `x`, `latitude` (2D),
        and `longitude` (2D); `attrs` carries `source`, `attribution` and `licence`.
    """
    file_path = Path(data_dir) / FCI_SUBSET_FILE
    if not file_path.is_file():
        raise FileNotFoundError(
            f"No stored copy of the FCI scans at {file_path}. "
            "Run scripts/build_subsets.py to create it."
        )
    dataset = xr.open_dataset(file_path).load()

    if channels is not None:
        requested = [channels] if isinstance(channels, str) else list(channels)
        missing = [ch for ch in requested if ch not in dataset.data_vars]
        if missing:
            available = [v for v in dataset.data_vars if v != "mtg_geos_projection"]
            raise ValueError(
                f"Requested channel(s) {missing} not found in {FCI_SUBSET_FILE}. "
                f"Available channels: {available}"
            )
        vars_to_keep = requested + (
            ["mtg_geos_projection"] if "mtg_geos_projection" in dataset.data_vars else []
        )
        dataset = dataset[vars_to_keep]

    dataset.attrs["attribution"] = FCI_ATTRIBUTION

    LOG.info(
        "[OK] Read the stored copy of the FCI scans: %d hourly scans over %d x %d grid.",
        dataset.sizes["time"],
        dataset.sizes["y"],
        dataset.sizes["x"],
    )
    return dataset


def search_sentinel2(
    *,
    bbox: tuple[float, float, float, float],
    start: str,
    end: str,
    max_cloud: float,
) -> list:
    """
    List Sentinel-2 L2A scenes over a box from the Earth Search catalogue, live only.

    Parameters
    ----------
    bbox : tuple of float
        (lon_min, lon_max, lat_min, lat_max), WGS84 degrees.
    start : str
        First day, ISO date, UTC.
    end : str
        Last day, ISO date, UTC, read as the whole day.
    max_cloud : float
        Scenes with a cloud cover below this percentage are listed.

    Returns
    -------
    list of pystac.Item
        Scenes ordered by acquisition time; `item.id` is the scene identifier and
        `item.properties["eo:cloud_cover"]` its cloud cover, percent.
    """
    lon_min, lon_max, lat_min, lat_max = bbox
    catalog = pystac_client.Client.open(SENTINEL2_STAC_URL)
    search = catalog.search(
        collections=[SENTINEL2_COLLECTION],
        bbox=[lon_min, lat_min, lon_max, lat_max],
        datetime=f"{start}T00:00:00Z/{end}T23:59:59Z",
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    scenes = sorted(search.items(), key=lambda item: (item.datetime, item.id))
    LOG.info(
        "[OK] %d scene(s) below %s %% cloud from %s to %s.", len(scenes), max_cloud, start, end
    )
    return scenes


def read_sentinel2_window(
    *,
    item_id: str,
    bands: list[str],
    bbox: tuple[float, float, float, float],
    data_dir: Path | str,
    live: bool = True,
) -> xr.Dataset:
    """
    Read a window of a Sentinel-2 L2A scene, live or from the stored copy.

    Stored values are integers; dividing them by `SENTINEL2_REFLECTANCE_SCALE` gives the
    surface reflectance, read with no offset (the scene's metadata also lists an offset of
    -0.1, and no provider text states which reading holds for the scene). Zero marks no data.
    The stored copy holds one scene and one window of the Ioannina basin, so any other scene
    needs the live read.

    Parameters
    ----------
    item_id : str
        Scene identifier, for example "S2C_34SDJ_20260731_0_L2A".
    bands : list of str
        Earth Search asset names of bands at 10 m, for example ["red", "nir"].
    bbox : tuple of float
        (lon_min, lon_max, lat_min, lat_max), WGS84 degrees.
    data_dir : pathlib.Path or str
        Folder holding the stored copy, used when the live read fails or is skipped.
    live : bool, optional
        If False, read the stored copy without trying Earth Search. Default True.

    Returns
    -------
    xarray.Dataset
        One uint16 variable per band, dimensions `y` and `x` (pixel centres in metres of
        the scene's UTM zone, rows north to south); ``attrs`` carries `source`,
        `attribution`, `scene_id` and `crs`.
    """
    bands = list(bands)
    stack = _read_with_fallback(
        source_name=f"scene {item_id} on Earth Search",
        read_live=lambda: _read_sentinel2_live(item_id=item_id, bands=bands, bbox=bbox),
        read_subset=lambda: _read_sentinel2_subset(
            item_id=item_id, bands=bands, bbox=bbox, data_dir=Path(data_dir)
        ),
        live=live,
    )
    scene = stack.to_dataset(dim="band")
    for band in bands:
        scene[band].attrs = {
            "long_name": f"Sentinel-2 L2A {band} band, stored integer",
            "units": f"1/{SENTINEL2_REFLECTANCE_SCALE} of surface reflectance",
        }
    scene.attrs = {
        "source": stack.attrs["source"],
        "attribution": SENTINEL2_ATTRIBUTION,
        "scene_id": item_id,
        "crs": stack.attrs["crs"],
    }
    LOG.info(
        "[OK] Scene %s: %d bands, %d rows x %d columns.",
        item_id,
        len(bands),
        scene.sizes["y"],
        scene.sizes["x"],
    )
    return scene


# [Unit conversions]


def half_hour_rate_to_mm(rate: xr.DataArray) -> xr.DataArray:
    """
    Convert a half-hour mean precipitation rate into the depth fallen in that half hour.

    $P_{mm} = R \\cdot \\Delta t$, with $R$ in kg m-2 s-1 (equal to mm/s) and
    $\\Delta t = 1800$ s.

    Parameters
    ----------
    rate : xarray.DataArray
        Half-hour mean precipitation rate, kg m-2 s-1.

    Returns
    -------
    xarray.DataArray
        Precipitation over each half hour, mm.
    """
    depth = rate * HALF_HOUR_S
    depth.attrs = {
        **rate.attrs,
        "units": "mm",
        "long_name": "precipitation over the half hour",
    }
    return depth


# [Vegetation index]


def ndvi(red: xr.DataArray, nir: xr.DataArray) -> xr.DataArray:
    """
    Compute the Normalized Difference Vegetation Index of a red and a near-infrared band.

    $\\mathrm{NDVI} = (\\rho_{NIR} - \\rho_{red}) / (\\rho_{NIR} + \\rho_{red})$, which lies
    in [-1, 1] for non-negative inputs. Stored integers and reflectance give the same index.
    A pixel where either band is zero, the no-data value of Sentinel-2 L2A, has no index.

    Parameters
    ----------
    red : xarray.DataArray
        Red band, reflectance or stored integers; not negative.
    nir : xarray.DataArray
        Near-infrared band on the same grid as `red`; not negative.

    Returns
    -------
    xarray.DataArray
        NDVI as float32, unitless; NaN where either band is zero.
    """
    if bool((red < 0).any()) or bool((nir < 0).any()):
        raise ValueError("A band holds a negative value; reflectance is not negative.")
    # Unsigned integers would wrap around in the subtraction, so the bands become floats first.
    red_float = red.astype("float32")
    nir_float = nir.astype("float32")
    index = ((nir_float - red_float) / (nir_float + red_float)).where((red > 0) & (nir > 0))
    index.name = "ndvi"
    index.attrs = {"units": "1", "long_name": "Normalized Difference Vegetation Index"}
    return index
