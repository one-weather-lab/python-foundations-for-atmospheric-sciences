#!/usr/bin/env python3
"""
Script Name: build_subsets.py
Purpose: Fetch the stored copies of IEM, GFS analysis, IMERG late, MTG FCI and Sentinel-2 data
    once, with attribution.
Author(s): Christos Giannaros, One Weather Lab, UoI <chris.giannaros@uoi.gr>
Last updated: 2026-12-29
Version: 0.4.2
License: MIT

Each stored copy is written to `data/` and copied to `tests/fixtures/`, where the tests read it;
the exception is the GFS field, whose fixture is a 3 x 3 crop cut from its `data/` file.
An existing file is kept unless `--force` is given, because a re-recorded fixture makes every
later test compare the changed data with itself. `--only` limits the run to named sources, so
one source can be re-recorded without touching the others. The Sentinel-2 source writes two
files: the basin window to `data/` and the city-centre crop to `tests/fixtures/` only.
"""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------
from __future__ import annotations

import argparse
import logging
import shutil
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import xarray as xr

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
# [Paths]
ROOT_MARKER = Path("utils") / "configuration.py"  # file that marks the repository root
DATA_DIR_NAME = "data"
FIXTURES_DIR = Path("tests") / "fixtures"

# [Formats]
TIME_FORMAT = "%Y-%m-%d %H:%M"  # UTC timestamps in the stored text files

# [MTG FCI crop]
FCI_ROW_START, FCI_ROW_END = 90, 135  # 45 rows of chunk 0034 covering Epirus, south to north
FCI_COL_START, FCI_COL_END = 3578, 3658  # 80 columns covering Epirus, west to east

# [GFS field fixture crop]
# The test fixture of the Greek-region field keeps every hour of 3 x 3 cells around the
# 39.75 N 20.75 E cell, so the tests read a small file that still holds that cell.
GFS_FIELD_FIXTURE_LATITUDES = (39.5, 40.0)  # south and north edge, degrees north
GFS_FIELD_FIXTURE_LONGITUDES = (20.5, 21.0)  # west and east edge, degrees east
GFS_FIELD_COMPRESSION = {"zlib": True, "complevel": 5, "shuffle": True}  # float32 as stored

# [Sentinel-2 stored copies]
SENTINEL2_SCENE_ID = "S2C_34SDJ_20260731_0_L2A"  # the one scene stored
SENTINEL2_BASIN_BANDS = ["red", "green", "blue", "nir"]  # bands of the basin window in data/
SENTINEL2_CROP_BANDS = ["red", "nir"]  # bands of the city-centre crop in tests/fixtures/
SENTINEL2_CROP_FILE = "sentinel2_city_centre_2026_07_31.nc"
SENTINEL2_ENCODING = {"dtype": "uint16", "zlib": True, "complevel": 5, "shuffle": True}

# [Sources]
SOURCES = ["station", "gfs", "gfs-field", "imerg", "fci", "sentinel2"]  # names accepted by --only

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
LOG = logging.getLogger("owl.python_foundations.build_subsets")

# -----------------------------------------------------------------------------
# Functions
# -----------------------------------------------------------------------------
# [Internal helpers]


def _find_repo_root(start: Path) -> Path:
    """
    Walk up from `start` to the folder holding `utils/configuration.py`.

    Parameters
    ----------
    start : pathlib.Path
        Folder the search starts from.

    Returns
    -------
    pathlib.Path
        The course repository root.
    """
    for folder in (start, *start.parents):
        if (folder / ROOT_MARKER).is_file():
            return folder
    raise FileNotFoundError(f"No folder above {start} holds {ROOT_MARKER}.")


def _header(lines: dict[str, str]) -> str:
    """
    Format the metadata of a stored copy as `# key: value` lines.

    Parameters
    ----------
    lines : dict of str to str
        Metadata keys and values, in output order.

    Returns
    -------
    str
        The header block, one line per key, ending with a newline.
    """
    return "".join(f"# {key}: {value}\n" for key, value in lines.items())


def _write_subset(
    *, file_name: str, build_text: Callable[[], str], repo_root: Path, force: bool
) -> None:
    """
    Write one CSV stored copy to `data/` and `tests/fixtures/`, keeping existing files.

    Parameters
    ----------
    file_name : str
        File name of the stored copy.
    build_text : callable
        Function without arguments that fetches the source and returns the file text.
    repo_root : pathlib.Path
        The course repository root.
    force : bool
        If True, overwrite existing files.

    Returns
    -------
    None
    """
    subset_path = repo_root / DATA_DIR_NAME / file_name
    fixture_path = repo_root / FIXTURES_DIR / file_name
    if not force and subset_path.exists() and fixture_path.exists():
        LOG.warning("[WARN] %s exists in data/ and tests/fixtures/; kept.", file_name)
        return
    if force or not subset_path.exists():
        subset_path.write_text(build_text(), encoding="utf-8")
        LOG.info(
            "[OK] Wrote %s, %d bytes.",
            subset_path.relative_to(repo_root),
            subset_path.stat().st_size,
        )
    else:
        LOG.warning(
            "[WARN] %s kept; pass --force to overwrite.", subset_path.relative_to(repo_root)
        )
    if force or not fixture_path.exists():
        fixture_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(subset_path, fixture_path)
        LOG.info("[OK] Copied to %s.", fixture_path.relative_to(repo_root))
    else:
        LOG.warning(
            "[WARN] %s kept; pass --force to overwrite.", fixture_path.relative_to(repo_root)
        )


def _write_dataset_subset(
    *,
    file_name: str,
    build_dataset: Callable[[], xr.Dataset],
    repo_root: Path,
    force: bool,
) -> None:
    """
    Write one xarray Dataset to NetCDF in `data/` and copy it to `tests/fixtures/`.

    Parameters
    ----------
    file_name : str
        File name of the stored copy.
    build_dataset : callable
        Function without arguments that fetches the source and returns the xarray.Dataset.
    repo_root : pathlib.Path
        The course repository root.
    force : bool
        If True, overwrite existing files.

    Returns
    -------
    None
    """
    subset_path = repo_root / DATA_DIR_NAME / file_name
    fixture_path = repo_root / FIXTURES_DIR / file_name
    if not force and subset_path.exists() and fixture_path.exists():
        LOG.warning("[WARN] %s exists in data/ and tests/fixtures/; kept.", file_name)
        return
    if force or not subset_path.exists():
        dataset = build_dataset()
        encoding = (
            {"ir_105": {"zlib": True, "complevel": 5}}
            if "ir_105" in dataset.data_vars
            else None
        )
        dataset.to_netcdf(subset_path, encoding=encoding)
        LOG.info(
            "[OK] Wrote %s, %d bytes.",
            subset_path.relative_to(repo_root),
            subset_path.stat().st_size,
        )
    else:
        LOG.warning(
            "[WARN] %s kept; pass --force to overwrite.", subset_path.relative_to(repo_root)
        )
    if force or not fixture_path.exists():
        fixture_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(subset_path, fixture_path)
        LOG.info("[OK] Copied to %s.", fixture_path.relative_to(repo_root))
    else:
        LOG.warning(
            "[WARN] %s kept; pass --force to overwrite.", fixture_path.relative_to(repo_root)
        )


def _write_gfs_field_subset(
    *,
    file_name: str,
    build_dataset: Callable[[], xr.Dataset],
    repo_root: Path,
    force: bool,
) -> None:
    """
    Write the stored copy of the GFS field to `data/` and a small crop of it to `tests/fixtures/`.

    The fixture is cut from the stored copy, so the two files hold the same values, and
    an existing file is kept unless `force` is True.

    Parameters
    ----------
    file_name : str
        File name of the stored copy and of its crop.
    build_dataset : callable
        Function without arguments that fetches the source and returns the xarray.Dataset.
    repo_root : pathlib.Path
        The course repository root.
    force : bool
        If True, overwrite existing files.

    Returns
    -------
    None
    """
    subset_path = repo_root / DATA_DIR_NAME / file_name
    fixture_path = repo_root / FIXTURES_DIR / file_name
    if not force and subset_path.exists() and fixture_path.exists():
        LOG.warning("[WARN] %s exists in data/ and tests/fixtures/; kept.", file_name)
        return
    if force or not subset_path.exists():
        dataset = build_dataset()
        dataset.to_netcdf(
            subset_path, encoding={name: GFS_FIELD_COMPRESSION for name in dataset.data_vars}
        )
        LOG.info(
            "[OK] Wrote %s, %d bytes.",
            subset_path.relative_to(repo_root),
            subset_path.stat().st_size,
        )
    else:
        LOG.warning(
            "[WARN] %s kept; pass --force to overwrite.", subset_path.relative_to(repo_root)
        )
    if force or not fixture_path.exists():
        lat_south, lat_north = GFS_FIELD_FIXTURE_LATITUDES
        lon_west, lon_east = GFS_FIELD_FIXTURE_LONGITUDES
        with xr.open_dataset(subset_path) as stored:
            crop = stored.sel(
                latitude=slice(lat_north, lat_south), longitude=slice(lon_west, lon_east)
            ).load()
        crop.attrs["crop"] = (
            f"test fixture, {crop.sizes['latitude']} x {crop.sizes['longitude']} cells, "
            f"{lat_south}-{lat_north} N {lon_west}-{lon_east} E, cut from {file_name} in data/"
        )
        fixture_path.parent.mkdir(parents=True, exist_ok=True)
        crop.to_netcdf(
            fixture_path, encoding={name: GFS_FIELD_COMPRESSION for name in crop.data_vars}
        )
        LOG.info(
            "[OK] Wrote %s, %d bytes.",
            fixture_path.relative_to(repo_root),
            fixture_path.stat().st_size,
        )
    else:
        LOG.warning(
            "[WARN] %s kept; pass --force to overwrite.", fixture_path.relative_to(repo_root)
        )


# [Builders of the stored copies]


def _build_station_text(retrieved: str) -> str:
    """
    Fetch LGIO routine METAR for the station month from IEM, as CSV text.

    Parameters
    ----------
    retrieved : str
        Retrieval time, UTC, written to the header.

    Returns
    -------
    str
        Header block followed by IEM's CSV answer, unchanged.
    """
    from utils.configuration import IEM_ATTRIBUTION, STATION_END, STATION_START
    from utils.station_data import _build_iem_url, _fetch_iem_text

    header = _header(
        {
            "source": "Iowa Environmental Mesonet ASOS archive, station LGIO, "
            "routine METAR, fields tmpf (degF), dwpf (degF), relh (%), drct (deg), "
            "sknt (kt), alti (inHg)",
            "attribution": IEM_ATTRIBUTION,
            "terms": "public domain, https://mesonet.agron.iastate.edu/disclaimer.php",
            "request": _build_iem_url(start=STATION_START, end=STATION_END),
            "retrieved": retrieved,
        }
    )
    return header + _fetch_iem_text(start=STATION_START, end=STATION_END)


def _build_gfs_text(retrieved: str) -> str:
    """
    Fetch GFS analysis 2 m temperature at the Ioannina cell for summer 2021, as CSV text.

    Parameters
    ----------
    retrieved : str
        Retrieval time, UTC, written to the header.

    Returns
    -------
    str
        Header block followed by `time,temperature_2m` rows.
    """
    from utils.configuration import (
        GFS_ATTRIBUTION,
        GFS_CELL_LAT,
        GFS_CELL_LON,
        HEAT_EVENT_END,
        HEAT_EVENT_START,
    )
    from utils.gridded_data import GFS_DATASET_ID, GFS_VARIABLE, _read_gfs_point_live

    temperature = _read_gfs_point_live(start=HEAT_EVENT_START, end=HEAT_EVENT_END)
    LOG.info("[OK] GFS analysis: %d hourly values.", temperature.sizes["time"])
    table = pd.DataFrame(
        {"time": temperature["time"].to_numpy(), GFS_VARIABLE: temperature.to_numpy()}
    )
    header = _header(
        {
            "source": f"dynamical.org {GFS_DATASET_ID}, {GFS_VARIABLE} (degC), "
            f"cell {GFS_CELL_LAT} N {GFS_CELL_LON} E; model analysis, not observations",
            "attribution": GFS_ATTRIBUTION,
            "retrieved": retrieved,
        }
    )
    return header + table.to_csv(index=False, date_format=TIME_FORMAT)


def _build_gfs_field_dataset(retrieved: str) -> xr.Dataset:
    """
    Fetch GFS analysis 2 m temperature over the Greek region for summer 2021.

    Parameters
    ----------
    retrieved : str
        Retrieval time, UTC, written to the dataset attributes.

    Returns
    -------
    xarray.Dataset
        Variable `temperature_2m` (degC), dimensions `time`, `latitude`, `longitude`.
    """
    from utils.configuration import (
        GFS_ATTRIBUTION,
        GREECE_EXTENT,
        HEAT_EVENT_END,
        HEAT_EVENT_START,
    )
    from utils.gridded_data import GFS_DATASET_ID, GFS_VARIABLE, _read_gfs_field_live

    temperature = _read_gfs_field_live(start=HEAT_EVENT_START, end=HEAT_EVENT_END)
    LOG.info("[OK] GFS analysis field: %s.", dict(temperature.sizes))
    # The archive's coordinate metadata holds a nested dict (statistics_approximate), which
    # NetCDF cannot store.
    for name in temperature.coords:
        temperature[name].attrs = {
            key: value
            for key, value in temperature[name].attrs.items()
            if not isinstance(value, dict)
        }
    lon_min, lon_max, lat_min, lat_max = GREECE_EXTENT
    return temperature.to_dataset(name=GFS_VARIABLE).assign_attrs(
        title="GFS analysis 2 m temperature over the Greek region, summer 2021",
        source=f"dynamical.org {GFS_DATASET_ID}, {GFS_VARIABLE} (degC), "
        f"{lat_min}-{lat_max} N {lon_min}-{lon_max} E; model analysis, not observations",
        attribution=GFS_ATTRIBUTION,
        licence="CC-BY-4.0",
        retrieved=retrieved,
    )


def _build_imerg_text(retrieved: str) -> str:
    """
    Fetch IMERG late over the IMERG box for the precipitation event, as CSV text.

    Parameters
    ----------
    retrieved : str
        Retrieval time, UTC, written to the header.

    Returns
    -------
    str
        Header block followed by `time,latitude,longitude,precipitation_surface` rows.
    """
    from utils.configuration import (
        IMERG_ATTRIBUTION,
        IMERG_BOX,
        IMERG_LICENCE,
        PRECIPITATION_EVENT_END,
        PRECIPITATION_EVENT_START,
    )
    from utils.satellite_data import (
        IMERG_DATASET_ID,
        IMERG_VARIABLE,
        _read_imerg_box_live,
    )

    rate = _read_imerg_box_live(start=PRECIPITATION_EVENT_START, end=PRECIPITATION_EVENT_END)
    LOG.info("[OK] IMERG late: %s.", dict(rate.sizes))
    table = rate.to_dataframe(name=IMERG_VARIABLE).reset_index()[
        ["time", "latitude", "longitude", IMERG_VARIABLE]
    ]
    lon_min, lon_max, lat_min, lat_max = IMERG_BOX
    header = _header(
        {
            "source": f"dynamical.org {IMERG_DATASET_ID}, {IMERG_VARIABLE} "
            f"(kg m-2 s-1, mean rate over the half hour starting at `time`), "
            f"box {lat_min}-{lat_max} N {lon_min}-{lon_max} E",
            "attribution": IMERG_ATTRIBUTION,
            "licence": IMERG_LICENCE,
            "retrieved": retrieved,
        }
    )
    return header + table.to_csv(index=False, date_format=TIME_FORMAT)


def _build_fci_dataset(retrieved: str) -> xr.Dataset:
    """
    Fetch MTG FCI Level 1c hourly scans over Epirus for 15-17 February 2026.

    Parameters
    ----------
    retrieved : str
        Retrieval time, UTC, written to dataset attributes.

    Returns
    -------
    xarray.Dataset
        Stored copy of the FCI scans, IR 10.5 brightness temperature in Kelvin.
    """
    import datetime

    import netCDF4
    import numpy as np
    import pyproj
    import truststore

    truststore.inject_into_ssl()
    import eumdac
    from utils.configuration import (
        FCI_ATTRIBUTION,
        PRECIPITATION_EVENT_END,
        PRECIPITATION_EVENT_START,
    )

    cred_path = Path.home() / ".eumdac" / "credentials"
    if not cred_path.is_file():
        cred_path = Path.home() / ".eumdac" / "credentials.txt"
    if not cred_path.is_file():
        raise FileNotFoundError(
            f"EUMETSAT credentials not found in {cred_path}. Run eumdac set-credentials."
        )

    with open(cred_path, "r", encoding="utf-8") as f:
        key, secret = f.read().strip().replace(",", " ").split()[:2]

    auth_lock = threading.Lock()
    token = eumdac.AccessToken((key, secret))
    datastore = eumdac.DataStore(token)
    collection = datastore.get_collection("EO:EUM:DAT:0662")

    def get_token():
        nonlocal token, datastore, collection
        with auth_lock:
            now = datetime.datetime.now(datetime.UTC)
            exp = token.expiration
            if exp is not None and exp.tzinfo is None:
                exp = exp.replace(tzinfo=datetime.UTC)
            if exp is None or (exp - now).total_seconds() < 300:
                token = eumdac.AccessToken((key, secret))
                datastore = eumdac.DataStore(token)
                collection = datastore.get_collection("EO:EUM:DAT:0662")
            return token, datastore, collection

    LOG.info(
        "[INFO] Searching EO:EUM:DAT:0662 for %s to %s...",
        PRECIPITATION_EVENT_START,
        PRECIPITATION_EVENT_END,
    )
    products = list(
        collection.search(
            dtstart=f"{PRECIPITATION_EVENT_START}T00:00:00Z",
            dtend=f"{PRECIPITATION_EVENT_END}T23:59:59Z",
        )
    )

    hourly_prods: list[tuple[str, str]] = []
    for p in products:
        p_str = str(p)
        if "_OPE_" in p_str:
            start_str = p_str.split("_OPE_")[1].split("_")[0]
            if start_str[10:12] == "00":
                hourly_prods.append((start_str, str(p)))

    hourly_prods.sort()
    if len(hourly_prods) != 72:
        raise ValueError(
            f"Expected 72 hourly scans for {PRECIPITATION_EVENT_START} to {PRECIPITATION_EVENT_END}, "
            f"found {len(hourly_prods)}."
        )

    # Fetch reference geometry from first chunk
    ref_pid = hourly_prods[0][1]
    p_ref = datastore.get_product("EO:EUM:DAT:0662", ref_pid)
    entry_ref = next(e for e in p_ref.entries if "_0034.nc" in e)
    with p_ref.open(entry_ref) as f:
        ref_bytes = f.read()

    nc_ref = netCDF4.Dataset("ref.nc", memory=ref_bytes)
    proj_var = nc_ref.groups["data"].variables["mtg_geos_projection"]
    h = float(proj_var.getncattr("perspective_point_height"))
    semi_a = float(proj_var.getncattr("semi_major_axis"))
    semi_b = float(proj_var.getncattr("semi_minor_axis"))
    lon_0 = float(proj_var.getncattr("longitude_of_projection_origin"))
    lat_0 = float(proj_var.getncattr("latitude_of_projection_origin"))
    sweep = str(proj_var.getncattr("sweep_angle_axis"))
    inv_flat = float(proj_var.getncattr("inverse_flattening"))

    proj_attrs = {
        "long_name": "MTG geostationary projection",
        "grid_mapping_name": "geostationary",
        "perspective_point_height": h,
        "latitude_of_projection_origin": lat_0,
        "longitude_of_projection_origin": lon_0,
        "sweep_angle_axis": sweep,
        "semi_major_axis": semi_a,
        "semi_minor_axis": semi_b,
        "inverse_flattening": inv_flat,
    }

    ir105_ref = nc_ref.groups["data"].groups["ir_105"].groups["measured"]
    y_coords = ir105_ref.variables["y"][FCI_ROW_START:FCI_ROW_END].astype(np.float64)
    # The files count x positive to the west, while the geostationary projection counts it
    # positive to the east. Without the change of sign the crop is a mirrored piece of the Atlantic.
    x_coords = -ir105_ref.variables["x"][FCI_COL_START:FCI_COL_END].astype(np.float64)

    proj_geos = pyproj.Proj(
        proj="geos", h=h, lon_0=lon_0, a=semi_a, b=semi_b, sweep=sweep
    )
    xx, yy = np.meshgrid(x_coords * h, y_coords * h)
    lons_arr, lats_arr = proj_geos(xx, yy, inverse=True)
    lats = lats_arr.astype(np.float32)
    lons = lons_arr.astype(np.float32)
    nc_ref.close()

    def fetch_worker(item):
        nonlocal token, datastore, collection
        idx, (start_str, pid) = item
        dt_iso = (
            f"{start_str[:4]}-{start_str[4:6]}-{start_str[6:8]}T"
            f"{start_str[8:10]}:00:00"
        )
        for attempt in range(4):
            try:
                _, ds_store, _ = get_token()
                p = ds_store.get_product("EO:EUM:DAT:0662", pid)
                entry = next(e for e in p.entries if "_0034.nc" in e)
                with p.open(entry) as src:
                    chunk_bytes = src.read()

                nc = netCDF4.Dataset("chunk.nc", memory=chunk_bytes)
                ir_meas = nc.groups["data"].groups["ir_105"].groups["measured"]
                c1 = float(
                    ir_meas.variables["radiance_to_bt_conversion_constant_c1"][:]
                )
                c2 = float(
                    ir_meas.variables["radiance_to_bt_conversion_constant_c2"][:]
                )
                nu = float(
                    ir_meas.variables[
                        "radiance_to_bt_conversion_coefficient_wavenumber"
                    ][:]
                )
                a_coeff = float(
                    ir_meas.variables["radiance_to_bt_conversion_coefficient_a"][:]
                )
                b_coeff = float(
                    ir_meas.variables["radiance_to_bt_conversion_coefficient_b"][:]
                )

                rad = ir_meas.variables["effective_radiance"][
                    FCI_ROW_START:FCI_ROW_END, FCI_COL_START:FCI_COL_END
                ]
                t_eff = (c2 * nu) / np.log(1.0 + (c1 * (nu**3)) / rad)
                tb = (t_eff - b_coeff) / a_coeff
                nc.close()
                return idx, dt_iso, tb.astype(np.float32)
            except Exception as exc:
                if "401" in str(exc):
                    with auth_lock:
                        token = eumdac.AccessToken((key, secret))
                        datastore = eumdac.DataStore(token)
                        collection = datastore.get_collection("EO:EUM:DAT:0662")
                time.sleep(2**attempt)
                if attempt == 3:
                    raise RuntimeError(
                        f"Failed to fetch {pid} after 4 attempts: {exc}"
                    ) from exc

    tb_results = [None] * len(hourly_prods)
    times_list = [None] * len(hourly_prods)

    LOG.info("[INFO] Fetching 72 hourly FCI chunks with 4 workers...")
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(fetch_worker, (i, item)): i
            for i, item in enumerate(hourly_prods)
        }
        for fut in as_completed(futures):
            idx, dt_iso, tb = fut.result()
            tb_results[idx] = tb
            times_list[idx] = np.datetime64(dt_iso)

    tb_array = np.stack(tb_results, axis=0)
    times = np.array(times_list)

    dataset = xr.Dataset(
        data_vars={
            "ir_105": (
                ["time", "y", "x"],
                tb_array,
                {
                    "units": "K",
                    "long_name": "Brightness temperature at 10.5 µm",
                    "standard_name": "toa_brightness_temperature",
                    "grid_mapping": "mtg_geos_projection",
                },
            ),
            "mtg_geos_projection": xr.DataArray(
                np.int32(0),
                attrs=proj_attrs,
            ),
        },
        coords={
            "time": (["time"], times, {"standard_name": "time", "axis": "T"}),
            "y": (
                ["y"],
                y_coords,
                {
                    "units": "rad",
                    "long_name": "scanning angle in the north south direction",
                    "standard_name": "projection_y_coordinate",
                    "axis": "Y",
                },
            ),
            "x": (
                ["x"],
                x_coords,
                {
                    "units": "rad",
                    "long_name": "scanning angle in the east west direction",
                    "standard_name": "projection_x_coordinate",
                    "axis": "X",
                },
            ),
            "latitude": (
                ["y", "x"],
                lats,
                {
                    "units": "degrees_north",
                    "long_name": "latitude",
                    "standard_name": "latitude",
                },
            ),
            "longitude": (
                ["y", "x"],
                lons,
                {
                    "units": "degrees_east",
                    "long_name": "longitude",
                    "standard_name": "longitude",
                },
            ),
        },
        attrs={
            "title": "MTG-I1 FCI Level 1c Epirus hourly subset",
            "source": (
                "EUMETSAT Data Store, collection EO:EUM:DAT:0662 "
                "(MTG-I1 FCI Level 1c FDHSI)"
            ),
            "attribution": FCI_ATTRIBUTION,
            "licence": "EUMETSAT Data Policy (Core data, Free and Unrestricted)",
            "spatial_coverage": "Epirus, Greece (39.08 to 40.40 N, 19.64 to 22.23 E)",
            "repeat_cycle": "hourly scans on the hour",
            "retrieved": retrieved,
        },
    )
    return dataset


def _sentinel2_attributes(
    *, retrieved: str, bands: list[str], window: tuple[float, ...], crs: str
) -> dict[str, str]:
    """
    Describe a stored Sentinel-2 window for its NetCDF global attributes.

    Parameters
    ----------
    retrieved : str
        Retrieval time, UTC.
    bands : list of str
        Band names held by the file.
    window : tuple of float
        The longitude-latitude box the file covers, (lon_min, lon_max, lat_min, lat_max).
    crs : str
        Coordinate reference system of the file's coordinates.

    Returns
    -------
    dict of str to str
        Global attributes, including the attribution the source requires.
    """
    from utils.configuration import SENTINEL2_ATTRIBUTION, SENTINEL2_REFLECTANCE_SCALE

    return {
        "title": f"Sentinel-2 L2A scene {SENTINEL2_SCENE_ID}, window over Ioannina",
        "source": (
            "Element 84 Earth Search STAC, collection sentinel-2-l2a, 10 m band files "
            f"{', '.join(bands)} of scene {SENTINEL2_SCENE_ID}"
        ),
        "attribution": SENTINEL2_ATTRIBUTION,
        "terms": (
            "Copernicus Sentinel data legal notice, "
            "https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice"
        ),
        "scene_id": SENTINEL2_SCENE_ID,
        "crs": crs,
        "window_lon_lat": (
            f"{window[0]}-{window[1]} E, {window[2]}-{window[3]} N"
        ),
        "stored_values": (
            f"uint16, reflectance times {SENTINEL2_REFLECTANCE_SCALE}, read with no offset (the "
            "scene's metadata also lists -0.1; no provider text states which holds for the "
            "scene), 0 is no data"
        ),
        "retrieved": retrieved,
    }


def _write_sentinel2_subsets(*, retrieved: str, repo_root: Path, force: bool) -> None:
    """
    Write the Sentinel-2 basin window to `data/` and its city-centre crop to `tests/fixtures/`.

    The basin window is one live read. The crop is cut from the file just written, by the code
    that reads the stored copy, and compared with a live read of the city-centre box.

    Parameters
    ----------
    retrieved : str
        Retrieval time, UTC, written to the global attributes.
    repo_root : pathlib.Path
        The course repository root.
    force : bool
        If True, overwrite existing files.

    Returns
    -------
    None
    """
    from utils.configuration import SENTINEL2_BASIN_WINDOW, SENTINEL2_CITY_CENTRE_BOX
    from utils.satellite_data import (
        SENTINEL2_SUBSET_FILE,
        _read_sentinel2_live,
        _read_sentinel2_subset,
    )

    subset_path = repo_root / DATA_DIR_NAME / SENTINEL2_SUBSET_FILE
    crop_path = repo_root / FIXTURES_DIR / SENTINEL2_CROP_FILE
    if not force and subset_path.exists() and crop_path.exists():
        LOG.warning("[WARN] %s and %s exist; kept.", SENTINEL2_SUBSET_FILE, SENTINEL2_CROP_FILE)
        return
    if subset_path.exists() and not force:
        LOG.warning("[WARN] %s kept; pass --force to overwrite.", subset_path.name)
    else:
        live_basin = _read_sentinel2_live(
            item_id=SENTINEL2_SCENE_ID,
            bands=SENTINEL2_BASIN_BANDS,
            bbox=SENTINEL2_BASIN_WINDOW,
        )
        basin = live_basin.to_dataset(dim="band")
        basin.attrs = _sentinel2_attributes(
            retrieved=retrieved,
            bands=SENTINEL2_BASIN_BANDS,
            window=SENTINEL2_BASIN_WINDOW,
            crs=live_basin.attrs["crs"],
        )
        basin.to_netcdf(
            subset_path, encoding={band: SENTINEL2_ENCODING for band in SENTINEL2_BASIN_BANDS}
        )
        LOG.info(
            "[OK] Wrote %s, %d bytes (%d rows x %d columns).",
            subset_path.relative_to(repo_root),
            subset_path.stat().st_size,
            basin.sizes["y"],
            basin.sizes["x"],
        )
    if crop_path.exists() and not force:
        LOG.warning("[WARN] %s kept; pass --force to overwrite.", crop_path.name)
        return
    crop = _read_sentinel2_subset(
        item_id=SENTINEL2_SCENE_ID,
        bands=SENTINEL2_CROP_BANDS,
        bbox=SENTINEL2_CITY_CENTRE_BOX,
        data_dir=repo_root / DATA_DIR_NAME,
    ).to_dataset(dim="band")
    direct = _read_sentinel2_live(
        item_id=SENTINEL2_SCENE_ID, bands=SENTINEL2_CROP_BANDS, bbox=SENTINEL2_CITY_CENTRE_BOX
    )
    for band in SENTINEL2_CROP_BANDS:
        if not (direct.sel(band=band).to_numpy() == crop[band].to_numpy()).all():
            raise ValueError(f"The {band} crop cut from the basin file differs from a live read.")
    LOG.info("[OK] The city-centre crop equals a live read of the same box.")
    crop.attrs = _sentinel2_attributes(
        retrieved=retrieved,
        bands=SENTINEL2_CROP_BANDS,
        window=SENTINEL2_CITY_CENTRE_BOX,
        crs=direct.attrs["crs"],
    )
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    crop.to_netcdf(crop_path, encoding={band: SENTINEL2_ENCODING for band in SENTINEL2_CROP_BANDS})
    LOG.info(
        "[OK] Wrote %s, %d bytes (%d rows x %d columns).",
        crop_path.relative_to(repo_root),
        crop_path.stat().st_size,
        crop.sizes["y"],
        crop.sizes["x"],
    )


# -----------------------------------------------------------------------------
# Main Execution
# -----------------------------------------------------------------------------
def main() -> None:
    """
    Build every selected stored copy that does not exist yet.

    Parameters
    ----------
    None

    Returns
    -------
    None
    """
    parser = argparse.ArgumentParser(
        description=(
            "Fetch the stored copies of IEM, GFS analysis, IMERG late, "
            "MTG FCI and Sentinel-2 once."
        )
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=SOURCES,
        default=SOURCES,
        help="build only these sources (default: all); the others are not touched",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing files in data/ and tests/fixtures/",
    )
    args = parser.parse_args()

    repo_root = _find_repo_root(Path(__file__).resolve().parent)
    # utils/ is importable only once the repository root is on the path, so this script
    # and its builders import from utils after this line.
    sys.path.insert(0, str(repo_root))
    from utils.gridded_data import GFS_FIELD_SUBSET_FILE, GFS_SUBSET_FILE
    from utils.satellite_data import FCI_SUBSET_FILE, IMERG_SUBSET_FILE
    from utils.station_data import STATION_SUBSET_FILE

    retrieved = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
    for source, file_name, build in (
        ("station", STATION_SUBSET_FILE, _build_station_text),
        ("gfs", GFS_SUBSET_FILE, _build_gfs_text),
        ("imerg", IMERG_SUBSET_FILE, _build_imerg_text),
    ):
        if source not in args.only:
            continue
        _write_subset(
            file_name=file_name,
            build_text=lambda build=build: build(retrieved),
            repo_root=repo_root,
            force=args.force,
        )

    if "gfs-field" in args.only:
        _write_gfs_field_subset(
            file_name=GFS_FIELD_SUBSET_FILE,
            build_dataset=lambda: _build_gfs_field_dataset(retrieved),
            repo_root=repo_root,
            force=args.force,
        )

    if "fci" in args.only:
        _write_dataset_subset(
            file_name=FCI_SUBSET_FILE,
            build_dataset=lambda: _build_fci_dataset(retrieved),
            repo_root=repo_root,
            force=args.force,
        )

    if "sentinel2" in args.only:
        _write_sentinel2_subsets(retrieved=retrieved, repo_root=repo_root, force=args.force)


if __name__ == "__main__":
    main()
