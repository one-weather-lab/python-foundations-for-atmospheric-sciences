"""
Script Name: fallback.py
Purpose: The single switch between a live read and its stored copy, shared by every reader.
Author(s): Christos Giannaros, One Weather Lab, UoI <chris.giannaros@uoi.gr>
Last updated: 2026-12-29
Version: 0.3.0
License: MIT
"""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TypeVar

import pandas as pd

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
SOURCE_LIVE = "live read"  # value of the `source` attribute after a live read
SOURCE_SUBSET = "stored copy"  # value of the `source` attribute after a read of the stored copy

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
LOG = logging.getLogger("owl.python_foundations.fallback")

# -----------------------------------------------------------------------------
# Functions
# -----------------------------------------------------------------------------
Data = TypeVar("Data")


def _read_with_fallback(
    *,
    source_name: str,
    read_live: Callable[[], Data],
    read_subset: Callable[[], Data],
    live: bool,
) -> Data:
    """
    Read a source live and fall back to its stored copy when the live read fails.

    The source in use is recorded in the attributes of the result, which the notebooks
    print. The reason for a switch to the stored copy is logged at INFO level.

    Parameters
    ----------
    source_name : str
        Name of the source, used in the logged source line.
    read_live : callable
        Function without arguments that performs the live read.
    read_subset : callable
        Function without arguments that reads the stored copy.
    live : bool
        If False, the live read is skipped and the stored copy is read directly.

    Returns
    -------
    pandas.DataFrame or xarray.DataArray
        The data read, with ``attrs["source"]`` set to ``"live read"`` or
        ``"stored copy"``.
    """
    if not live:
        reason = "switched off"
    else:
        try:
            data = read_live()
        # A live read can fail in the network, the HTTP layer, the store or the response
        # format. Each of them sends the reader to the stored copy. The INFO message names the
        # kind of error, and the full text, often many lines long, is logged at DEBUG level.
        except Exception as error:  # noqa: BLE001
            reason = f"failed ({type(error).__name__})"
            LOG.debug("[DEBUG] Live read of %s: %s", source_name, error)
        else:
            # A source that answers without rows or values has failed as surely as one that
            # raises, and an empty result would otherwise pass as a live read.
            if data.size > 0:
                LOG.info("[OK] Source: %s of %s.", SOURCE_LIVE, source_name)
                data.attrs["source"] = SOURCE_LIVE
                return data
            reason = "returned no data"
    LOG.info("[INFO] Live read of %s %s. Source: %s.", source_name, reason, SOURCE_SUBSET)
    data = read_subset()
    data.attrs["source"] = SOURCE_SUBSET
    return data


def _check_window_covered(
    *, times: pd.DatetimeIndex, start: str, end: str, subset_name: str
) -> None:
    """
    Stop a read of a stored copy when the requested window extends beyond its dates.

    Parameters
    ----------
    times : pandas.DatetimeIndex
        Timestamps held by the stored copy, UTC.
    start : str
        First requested day, ISO date, UTC.
    end : str
        Last requested day, ISO date, UTC, read as the whole day.
    subset_name : str
        File name of the stored copy, used in the error message.

    Returns
    -------
    None
    """
    first_day = times.min().normalize()
    last_day = times.max().normalize()
    if pd.Timestamp(start) < first_day or pd.Timestamp(end) > last_day:
        raise ValueError(
            f"Window {start} to {end} is not inside the stored copy {subset_name}, "
            f"which holds {first_day:%Y-%m-%d} to {last_day:%Y-%m-%d}."
        )
