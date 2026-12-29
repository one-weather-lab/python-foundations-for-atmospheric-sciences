# Architecture

This page is for anyone who wants to change the code. It describes the code as it is. The course itself is presented in `README.md`.

## Summary

Six notebooks teach Python with real weather data. Notebooks 01 and 02 need only Python itself and small text files. Notebooks 03 to 06 read station, model and satellite data through functions in `utils/`. Each of these functions first asks the online source and, when that fails, reads a copy stored in `data/`. The stored copies were made once by `scripts/build_subsets.py`, apart from the two day files of notebook 02, and the tests read small files in `tests/fixtures/`.

One rule keeps the parts together. Every read of an online source goes through `_read_with_fallback()` in `utils/fallback.py`, so a notebook always runs to the end and always says which data it used. The one exception is `search_sentinel2()` in `utils/satellite_data.py`, a search of the online catalogue that has no stored copy.

## Dependencies

```mermaid
flowchart LR
    NB["notebooks/"] --> RD["utils: station_data, gridded_data, satellite_data"]
    NB --> VZ["utils: visualization"]
    NB --> CF["utils: configuration"]
    RD --> FB["utils: fallback"]
    RD --> CF
    VZ --> CF
    BS["scripts/build_subsets.py"] --> RD
    BS --> CF
    TS["tests/"] --> RD
    TS --> VZ
    TS --> FB
    TS --> CF
    BS -. writes .-> DT[("data/ and tests/fixtures/")]
    RD -. reads .-> DT
```

Arrows point from the code that uses to the code that is used. `configuration.py` and `fallback.py` import nothing from the rest of `utils/`. The reading modules do not import each other, and none of them draws a figure. Nothing in `utils/` imports a notebook or the script.

## Flows

### Reading data in a notebook

1. The Setup cell imports `course_config` and takes `LIVE_READ` from it. `LIVE_READ` is true unless the environment variable `OWL_LIVE_READ` is `false` (`utils/configuration.py`).
2. A reader is called with a period or a box, the folder of the stored copies (`data_dir`) and `live`.
3. `_read_with_fallback()` tries the online source. Any error, or an answer without values, leads to the stored copy and to a warning that names the source and the kind of error. The full error text is logged at DEBUG level.
4. The function that reads a stored copy stops with a `ValueError` when the request goes beyond the stored dates, area, scene or bands. It never returns part of a request (`_check_window_covered()`, `_read_sentinel2_subset()`).
5. The reader checks the values. Temperatures outside `TEMPERATURE_RANGE_C` are dropped from station reports and masked in gridded data. Negative precipitation is masked. Doubtful dew point, humidity and wind values of station reports are kept and logged.
6. The result carries `source` (`live read` or `stored copy`) and `attribution` in its `attrs`. The notebooks print `source`.

Notebook 02 does not use the readers, because it teaches how to read a text file. It opens its two day files in `data/` directly.

The Meteosat scans have no online read, since the source needs an account. `read_fci_subset()` reads the stored copy only.

### Making the stored copies

`scripts/build_subsets.py` calls the same reading functions, writes each result with its source, credit and retrieval time to `data/`, and copies it to `tests/fixtures/`. The files of the GFS field and of Sentinel-2 in `tests/fixtures/` are smaller cuts of the stored copies. An existing file is kept unless `--force` is given. The `fci` source needs `eumdac`, `truststore` and a personal access to the EUMETSAT Data Store, none of which is part of the course environment.

### Testing

`python -m pytest tests` compares the functions with values from a separate reading of each source. A new expected value also has to come from such a reading. Otherwise the test would compare the code with itself.

## Components

| File | Holds | Leaves to others |
|---|---|---|
| `utils/configuration.py` | Places, periods, boxes, value limits, credits and `LIVE_READ` | All reading and calculation |
| `utils/fallback.py` | The switch between online source and stored copy, and the check of stored dates | How a source is read |
| `utils/station_data.py` | `read_station_metar()`: airport reports as a table, in °C | The day files of notebook 02 |
| `utils/gridded_data.py` | `read_gfs_analysis_field()` over Greece and `read_gfs_analysis_point()` for one cell | Daily maxima and counts, which notebook 05 calculates |
| `utils/satellite_data.py` | Readers for IMERG, Meteosat and Sentinel-2, `half_hour_rate_to_mm()` and `ndvi()` | Sums, means and masks, which notebook 06 calculates |
| `utils/visualization.py` | Maps, images and rain figures of notebooks 05 and 06 | The figures of notebooks 03 and 04, which are written in their cells |

## Source map

| Question | File |
|---|---|
| Which place, period or box does the course use? | `utils/configuration.py` |
| Which online address is asked? | The `Configuration` part at the top of each reading module |
| How does a precipitation rate become a depth? | `half_hour_rate_to_mm()` in `utils/satellite_data.py` |
| Which credit does a source ask for? | `utils/configuration.py` and `README.md` |
| Which library versions are used? | `environment.yml` and `requirements.txt` |
| Which errors do the tests guard against? | The first lines of each file in `tests/` |

## Verification

| Statement | Checked by |
|---|---|
| The stored copies hold the values of the sources | `test_station_data.py`, `test_gridded_data.py`, `test_satellite_data.py` |
| The Meteosat scans lie at the right place on the map | `test_satellite_data.py`, against pictures of EUMETView |
| A failed or empty online read leads to the stored copy, with a warning | `test_station_data.py` |
| A request beyond the stored copy stops with an error | The three files above |
| Maps keep the requested area and colour limits | `test_visualization.py`, without drawing coastlines, which need a download |
| Sentinel-2 values are read without an offset | Not confirmed by the provider for this image. The reasons are given beside `SENTINEL2_REFLECTANCE_SCALE` in `utils/configuration.py` |
| The online sources answer | Not tested automatically. The printed source of each notebook run shows it |
