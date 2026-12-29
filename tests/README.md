# Tests

Run every test from the repository root:

```bash
python -m pytest tests
```

The tests use the small datasets in `tests/fixtures/` and require no internet connection. Expected values were derived independently from the original sources, not from the functions under test.

| File | Scope |
|---|---|
| `test_station_data.py` | The reader of the airport reports of July 2026 (737 reports, 10.0 to 38.0 °C, mean 24.8 °C), the unit conversion and the quality control of temperature |
| `test_gridded_data.py` | The readers of the GFS analysis for summer 2021 at the Ioannina grid cell (27 days with a maximum of at least 35 °C, 11 consecutive days ending on 5 August, 40.3 °C on 10 August) and over Greece |
| `test_satellite_data.py` | The IMERG precipitation of February 2026 (109 mm in three days, 65 mm on 15 February), the geolocation of the coldest FCI cloud tops, and the Sentinel-2 NDVI of the city centre (median 0.15) |
| `test_visualization.py` | The plotting functions, including axes, colour limits, map extent and legends |

Code style is checked with `ruff check .` (`ruff` is installed separately).

## Stored Data

The files in `data/` and `tests/fixtures/` were produced with `scripts/build_subsets.py`, except for the airport reports of 25 and 30 August 2026, which were downloaded separately. Existing files are preserved unless `--force` is given, and `--only` limits the run to selected sources (`station`, `gfs`, `gfs-field`, `imerg`, `fci`, `sentinel2`). The `fci` source requires an EUMETSAT Data Store account and the packages `eumdac` and `truststore`, which are not part of the environment.
