# Tests

The tests check the functions in `utils/` and the stored data. They read small files in `tests/fixtures/` and never use the internet. Run them from the main folder of the repository, in the environment of the course:

```bash
python -m pytest tests
```

## Test files

Each file opens with the full list of errors it guards against.

| File | Checks |
|---|---|
| `test_station_data.py` | The airport reports of July 2026 (737 reports, 10.0 to 38.0 °C, mean 24.8 °C), the conversion from °F to °C, and the removal of impossible temperatures |
| `test_gridded_data.py` | The GFS analysis of summer 2021 near Ioannina (27 days of 35 °C or more, an 11-day run ending on 5 August, 40.3 °C on 10 August) and the field over Greece |
| `test_satellite_data.py` | The IMERG rainfall of February 2026 (109 mm in three days, 65 mm on 15 February), the position of the coldest cloud tops against the pictures of EUMETView, and the Sentinel-2 vegetation index of the city centre (median 0.15) |
| `test_visualization.py` | The plotting functions: axes, colour limits, extent and legend |

The tests of the data also check that a stored copy names its source and its credit. The expected values come from a separate reading of each source and never from the functions themselves.

The style of the code is checked with `ruff check .`, where `ruff` is installed separately.

## Stored data

`scripts/build_subsets.py` prepared the files in `data/` and `tests/fixtures/`, except for the airport reports of 25 and 30 August 2026, which were downloaded separately as their first lines state. It keeps every file that already exists. The option `--force` replaces the files, and `--only` limits the run to one or more of `station`, `gfs`, `gfs-field`, `imerg`, `fci` and `sentinel2`. The `fci` source needs an account at the EUMETSAT Data Store and the packages `eumdac` and `truststore`, which are not part of the course environment.

| File in `data/` | Content | Size |
|---|---|---|
| `iem_lgio_metar_2026_07.csv` | Hourly reports of Ioannina airport, July 2026 | 42 kB |
| `iem_lgio_metar_2026_08_25.csv`, `iem_lgio_metar_2026_08_30.csv` | Reports of single days, used in notebook 02 | 3 and 4 kB |
| `gfs_analysis_t2m_ioannina_2021_06_08.csv` | GFS analysis temperature of the cell nearest Ioannina, June to August 2021 | 54 kB |
| `gfs_analysis_t2m_greece_2021_06_08.nc` | The same variable over Greece, 31 by 43 cells | 2.4 MB |
| `imerg_late_ioannina_box_2026_02_15_17.csv` | IMERG late rainfall rate, 3 by 3 cells | 60 kB |
| `fci_epirus_2026_02_15_17.nc` | Brightness temperature at 10.5 µm over Epirus, 45 by 80 pixels, hourly | 0.7 MB |
| `sentinel2_ioannina_basin_2026_07_31.nc` | Red, green, blue and near-infrared bands, 1,111 by 1,031 pixels of 10 m | 5.9 MB |

In `tests/fixtures/`, the GFS field over Greece and the Sentinel-2 image are smaller cuts of the same data.
