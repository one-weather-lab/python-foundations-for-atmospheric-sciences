# Python Foundations for Atmospheric Sciences

The notebooks in this repository accompany the course "Computational Tools for Data Processing" (M228) of the Postgraduate Studies Program ["Atmospheric Sciences and Environment"](https://atmos-physics-uoi.gr/en/home/) at the Department of Physics, University of Ioannina, Greece.

## Notebooks

| # | Title | Core topics |
|---|---|---|
| 01 | 01_python_foundations_i | **Core Python programming** through the decoding, quality control and classification of aviation weather reports, including data types, collections, conditional statements and loops |
| 02 | 02_python_foundations_ii | **Functions, modules and file processing** for reusable calculations of humidity and wind, including error handling and the quality control of station observations |
| 03 | 03_arrays_and_plotting | **Numerical arrays and scientific plotting** with NumPy and Matplotlib, applied to one month of hourly air temperature for daily statistics, the mean diurnal cycle and temperature anomalies |
| 04 | 04_station_data | **Time-series analysis of station observations** with pandas, including data selection, missing values, temporal aggregation and wind direction frequency |
| 05 | 05_gridded_data | **Gridded model analysis and mapping** with xarray and cartopy, applied to GFS 2 m temperature over Greece in summer 2021 for daily extremes, area-weighted means and hot-day frequency |
| 06 | 06_satellite_data | **Satellite data processing** for precipitation (IMERG), cloud-top brightness temperature (Meteosat Third Generation FCI) and vegetation (Sentinel-2 NDVI) over Epirus |

The notebooks are designed for sequential use, and no prior programming experience is required.

## Running the Notebooks

Two execution paths are available.

### Option A: Binder (no installation)

**Run the notebooks via Binder:**

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/one-weather-lab/python-foundations-for-atmospheric-sciences/HEAD)

Open a notebook from `notebooks/` and run its cells sequentially.
The environment builds automatically, and no local setup is required.

### Option B: Local machine

Clone the repository:

```bash
git clone https://github.com/one-weather-lab/python-foundations-for-atmospheric-sciences.git
cd python-foundations-for-atmospheric-sciences
```

Create and activate the conda environment:

```bash
conda env create -f environment.yml
conda activate python-foundations-for-atmospheric-sciences
```

Launch Jupyter Lab:

```bash
jupyter lab notebooks/
```

If you prefer pip over conda, use `pip install -r requirements.txt`.

## Data Credits

The notebooks access station, GFS, IMERG and Sentinel-2 data online and use the copies in `data/` when a source is not accessible.

- **Ioannina airport reports** (`data/iem_lgio_metar_*.csv`) contain routine METARs of LGIO for July 2026, and routine and special METARs for 25 and 30 August 2026, from the Iowa Environmental Mesonet of Iowa State University, https://mesonet.agron.iastate.edu/ (public domain).
- **GFS analysis** (`data/gfs_analysis_t2m_*`) comprises hourly 2 m air temperature over Greece from June to August 2021. NOAA NWS NCEP GFS data processed by dynamical.org from NOAA Open Data Dissemination archives, https://dynamical.org/catalog/noaa-gfs-analysis/ (CC BY 4.0).
- **IMERG precipitation** (`data/imerg_late_ioannina_box_2026_02_15_17.csv`) comprises half-hourly Late Run precipitation rates over Ioannina from 15 to 17 February 2026. NASA GPM IMERG data processed by dynamical.org from NASA GES DISC and PPS archives, https://dynamical.org/catalog/nasa-imerg-analysis-late/ (CC BY 4.0).
- **Meteosat Third Generation FCI imagery** (`data/fci_epirus_2026_02_15_17.nc`) comprises hourly brightness temperature at 10.5 µm over Epirus from 15 to 17 February 2026. Contains modified EUMETSAT Meteosat data 2026, from the EUMETSAT Data Store (collection `EO:EUM:DAT:0662`), redistributed with attribution under the EUMETSAT Data Policy.
- **Sentinel-2 surface reflectance** (`data/sentinel2_ioannina_basin_2026_07_31.nc`) comprises four spectral bands over the Ioannina basin on 31 July 2026. Contains modified Copernicus Sentinel data 2026, from Earth Search by Element 84, https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a, subject to the [Sentinel Data Legal Notice](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice).
- **Coastlines and borders** on the maps of Notebooks 05 and 06 are from Natural Earth, https://www.naturalearthdata.com/. They are downloaded at the first execution, which requires an internet connection.

## Licence

Code is available under the MIT licence, and the text and figures of the notebooks under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Datasets remain subject to the terms of their providers. The full statement is provided in `LICENSE`.
