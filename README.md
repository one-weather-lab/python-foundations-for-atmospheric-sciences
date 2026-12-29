# Python Foundations for Atmospheric Sciences

Six notebooks lead from the first lines of Python to weather station, model and satellite data. All examples use real data, mostly from Ioannina, Greece. The notebooks form the Python part of the course M228 of the Postgraduate Studies Program ["Atmospheric Sciences and Environment"](https://atmos-physics-uoi.gr/en/home/) at the Department of Physics, University of Ioannina. No previous experience with Python is needed.

## Notebooks

| # | Title | Core topics |
|---|---|---|
| 01 | 01_python_foundations_i | Values and names, text, lists and dictionaries, conditions and loops, applied to airport weather reports |
| 02 | 02_python_foundations_ii | Functions, modules, files and errors, applied to airport reports |
| 03 | 03_arrays_and_plotting | Arrays with NumPy and figures with matplotlib, applied to one month of hourly reports |
| 04 | 04_station_data | Tables with pandas, with time series, groups and missing values |
| 05 | 05_gridded_data | Gridded model data with xarray and maps with cartopy, applied to the heat of summer 2021 in Greece |
| 06 | 06_satellite_data | Satellite rainfall, cloud-top temperature and vegetation, applied to Epirus and the Ioannina basin |

The notebooks build on one another and are meant to be read in this order. Each one holds worked examples, short tasks with an empty cell for the answer, and a longer closing task.

## Running the Notebooks

### Option A: Binder (no installation)

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/one-weather-lab/python-foundations-for-atmospheric-sciences/main?urlpath=lab/tree/notebooks)

Binder opens the notebooks in the web browser. The first start can take several minutes. A session closes after about 10 minutes without activity, and everything written in it is then lost. To keep completed tasks, download the notebook before closing the page (right-click on its name in the file list, then **Download**).

### Option B: Own computer (Windows, macOS and Linux)

1. Install [Miniforge](https://conda-forge.org/download/), which provides Python and the `conda` command, and [Git](https://git-scm.com/downloads).
2. Open a terminal. On Windows, this is the *Miniforge Prompt* in the Start menu.
3. Copy the course to the computer:

   ```bash
   git clone https://github.com/one-weather-lab/python-foundations-for-atmospheric-sciences.git
   cd python-foundations-for-atmospheric-sciences
   ```

   Without Git, choose **Code** and then **Download ZIP** on the GitHub page, and extract the file.
4. Install the libraries of the course. This step is needed only once:

   ```bash
   conda env create -f environment.yml
   ```

5. Start JupyterLab. These two commands are needed every time:

   ```bash
   conda activate python-foundations-for-atmospheric-sciences
   jupyter lab notebooks/
   ```

With an existing Python 3.12 or newer, `pip install -r requirements.txt` in a virtual environment replaces step 4.

## Data

The notebooks read most of their data over the internet. When a source does not answer, they use the copy stored in `data/` and print which of the two was used. On Binder, some sources can be out of reach, so the stored copies are used more often there. To use only the stored copies, set `OWL_LIVE_READ` to `false` before starting JupyterLab (`set OWL_LIVE_READ=false` on Windows, `export OWL_LIVE_READ=false` on macOS and Linux). The coastlines and borders of the maps are downloaded from Natural Earth the first time a map is drawn.

| Data | Period and area | Credit |
|---|---|---|
| Airport weather reports (METAR) of Ioannina (LGIO) | July 2026, and 25 and 30 August 2026 | Iowa Environmental Mesonet of Iowa State University, https://mesonet.agron.iastate.edu/ (public domain) |
| Air temperature at 2 m, Global Forecast System (GFS) analysis | June to August 2021, Greece | NOAA NWS NCEP GFS data processed by dynamical.org from NOAA Open Data Dissemination archives, https://dynamical.org/catalog/noaa-gfs-analysis/ (CC BY 4.0) |
| Satellite rainfall, IMERG late | 15 to 17 February 2026, Ioannina | NASA GPM IMERG data processed by dynamical.org from NASA GES DISC and PPS archives, https://dynamical.org/catalog/nasa-imerg-analysis-late/ (CC BY 4.0) |
| Cloud-top temperature, Meteosat Third Generation, hourly scans | 15 to 17 February 2026, Epirus | Contains modified EUMETSAT Meteosat data 2026 |
| Sentinel-2 image in four colour bands | 31 July 2026, Ioannina basin | Contains modified Copernicus Sentinel data 2026 |

## Contents

| Folder or file | Content |
|---|---|
| `notebooks/` | The six notebooks |
| `data/` | The stored copies of the data |
| `utils/` | Python functions that the notebooks use to read data and draw maps |
| `scripts/` | The program that prepared most of the stored copies |
| `tests/` | Automatic checks of the functions and the stored data |
| `ARCHITECTURE.md` | A description of the code, for anyone who wants to change it |
| `environment.yml`, `requirements.txt` | The list of libraries, with their versions |

## Licence

The code is available under the MIT licence, and the text and figures of the notebooks under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data keep the terms of their sources. The full statement is in `LICENSE`.
