"""
Script Name: configuration.py
Purpose: Named constants of the course: places, periods, boxes, attributions and the live-read
    setting.
Author(s): Christos Giannaros, One Weather Lab, UoI <chris.giannaros@uoi.gr>
Last updated: 2026-12-29
Version: 0.6.0
License: MIT
"""

# -----------------------------------------------------------------------------
# Imports
# -----------------------------------------------------------------------------
import os

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
# [Data reading]
# If True, each source is read from its online archive, with the stored copy in data/ as fallback.
# The environment variable OWL_LIVE_READ=false restricts all notebooks to the stored copies.
LIVE_READ = os.environ.get("OWL_LIVE_READ", "true").lower() != "false"

# [Coordinates]
# Coordinates are WGS84 (EPSG:4326) degrees, north and east positive. Dates are
# UTC calendar dates in ISO format. Extents and boxes are ordered
# (lon_min, lon_max, lat_min, lat_max), the order of cartopy's set_extent.

# [Places]
IOANNINA_LAT = 39.665  # city of Ioannina, degrees north
IOANNINA_LON = 20.853  # city of Ioannina, degrees east
# LGIO coordinates are the point geometry of LGIO in the IEM network file
# https://mesonet.agron.iastate.edu/geojson/network/GR__ASOS.geojson
LGIO_LAT = 39.6964  # Ioannina airport station LGIO, degrees north
LGIO_LON = 20.8225  # Ioannina airport station LGIO, degrees east
LGIO_STATION_ID = "LGIO"  # ICAO identifier of the Ioannina airport station
GFS_CELL_LAT = 39.75  # 0.25 degree GFS analysis cell nearest Ioannina, degrees north
GFS_CELL_LON = 20.75  # 0.25 degree GFS analysis cell nearest Ioannina, degrees east
# Encloses Greece's Natural Earth 1:10m admin-0 outline (19.63-28.24 E, 34.82-41.75 N),
# measured 2026-10-26.
GREECE_EXTENT = (19.0, 29.5, 34.5, 42.0)  # Greek regional bounding box

# [Periods]
STATION_START = "2026-07-01"  # first day of the LGIO station month
STATION_END = "2026-07-31"  # last day of the LGIO station month
HEAT_EVENT_START = "2021-06-01"  # first day of the summer 2021 GFS analysis window
HEAT_EVENT_END = "2021-08-31"  # last day of the summer 2021 GFS analysis window
PRECIPITATION_EVENT_START = "2026-02-15"  # first day of the February 2026 precipitation event
PRECIPITATION_EVENT_END = "2026-02-17"  # last day of the February 2026 precipitation event

# [IMERG box]
IMERG_BOX = (20.7, 21.0, 39.5, 39.8)  # box over which IMERG late is averaged

# [Sentinel-2 windows]
# NDVI of scene S2C_34SDJ_20260731_0_L2A (bands red B04 and nir B08, 10 m, EPSG:32634) was
# measured over both windows: 1,145,441 pixels with median 0.38 over the basin window and 57,276
# pixels with median 0.15 over the city-centre box.
SENTINEL2_BASIN_WINDOW = (20.80, 20.92, 39.62, 39.72)  # Ioannina basin window
SENTINEL2_CITY_CENTRE_BOX = (20.84, 20.87, 39.655, 39.675)  # city-centre box in the basin window

# [Sentinel-2 values]
# Stored value per unit of surface reflectance, as the asset metadata lists (scale 0.0001). Stored
# values are read with no offset: the item of scene S2C_34SDJ_20260731_0_L2A sets
# earthsearch:boa_offset_applied to true, and subtracting the listed offset of -0.1 would turn the
# lowest red and blue values of the scene negative. No provider text states this reading for the
# scene; it rests on those checks.
SENTINEL2_REFLECTANCE_SCALE = 10_000  # stored integer per unit of reflectance

# [Quality control]
# Range of plausible air temperatures near the surface, wider than the world records.
TEMPERATURE_RANGE_C = (-90.0, 60.0)  # lowest and highest accepted temperature, degC

# [Attributions]
# Attribution text as given by the dynamical.org STAC collection of each product, without its
# trailing full stop.
GFS_ATTRIBUTION = (
    "NOAA NWS NCEP GFS data processed by dynamical.org "
    "from NOAA Open Data Dissemination archives"
)
IMERG_ATTRIBUTION = (
    "NASA GPM IMERG data processed by dynamical.org "
    "from NASA GES DISC and PPS archives"
)
IMERG_LICENCE = "CC-BY-4.0"  # licence of IMERG on dynamical.org
# Attribution IEM asks for in its data-use statement
# (https://mesonet.agron.iastate.edu/disclaimer.php, read 2026-10-27), which places the
# data in the public domain.
IEM_ATTRIBUTION = "Iowa Environmental Mesonet of Iowa State University"
# FCI text follows the attribution pattern of the EUMETSAT Data Policy, Art. 6.3.
FCI_ATTRIBUTION = "Contains modified EUMETSAT Meteosat data 2026"
# Sentinel-2 text follows the Copernicus legal notice for adapted data, "Contains modified
# Copernicus Sentinel data [Year]".
SENTINEL2_ATTRIBUTION = "Contains modified Copernicus Sentinel data 2026"
