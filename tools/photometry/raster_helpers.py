import numpy as np
import pyproj


def get_centroid(reference_grid, radius=1737.4e3):

    crs_lonlat = f"+proj=longlat +a={radius} +b={radius} +no_defs"

    # Retrieve the tile's centroid
    xmin = np.min(reference_grid['x'])
    xmax = np.max(reference_grid['x'])
    ymin = np.min(reference_grid['y'])
    ymax = np.max(reference_grid['y'])

    # Compute the centroid in the projected coordinate system.
    centroid_x = (xmin + xmax) / 2
    centroid_y = (ymin + ymax) / 2

    # Use pyproj to transform the centroid to geographic coordinates.
    transformer = pyproj.Transformer.from_crs(reference_grid['crs'], crs_lonlat, always_xy=True)
    centroid_lon, centroid_lat = transformer.transform(centroid_x, centroid_y)

    return centroid_lon, centroid_lat, centroid_x, centroid_y


def stereo_to_cart(reference_grid, radius = 1737.4e3, obs_alt = 0., debug = False):

    crs_lonlat = f"+proj=longlat +a={radius} +b={radius} +no_defs"

    # Create a transformer from the grid's CRS to the target geographic CRS.
    transformer = pyproj.Transformer.from_crs(reference_grid['crs'], crs_lonlat, always_xy=True)

    # Build 1D arrays of cell-centers (already in meters, body-fixed stereographic)
    x = np.asarray(reference_grid['x'].values)
    y = np.asarray(reference_grid['y'].values)

    # Meshgrid to index the raster; keep track of shape
    H, W = len(y), len(x)
    X, Y = np.meshgrid(x, y)  # X.shape == (H,W), Y.shape == (H,W)

    # Robust vectorized transform: flatten → transform → reshape
    xy = np.column_stack([X.ravel(), Y.ravel()])  # (H*W, 2)
    lon_flat, lat_flat = transformer.transform(xy[:, 0], xy[:, 1])  # degrees
    lon = lon_flat.reshape(H, W)
    lat = lat_flat.reshape(H, W)

    # Sanity: ranges and monotonicity
    if debug:
        print(f"lon range: {np.nanmin(lon):.2f} .. {np.nanmax(lon):.2f} deg")
        print(f"lat range: {np.nanmin(lat):.2f} .. {np.nanmax(lat):.2f} deg")
        print(f"lon first row monotone? {np.all(np.diff(lon[H // 2, :]) < 0) or np.all(np.diff(lon[H // 2, :]) > 0)}")
        print(f"lat first col monotone? {np.all(np.diff(lat[:, W // 2]) < 0) or np.all(np.diff(lat[:, W // 2]) > 0)}")

    # convert to BF cartesian
    # Convert geodetic coordinates to radians.
    lon_rad = np.radians(lon)
    lat_rad = np.radians(lat)

    # Convert the geodetic position to rectangular coordinates.
    obs_pos = np.array([
        (radius + obs_alt) * np.cos(lat_rad) * np.cos(lon_rad),
        (radius + obs_alt) * np.cos(lat_rad) * np.sin(lon_rad),
        (radius + obs_alt) * np.sin(lat_rad)
    ])

    return obs_pos

