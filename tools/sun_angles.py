# tools/sun_angles.py
import datetime

import numpy as np
import pandas as pd
import pyproj
# from line_profiler_pycharm import profile
from matplotlib import pyplot as plt
import xarray as xr

from tools.general_util import ned_rotation_matrix


# @profile
def calculate_sun_angles(row, reference_grid, target='SUN', crs_lonlat=None,
                         path_to_furnsh=None, return_eleazi=True, debug=False):
    """Calculate Sun elevation and azimuth for each image based on incidence angle and sub-solar longitude."""

    # # # fix azimuth/elev case
    # sun_elevation = 1.5 # 5.
    # sun_azimuth = row['sslon']  #
    # # if row['sslon'] >= 180:
    # #     sun_azimuth = row['sslon'] #
    # # else:
    # #     sun_azimuth = (180. + row['sslon']) % 360 # --> would use the local horizon
    #
    # return sun_elevation, sun_azimuth

    # sun_elevation = 90 - row['INCIDENCE_ANGLE'] # --> would use the local horizon
    # sun_azimuth = row['SUB_SOLAR_LONGITUDE'] # --> simple arctan of cartesian vectors
    #
    # return sun_elevation, sun_azimuth
    #
    # print('old', sun_elevation, sun_azimuth)

    if crs_lonlat is None:
        crs_lonlat = "+proj=longlat +a=1737.4e3 +b=1737.4e3 +no_defs"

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

    # For the Moon, obtain its radii (in km)
    moon_radius = 1737.4
    obs_alt = 0.

    # Convert the geodetic position to rectangular coordinates.
    obs_pos = np.array([
        (moon_radius + obs_alt) * np.cos(lat_rad) * np.cos(lon_rad),
        (moon_radius + obs_alt) * np.cos(lat_rad) * np.sin(lon_rad),
        (moon_radius + obs_alt) * np.sin(lat_rad)
    ])

    # --- Define time ---
    # Use a time string in UTC; convert to ephemeris time (ET)
    # try:
    epo_utc = row['START_TIME']
    input_YYMMGGHHMMSS = datetime.datetime.strptime(epo_utc.strip(), '%Y-%m-%d %H:%M:%S.%f')
    input_YYMMGGHHMMSS = input_YYMMGGHHMMSS + datetime.timedelta(seconds=15.)
    # except:
    #     print("- shadowcam sun_angle computation")
    #     utc0_shadowcam = 712926550.
    #     epo_utc_j2000 = utc0_shadowcam + float(row['img_name'].split('M0')[-1].split('S')[0])
    #     # Define the J2000 epoch: January 1, 2000, 12:00:00 (TT, approximately)
    #     j2000 = datetime.datetime(2000, 1, 1, 12, 0, 0)
    #     # Compute the corresponding datetime by adding a timedelta.
    #     input_YYMMGGHHMMSS = j2000 + datetime.timedelta(seconds=epo_utc_j2000)
    #     print(f"{row['img_name']} epoch is:", input_YYMMGGHHMMSS)

    format_code = '%Y %m %d %H:%M:%S'
    date_illum_spice = input_YYMMGGHHMMSS.strftime(format_code)
    utc0 = date_illum_spice
    if path_to_furnsh == None:
        path_to_furnsh = 'simple.furnsh'
    possun = get_sourcevec(utc0, target=target, observer='MOON', frame='MOON_ME', stepet=1,
                           et_linspace=np.linspace(0, 1, 1), path_to_furnsh=path_to_furnsh)

    # --- Compute the Sun vector from the observer ---
    # The vector from the observer (on the Moon's surface) to the Sun is:
    vec = possun[0][:, np.newaxis, np.newaxis] - obs_pos
    vec /= np.linalg.norm(vec, axis=0, keepdims=True)
    sx_norm, sy_norm, sz_norm = vec[0], vec[1], vec[2]
    # sx_norm, sy_norm, sz_norm = vec / np.linalg.norm(vec, axis=0)

    # # 1) At the tile centroid only
    # r0 = obs_pos[:, H // 2, W // 2]  # km (do NOT normalize)
    # u_up0 = r0 / np.linalg.norm(r0)  # unit radial up
    # los0 = possun[0] - r0  # km
    # u_los0 = los0 / np.linalg.norm(los0)
    # centroid_emis_deg = np.degrees(np.arccos(np.clip(u_up0 @ u_los0, -1, 1)))
    # print("Centroid emission ~", centroid_emis_deg, "deg")

    # rc = obs_pos[:, obs_pos.shape[1] // 2, obs_pos.shape[2] // 2]
    # rc /= np.linalg.norm(rc)
    # uc = (possun[0] - rc)
    # uc /= np.linalg.norm(uc)
    # print("Centroid emission ~", np.degrees(np.arccos(np.clip(rc @ uc, -1, 1))), "deg")

    # 6) Quick sanity: emission vs radial-up (should be ~0–2° for NAC)
    if debug:
        n_up = obs_pos / np.linalg.norm(obs_pos, axis=0, keepdims=True)           # radial normal
        cos_e0 = np.clip(np.sum(n_up * vec, axis=0), -1.0, 1.0)
        e0_med = np.nanmedian(np.degrees(np.arccos(cos_e0)))
        print(f"[diag] median emission (radial-normal proxy) = {e0_med:.2f} deg")

    if not return_eleazi:
        return sx_norm, sy_norm, sz_norm

    shape = sx_norm.shape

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

    R_ned = ned_rotation_matrix(np.radians(centroid_lat), np.radians(centroid_lon))
    s_global = np.vstack([sx_norm.ravel(), sy_norm.ravel(), sz_norm.ravel()])
    s_ned = R_ned @ s_global
    s_ned = s_ned.T

    sx_norm = s_ned[:, 0].reshape(shape)
    sy_norm = s_ned[:, 1].reshape(shape)
    sz_norm = s_ned[:, 2].reshape(shape)

    # Compute sun elevation (altitude) as the arcsin of the vertical component.
    sun_elevation_rad = np.arcsin(-sz_norm)
    sun_elevation = np.degrees(sun_elevation_rad)

    # Compute sun azimuth using arctan2 of the horizontal components.
    sun_azimuth_rad = np.arctan2(sy_norm, sx_norm)
    sun_azimuth = np.degrees(sun_azimuth_rad)

    print(sun_elevation, sun_azimuth)

    # return 5., (sun_azimuth + 180)%360 # shadowcam
    return sun_elevation, sun_azimuth # regular sfs

def compute_azimuth_elevation(observer_lat, observer_lon, target_pos, observer_alt=0):
    """
    Computes the azimuth and elevation angles from a given observer's location on Earth to a target position in ECEF coordinates.

    :param observer_lat: Latitude of the observer in degrees.
    :param observer_lon: Longitude of the observer in degrees.
    :param observer_alt: Altitude of the observer in meters.
    :param target_pos: Target position in ECEF coordinates (array-like of x, y, z).
    :return: Tuple of azimuth and elevation angles in degrees.

    Example:
    # >>> target_pos_input = [1.41432411e+08, -5.58812792e+07, -1.11768748e+06]
    # >>> observer_lon = 29
    # >>> observer_lat = -85.38
    # >>> observer_alt = 0
    # >>> azimuth_deg, elevation_deg = compute_azimuth_elevation(observer_lat, observer_lon, observer_alt, target_pos)
    # >>> print(azimuth_deg, elevation_deg)
    """

    # Convert latitude and longitude to radians
    lat_rad = np.radians(observer_lat)
    lon_rad = np.radians(observer_lon)

    # Observer's local frame transformation matrix (ECEF to ENU)
    trans_matrix = np.array([
        [-np.sin(lon_rad), np.cos(lon_rad), 0],
        [-np.sin(lat_rad) * np.cos(lon_rad), -np.sin(lat_rad) * np.sin(lon_rad), np.cos(lat_rad)],
        [np.cos(lat_rad) * np.cos(lon_rad), np.cos(lat_rad) * np.sin(lon_rad), np.sin(lat_rad)]
    ])

    # Convert target position from ECEF to ENU coordinates
    local_vector = np.dot(trans_matrix, target_pos - np.array([0, 0, observer_alt]))

    # Compute azimuth and elevation
    east = local_vector[0]
    north = local_vector[1]
    up = local_vector[2]
    azimuth_rad = np.arctan2(east, north)
    elevation_rad = np.arcsin(up / np.linalg.norm(local_vector))

    # Convert from radians to degrees
    azimuth_deg = np.degrees(azimuth_rad)
    elevation_deg = np.degrees(elevation_rad)

    return azimuth_deg, elevation_deg

def get_sourcevec(utc0, target, observer, frame, utc1=0, stepet=1, et_linspace=None, path_to_furnsh='aux/simple.furnsh'):
    '''This script uses SPICE to compute a trajectory for the sun, loads a
        shape model discretizing a patch of the lunar south pole (made using
        lsp_make_obj.py), and a compressed form factor matrix for that
        shape model (computed using lsp_compress_form_factor_matrix.py).
        It then proceeds to compute the steady state temperature at each sun
        position, writing a plot of the temperature to disk for each sun
        position.

        '''
    import numpy as np
    import spiceypy as spice

    clktol = '10:000'
    spice.kclear()

    spice.furnsh(path_to_furnsh)
    et0 = spice.str2et(utc0)
    if np.max(et_linspace) is None:
        et1 = spice.str2et(utc1)
        nbet = int(np.ceil((et1 - et0) / stepet))
        et = np.linspace(et0, et1, nbet)
    else:
        # add first epoch to array of time steps
        et = et0 + et_linspace

    # Sun positions over time period
    possun = spice.spkpos(target, et, frame, 'LT+S', observer)[0]

    return possun
