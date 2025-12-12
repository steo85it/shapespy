import numpy as np
import os
import json
import knoten.csm as kcsm  # Knoten’s CSM helper
import csmapi  # CSM Python bindings are used under the hood by Knoten
from tqdm import tqdm
from matplotlib import pyplot as plt

from raster_helpers import stereo_to_cart, get_centroid
from tools.photometry.csm_helpers import sun_nearest_at
from tools.photometry.helpers import photometric_model_lunar_lambertian, load_list
from tools.io_utils import load_dem_geotiff
from tools.normals import compute_cartesian_normals
from tools.general_util import reassign_normals_with_coords

import argparse

# Instantiate the parser
parser = argparse.ArgumentParser(description='Compute normalized reflectance')
# Required positional argument
parser.add_argument('--pdir', type=str,
                    help='pdir')
parser.add_argument('--dem', type=str,
                    help='dem')
parser.add_argument('--dirout', type=str,
                    help='dirout')
parser.add_argument('--image_name', type=str, required=True,
                    help='Single value, comma-separated list, or file with one name per line')
parser.add_argument('--camera', type=str, required=True,
                    help='Single value, comma-separated list, or file with one path per line')
parser.add_argument('--radf_meas', type=str, required=True,
                    help='Single value, comma-separated list, or file with one path per line')
parser.add_argument('--radius_meters', type=float,
                    help='radius_meters', default=1737.4e3)
parser.add_argument('--debug', type=bool,
                    help='debug', default=False)
args = parser.parse_args()

# collect input arguments
pdir = args.pdir #pdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_11/sfs5_sel0_0.1_1e-3/test_bw_albedo/tile_1150_1750_1550_2150"
base_dem_path = args.dem # os.path.join(pdir, "run-DEM-iter5.tif")
pdir_out = args.dirout # os.path.join(pdir, "photom_e_sfs")
imgs   = load_list(args.image_name) # os.path.join("/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_11", f"{img}.json")
cams   = load_list(args.camera)
radfs  = load_list(args.radf_meas) #os.path.join(pdir, f"run-{img}-final-meas-intensity.tif")
radius_meters = args.radius_meters
h = 0.
debug = args.debug

# create output dir
os.makedirs(pdir_out, exist_ok=True)

### stereo DEM to ecef surface and normals
# read base DEM
assert os.path.exists(base_dem_path), f"{base_dem_path} does not exist"
reference_grid_da = load_dem_geotiff(base_dem_path)

# prepare DEM
reference_grid = {}
reference_grid['x'] = reference_grid_da['x']
reference_grid['y'] = reference_grid_da['y']
reference_grid['crs'] = reference_grid_da.rio.crs

# compute and store surface normals
Nx_path, Ny_path, Nz_path = compute_cartesian_normals(reference_grid_da, pdir_out + "/")

# load normals
nx_ecef = np.load(Nx_path)
ny_ecef = np.load(Ny_path)
nz_ecef = np.load(Nz_path)

# dem to cartesian
surf_ecef = stereo_to_cart(reference_grid, radius = radius_meters)

# compute reflectance at standard 30, 0, 30
radf_30_0_30 = photometric_model_lunar_lambertian(None, None, None, None, None, None,
                                                  alb=1., reflectance_scale=1.,
                                                  A_N=1.0, A=-0.019, B=0.242e-3, C=-1.46e-6,
                                                  emission_angle=0., phase_angle=30., incidence_angle=30.)

for img, isd_path, radf_meas_path in tqdm(zip(imgs, cams, radfs), total=len(imgs)):

    ## MEAS RADF and ISD to Sun and S/C cartesian positions
    # load
    if not os.path.exists(radf_meas_path):
        print(f"{radf_meas_path} does not exist")
        continue
    else:
        radf_meas_da = load_dem_geotiff(radf_meas_path)

    # get centroid
    radf_meas = {}
    radf_meas['x'] = radf_meas_da['x']
    radf_meas['y'] = radf_meas_da['y']
    radf_meas['crs'] = radf_meas_da.rio.crs
    centroid_lon, centroid_lat, _, _ = get_centroid(radf_meas, radius=radius_meters)
    # get cartesian centroid
    lon = np.deg2rad(centroid_lon)
    lat = np.deg2rad(centroid_lat)
    x = (radius_meters + h) * np.cos(lat) * np.cos(lon)
    y = (radius_meters + h) * np.cos(lat) * np.sin(lon)
    z = (radius_meters + h) * np.sin(lat)

    if not os.path.exists(isd_path):
        print(f"{isd_path} does not exist")
        continue

    # compute camera properties (line, samp, et) at centroid
    sensor = kcsm.create_csm(isd_path, verbose=False)  # returns a CSM RasterGM model

    img_pt = sensor.groundToImage(csmapi.EcefCoord(x, y, z), 1e-8)  # precision tol
    et = sensor.getImageTime(img_pt)
    samp = float(img_pt.samp)  # column (zero-based, fractional OK)
    line = float(img_pt.line)  # row (zero-based, fractional OK)

    # read additional info from CSM/json
    with open(isd_path, "r") as f:
        f.readline()  # skip header
        js = json.load(f)

    # Sun position (Moon-fixed, meters)
    et_center = float(js["m_centerEphemerisTime"])
    sun_ecef, _ = sun_nearest_at(et_center, js)
    # Sensor position (Moon-fixed, meters)
    sp_ecef = sensor.getSensorPosition(et)
    sp_ecef = np.array([sp_ecef.x, sp_ecef.y, sp_ecef.z])

    # --- Compute the Sun vector from the observer ---
    # The vector from the observer (on the Moon's surface) to the Sun is:
    # print(sun_ecef)
    # print(surf_ecef)
    vec = sun_ecef[:, np.newaxis, np.newaxis] - surf_ecef
    vec /= np.linalg.norm(vec, axis=0, keepdims=True)
    sx, sy, sz = vec[0], vec[1], vec[2]

    dot_prod = sx * nx_ecef + sy * ny_ecef + sz * nz_ecef
    cos_i = np.clip(dot_prod, -1, 1)

    # The vector from the observer (on the Moon's surface) to the camera is:
    vec = sp_ecef[:, np.newaxis, np.newaxis] - surf_ecef
    vec /= np.linalg.norm(vec, axis=0, keepdims=True)
    lx, ly, lz = vec[0], vec[1], vec[2]

    # compute emission and phase
    dot_prod = -nz_ecef # lx * nx_ecef + ly * ny_ecef + lz * nz_ecef #
    cos_e = np.clip(dot_prod, -1, 1)

    dot_prod = lx * sx + ly * sy + lz * sz
    cos_g = np.clip(dot_prod, -1, 1)

    if debug:
        fig, axes = plt.subplots(2, 3, sharex=True, sharey=True)
        cos_i_da = reassign_normals_with_coords(cos_i, reference_grid_da, Nx_name=f'cos_i')
        cos_i_da.plot(robust=True, ax=axes[0, 0])
        cos_i_path = os.path.join(pdir_out, f"incidence_angle_{img}.tif")
        cos_i_da.rio.to_raster(cos_i_path)
        print(f"Incidence saved to {cos_i_path}")
        cos_e_da = reassign_normals_with_coords(cos_e, reference_grid_da, Nx_name=f'cos_e')
        cos_e_da.plot(robust=True, ax=axes[0, 1])
        cos_e_path = os.path.join(pdir_out, f"emission_angle_{img}.tif")
        cos_e_da.rio.to_raster(cos_e_path)
        print(f"Emission saved to {cos_e_path}")
        cos_g_da = reassign_normals_with_coords(cos_g, reference_grid_da, Nx_name=f'cos_g')
        cos_g_da.plot(robust=True, ax=axes[0, 2])
        cos_g_da.rio.to_raster(os.path.join(pdir_out, f"phase_angle_{img}.tif"))
        print(f"Phase saved to {cos_e_path}")

    if debug:
        print(np.arccos(cos_e))
        print(np.arccos(cos_g))
        e_deg = np.rad2deg(np.arccos(cos_e))
        g_deg = np.rad2deg(np.arccos(cos_g))
        print(np.min(e_deg), np.max(e_deg), np.mean(e_deg))
        print(np.min(g_deg), np.max(g_deg), np.mean(g_deg))

    # compute photometric model at surface
    radf_m = photometric_model_lunar_lambertian(nx_ecef, ny_ecef, nz_ecef, sx, sy, sz,
                                                alb=1., reflectance_scale=1.,
                                                A_N=1.0, A=-0.019, B=0.242e-3, C=-1.46e-6,
                                                emission_angle=np.arccos(cos_e), phase_angle=np.arccos(cos_g), incidence_angle=None
                                                )

    # mask shadows
    import xarray as xr
    radf_meas_da = xr.where(radf_meas_da>0.002, radf_meas_da, radf_meas_da.rio.nodata)
    eps = 0.002
    radf_m = np.where(radf_m>eps, radf_m, np.nan)

    # compute normalized
    radf_obs_30_0_30 = radf_meas_da.values / radf_m * radf_30_0_30
    radf_obs_30_0_30 = np.maximum(radf_obs_30_0_30, 0.)
    exposure = np.nanmedian(radf_obs_30_0_30)
    print(img, exposure)
    radf_obs_30_0_30 /= exposure

    # reassign coordinates and save to geotiff
    radf_obs_30_0_30_da = reassign_normals_with_coords(radf_obs_30_0_30, reference_grid_da, Nx_name=f'radf_{img}_30_0_30')
    radf_obs_30_0_30_path = os.path.join(pdir_out, f"radf_{img}_30_0_30.tif")
    radf_obs_30_0_30_da.rio.to_raster(radf_obs_30_0_30_path)
    print(f"radf_{img}_30_0_30 saved to {radf_obs_30_0_30_path}.")

    if debug:
        radf_meas_da.plot(robust=True, ax=axes[1, 0])
        radf_obs_30_0_30_da.plot(robust=True, ax=axes[1, 1])
        for i in [0,1]:
            for j in [0,1]:
                axes[i, j].set_title("")
        axes[1,2].set_title(round(radf_30_0_30, 2), np.round(exposure, 2))
        plt.show()
    # exit()

