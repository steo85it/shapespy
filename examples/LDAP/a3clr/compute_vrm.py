import os
import sys

import rasterio
import numpy as np
import xarray as xr
from rasterio.enums import Resampling
from scipy.ndimage import uniform_filter
from matplotlib import pyplot as plt
from tools.normals import calculate_padded_normals, calculate_proj_normals
from tqdm import tqdm

tileid = int(sys.argv[1])
tdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_{tileid}"
sfsdem_path = os.path.join(tdir, "sel_0", "products", f"A3{tileid:02}_GLDELEV_001.tif")
mask_path = os.path.join(tdir, "sel_0", "products", f"A3{tileid:02}_GLDMASK_001.tif")
ldem_path = os.path.join(tdir, f"ldem_{tileid}_5mpp.tif")
ldec_path = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/LDEC_83S_10MPP_ADJ.TIF"

mask = xr.open_dataarray(mask_path).squeeze()
mask = mask > 1

# Window size (odd integer)
window_sizes = [1, 2, 4, 10, 20, 40, 80, 160, 320]
# window_sizes = [10, 20, 40, 80, 160, 320]

# # prepare plot
# fig, axes = plt.subplots(2, 3, sharey=True, sharex=True, figsize=(10, 5))

# if not os.path.exists(vrm_path):
ldem = xr.open_dataarray(ldem_path, mask_and_scale=True).squeeze()
sfsdem = xr.open_dataarray(sfsdem_path, mask_and_scale=True).squeeze()
ldec = xr.open_dataarray(ldec_path, mask_and_scale=True).squeeze()
# dem.plot(robust=True)
# plt.show()

for baseline in tqdm(window_sizes):
    # Paths to input normal component rasters
    for idx, (dpath, sol) in enumerate({ldem_path:ldem, sfsdem_path:sfsdem}.items()):

        idx = idx + 4

        resx, resy = sol.rio.resolution()

        vrm_path = os.path.join(os.path.dirname(dpath), f"vrm_{int(baseline*resx)}_{idx}.tif")
        slope_path = os.path.join(os.path.dirname(dpath), f"slope_{int(baseline*resx)}_{idx}.tif")
        aspect_path = os.path.join(os.path.dirname(dpath), f"aspect_{int(baseline*resx)}_{idx}.tif")

        # nx_path, ny_path, nz_path = calculate_padded_normals(dem, os.path.dirname(sol)+"/", crs_lonlat=None,
        #                                                      moon_radius=1737400, obs_alt=0, padding=1)
        nx_path, ny_path, nz_path = calculate_proj_normals(sol, os.path.dirname(dpath)+"/", padding=1)
        template_da = xr.open_dataarray(dpath, mask_and_scale=True).squeeze()

        # 4) Clip or reproject each to EXACTLY match the reference grid (da_ref_slope)
        minx, miny, maxx, maxy = template_da.rio.bounds()
        ldec_small = ldec.rio.clip_box(minx, miny, maxx, maxy)
        ldec_small = ldec_small.rio.reproject_match(template_da, resampling=Resampling.nearest)

        # mask PSRs
        template_da = xr.where(mask > 0, template_da, np.nan)
        # mask LDEC==0
        template_da = xr.where(ldec_small > 0, template_da, np.nan)

        # fig, axes = plt.subplots(1, 3)
        # template_da.plot(robust=True, ax=axes[0])
        # template_da1.plot(robust=True, ax=axes[1])
        # (template_da1-template_da).plot(robust=True, ax=axes[2])
        # plt.show()

        nx_npy = np.load(nx_path)
        nx = template_da.copy()
        nx.data = nx_npy

        ny_npy = np.load(ny_path)
        ny = template_da.copy()
        ny.data = ny_npy

        nz_npy = np.load(nz_path)
        nz = template_da.copy()
        nz.data = nz_npy

        bound = 5
        nx = nx[bound:-bound, bound:-bound]
        ny = ny[bound:-bound, bound:-bound]
        nz = nz[bound:-bound, bound:-bound]
        mask_ = mask[bound:-bound, bound:-bound]
        ldec_small_ = ldec_small[bound:-bound, bound:-bound]

        # Compute the mean of each normal component in the moving window
        mean_nx = uniform_filter(nx, size=baseline, mode='nearest')
        mean_ny = uniform_filter(ny, size=baseline, mode='nearest')
        mean_nz = uniform_filter(nz, size=baseline, mode='nearest') # .fillna(0)

        # Vector magnitude of the mean normals
        mag_mean = np.sqrt(mean_nx**2 + mean_ny**2 + mean_nz**2)

        # VRM = 1 - magnitude of the mean normal vector
        vrm = 1.0 - mag_mean

        # Save VRM result
        vrm_da = nx.copy()
        vrm_da.data = vrm.astype("float32")
        vrm_da = xr.where(mask_ > 0, vrm_da, np.nan)
        # vrm_da.plot(robust=True)
        # plt.show()
        vrm_da.rio.to_raster(vrm_path)

        # print(f"VRM raster written to {vrm_path}")

        # 2) Slope at this baseline (degrees)
        #    slope = arccos( mean_nz / ||mean_n|| )
        #    but since ||mean|| ≤ 1, mag_mean = ||mean||, so slope = arccos(mean_nz)
        slope_rad = np.arccos(np.clip(mean_nz, -1, 1))
        slope_deg = np.degrees(slope_rad)
        slope_da = nx.copy()
        slope_da.data = slope_deg.astype('float32')
        slope_da = xr.where(mask_ > 0, slope_da, np.nan)
        slope_da.rio.to_raster(slope_path)

        # 3) Aspect at this baseline (degrees clockwise from North)
        #    atan2(mean_nx, mean_ny) gives 0° at north, increasing toward east
        aspect_rad = np.arctan2(mean_nx, mean_ny)
        aspect_deg = (np.degrees(aspect_rad) + 360) % 360

        # mask out nearly‐flat areas if you like (e.g. slope < 0.1°)
        aspect_deg[slope_deg < 0.1] = np.nan

        aspect_da = nx.copy()
        aspect_da.data = aspect_deg.astype('float32')
        aspect_da = xr.where(mask_ > 0, aspect_da, np.nan)
        aspect_da.rio.to_raster(aspect_path)

        print(f"Saved VRM, slope, aspect for baseline={baseline*resx}, DEM idx={idx}")
