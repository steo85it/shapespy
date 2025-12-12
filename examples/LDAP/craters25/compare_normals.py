import os

import numpy as np
from matplotlib import pyplot as plt
import xarray as xr
import pandas as pd
from rasterio._io import Resampling

from asp.functions import gdal_translate, image_align
from tools.align_normals.coordinates_operations import apply_transformation_to_da
from tools.normals import calculate_padded_normals, reassign_normals_with_coords, plot_normals_and_uncertainties
from tools.align_normals.align_with_normals_helpers import aspdir
from tools.general_util import clip_and_resample_with_jit_cubic

tdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/LDAP/craters25/"
base_dem_path = os.path.join(tdir, 'site_8', 'asp', 'sfs1_l', f"run-DEM-final.tif")
# base_dem_path = "/home/emazaric/nobackup/SFS/CR24/cr24-sfs-dem.tif"
# base_dem_path = "/explore/nobackup/people/tmckenna/sfs_helper/examples/HLS/A3BA/proc/tile_0/sfs1_sel0_0.02_0.001/run-DEM-final.tif"
pdir_out = os.path.join(tdir, 'site_8')
reference_box_path = os.path.join(pdir_out, "A3BA_000_crop.tif")
img_output_dir = os.path.join(pdir_out, 'sfs_asp_l')
sfs_dir = os.path.join(pdir_out, 'lima_ba_1', 'iteration_0', 'test_2')
os.makedirs(img_output_dir, exist_ok=True)

targetmpp = 1
prioridem_path = base_dem_path

# read a priori DEM
dem = xr.open_dataarray(prioridem_path).squeeze()

# cut to target region
reference_box = xr.open_dataarray(reference_box_path).squeeze()
dem, _ = clip_and_resample_with_jit_cubic(dem, reference_box)
print("- Input cropped to reference.")

# os.makedirs(pdir_out, exist_ok=True)
Nx_path, Ny_path, Nz_path = calculate_padded_normals(dem, pdir_out)

Nx = np.load(Nx_path)
Ny = np.load(Ny_path)
Nz = np.load(Nz_path)

Nx = reassign_normals_with_coords(Nx, dem, Nx_name='Nx')
Ny = reassign_normals_with_coords(Ny, dem, Nx_name='Ny')
Nz = reassign_normals_with_coords(Nz, dem, Nx_name='Nz')

# os.makedirs(output_dir, exist_ok=True)
Nx.rio.to_raster(os.path.join(img_output_dir, "Nx.tif"), compress='DEFLATE')
Ny.rio.to_raster(os.path.join(img_output_dir, "Ny.tif"), compress='DEFLATE')
Nz.rio.to_raster(os.path.join(img_output_dir, "Nz.tif"), compress='DEFLATE')
print("- Computed and loaded reference normals from reference DEM.")
exit()
# plot_normals_and_uncertainties(Nx, Ny, Nz)


# align sfs normals to DTM normals

# Nx_sfs = xr.open_dataarray(os.path.join(sfs_dir, 'Nx.tif')).squeeze()
# Ny_sfs = xr.open_dataarray(os.path.join(sfs_dir, 'Ny.tif')).squeeze()
# Nz_sfs = xr.open_dataarray(os.path.join(sfs_dir, 'Nz.tif')).squeeze()
Nx_sfs = xr.open_dataarray(os.path.join(sfs_dir, f'Nx.tif')).squeeze()
Ny_sfs = xr.open_dataarray(os.path.join(sfs_dir, f'Ny.tif')).squeeze()
Nz_sfs = xr.open_dataarray(os.path.join(sfs_dir, f'Nz.tif')).squeeze()
# Nx_sfs, _ = clip_and_resample_with_jit_cubic(Nx_sfs, target=dem)
# Ny_sfs, _ = clip_and_resample_with_jit_cubic(Ny_sfs, target=dem)
# Nz_sfs, _ = clip_and_resample_with_jit_cubic(Nz_sfs, target=dem)
print("- New normals loaded from file.")
# Nz.plot(robust=True)
# plt.show()
#
#
# Nz_sfs.plot(robust=True)
# plt.show()
# exit()

Nx_sfs = Nx_sfs.rio.reproject_match(Nx, resampling=Resampling.cubic_spline)
Ny_sfs = Ny_sfs.rio.reproject_match(Ny, resampling=Resampling.cubic_spline)
Nz_sfs = Nz_sfs.rio.reproject_match(Nz, resampling=Resampling.cubic_spline)
print("- New normals reprojected and interpolated.")

(Nx_sfs-Nx).rio.to_raster(os.path.join(sfs_dir, "Nx_diff.tif"), compress='DEFLATE')
(Ny_sfs-Ny).rio.to_raster(os.path.join(sfs_dir, "Ny_diff.tif"), compress='DEFLATE')
(Nz_sfs-Nz).rio.to_raster(os.path.join(sfs_dir, "Nz_diff.tif"), compress='DEFLATE')
print("- Computed and loaded reference normals from reference DEM.")

plot_normals_and_uncertainties(#Nx_sfs, Ny_sfs, Nz_sfs,
                               Nx_sfs - Nx, Ny_sfs - Ny, Nz_sfs - Nz,
                               Nx, Ny, Nz)