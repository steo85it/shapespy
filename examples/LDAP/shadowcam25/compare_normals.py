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

tdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/LDAP/shadowcam25/"
base_dem_path = os.path.join(tdir, 'aux', f"SHADOWCAM_AMUNDSEN_N_WALL1.tif")
targetmpp = 2
prioridem_path = os.path.join(tdir, 'dtm', "dtm_shadowcam.tif")
bbox = [197500, 198500, -3500, -2500]

selection_df_path = os.path.join(tdir, 'aux', f"sollon.csv")
selection_df = pd.read_csv(selection_df_path, sep='\s+')
input_imgs = [x.strip() for x in selection_df.img_name.values]
print(input_imgs)

# prepare cropped and interpolated DEM
if not os.path.exists(prioridem_path):
    # crop LDEM and images to box
    dem = xr.open_dataarray(base_dem_path, mask_and_scale=False).squeeze()
    dem = dem.rio.clip_box(
        minx=bbox[0],
        miny=bbox[2],
        maxx=bbox[1],
        maxy=bbox[3],
    )
    # dem *= 1e3
    # dem.rio.set_attrs({'scale_factor': 1}, inplace=True)
    # dem_crop_path = f"{tdir}dtm_clipped.tif"
    #
    # dem.rio.to_raster(dem_crop_path)
    # gdal_translate(tdir, filin=dem_crop_path,
    #                filout=prioridem_path,
    #                tr=f"{targetmpp} {targetmpp}", r='cubicspline')
    # dem = xr.open_dataarray(prioridem_path).squeeze()
    # print(dem.rio.transform())
    dem.plot(robust=True)
    plt.show()

    os.makedirs(os.path.dirname(prioridem_path), exist_ok=True)
    dem.rio.to_raster(prioridem_path)
else:
    dem = xr.open_dataarray(prioridem_path).squeeze()

pdir_out = os.path.join(tdir, 'dtm')
os.makedirs(pdir_out, exist_ok=True)
Nx_path, Ny_path, Nz_path = calculate_padded_normals(dem, pdir_out)

Nx = np.load(Nx_path)
Ny = np.load(Ny_path)
Nz = np.load(Nz_path)

Nx = reassign_normals_with_coords(Nx, dem, Nx_name='Nx')
Ny = reassign_normals_with_coords(Ny, dem, Nx_name='Ny')
Nz = reassign_normals_with_coords(Nz, dem, Nx_name='Nz')

# os.makedirs(output_dir, exist_ok=True)
Nx.rio.to_raster(os.path.join(pdir_out, "Nx.tif"), compress='LZW')
Ny.rio.to_raster(os.path.join(pdir_out, "Ny.tif"), compress='LZW')
Nz.rio.to_raster(os.path.join(pdir_out, "Nz.tif"), compress='LZW')

plot_normals_and_uncertainties(Nx, Ny, Nz)

sfs_dir = os.path.join(tdir, 'lima_ba_1', 'iteration_0', 'test_9')

# align sfs normals to DTM normals
img_output_dir = os.path.join(pdir_out, 'sfs')
os.makedirs(img_output_dir, exist_ok=True)
for normal_map in ['Nx.tif','Ny.tif','Nz.tif']:

    ref_aligned_path = os.path.join(pdir_out, normal_map)
    img_clipped_path = os.path.join(sfs_dir, normal_map)

    N_sfs = xr.open_dataarray(img_clipped_path)
    N_sfs = N_sfs.rio.reproject_match(dem, resampling=Resampling.cubic_spline)
    img_resampled_path = os.path.join(img_output_dir, 'tmp', normal_map)
    os.makedirs(os.path.dirname(img_resampled_path), exist_ok=True)
    N_sfs.rio.to_raster(img_resampled_path, compress='LZW')

    img = normal_map.split('.tif')[0]
    img_aligned_path = os.path.join(img_output_dir, f'{img}_sfs_aligned.tif')

    image_align(img_output_dir,
                images=[ref_aligned_path, img_resampled_path],
                output_prefix=os.path.join(img_output_dir, f"run-{img}"),
                inlier_threshold=50,
                alignment_transform="translation",
                o=os.path.join(img_output_dir, f"run-{img}-align-intensities.tif"),
                stdout=os.path.join(img_output_dir, f"log-{img}-ia.txt")
                )

    transform_path = os.path.join(img_output_dir, f"run-{img}-transform.txt")
    if not os.path.exists(transform_path):
        print(f"- Failed on {img}. Apply custom.")
        pixel_transformation = np.array([[1, 0, 8],[0, 1, 4],[0, 0, 1]])
    else:
        df = pd.read_csv(transform_path, header=None, index_col=None)
        df = df[0].str.split('\s+', expand=True)
        pixel_transformation = df.astype('float').values
    print(pixel_transformation)

    # not_aligned_img = xr.open_dataarray(img_clipped_path).squeeze()
    aligned_img = apply_transformation_to_da(N_sfs, pixel_transformation)
    aligned_img.rio.to_raster(img_aligned_path)

# Nx_sfs = xr.open_dataarray(os.path.join(sfs_dir, 'Nx.tif')).squeeze()
# Ny_sfs = xr.open_dataarray(os.path.join(sfs_dir, 'Ny.tif')).squeeze()
# Nz_sfs = xr.open_dataarray(os.path.join(sfs_dir, 'Nz.tif')).squeeze()
Nx_sfs = xr.open_dataarray(os.path.join(img_output_dir, f'Nx_sfs_aligned.tif')).squeeze()
Ny_sfs = xr.open_dataarray(os.path.join(img_output_dir, f'Ny_sfs_aligned.tif')).squeeze()
Nz_sfs = xr.open_dataarray(os.path.join(img_output_dir, f'Nz_sfs_aligned.tif')).squeeze()
# Nx_sfs, _ = clip_and_resample_with_jit_cubic(Nx_sfs, target=dem)
# Ny_sfs, _ = clip_and_resample_with_jit_cubic(Ny_sfs, target=dem)
# Nz_sfs, _ = clip_and_resample_with_jit_cubic(Nz_sfs, target=dem)
#
# Nx_sfs.plot(robust=True)
# plt.show()
# exit()

# Nx_sfs = Nx_sfs.rio.reproject_match(dem, resampling=Resampling.cubic_spline)
# Ny_sfs = Ny_sfs.rio.reproject_match(dem, resampling=Resampling.cubic_spline)
# Nz_sfs = Nz_sfs.rio.reproject_match(dem, resampling=Resampling.cubic_spline)

plot_normals_and_uncertainties(Nx_sfs, Ny_sfs, Nz_sfs,
                               Nx_sfs-Nx, Ny_sfs-Ny, Nz_sfs-Nz)