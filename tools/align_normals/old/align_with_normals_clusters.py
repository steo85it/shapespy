import glob
import os

import affine
import numpy as np
import pandas as pd
import xarray as xr
from rasterio.enums import Resampling
from tqdm import tqdm

from asp.functions import dem_mosaic, set_asp, image_align
from sfs.processing.sfs_pipeline_tools import rms_robust, mad
from tools.align_normals.coordinates_operations import apply_transformation_to_match_residuals
from tools.calculate_normals_from_images import calculate_normals_main
from tools.general_util import replace_with_symlink
from tools.photometry.helpers import simulate_hillshade
from tools.io_utils import load_dem_geotiff
from tools.general_util import reassign_normals_with_coords

aspdir = "/explore/nobackup/people/sberton2/.local/opt/StereoPipeline-3.4.0-2024-06-19-x86_64-Linux/"
set_asp(aspdir)

pdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_0/"
# pdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Mercury/MSP/proc/tile_0/"
clusters = pd.read_csv(f"{pdir}unique_images_clusters_below_0.5m.csv", header=None)
base_dem_path = os.path.join(pdir, "ldem_0.tif")
reference_grid = load_dem_geotiff(base_dem_path)
selection_df_path = os.path.join(pdir, "filtered_selection_A3CLS_0.csv")
selection_df = pd.read_csv(selection_df_path)
print(clusters)

output_dir = f"{pdir}lima_cluster/"
os.makedirs(output_dir, exist_ok=True)

sun_elev = 8
sun_azi = np.arange(0, 360, 60)

for idx_cluster, imgs_cluster in clusters.iterrows():

    imgs_cluster = [x for x in imgs_cluster if x not in [np.nan, 'nan', 'NaN']]

    if len(imgs_cluster) > 3:
        print(imgs_cluster)
    else:
        print(f"- cluster {idx_cluster} contains 3 or less images. Skip.")
        continue

    cluster_dir = f"{output_dir}cluster_{idx_cluster}/"
    os.makedirs(cluster_dir, exist_ok=True)

    if os.path.exists(f"{cluster_dir}max_lit_{idx_cluster}_hs.tif"):
        print(f"- {cluster_dir}max_lit_{idx_cluster}_hs.tif already exists. Skip.")
        continue

    for img in imgs_cluster:
        replace_with_symlink(target_file=cluster_dir+f"{img}_map.tif",
                             source_file=f"{pdir}prj/ba_iter0/{img}_map.tif")

    if not os.path.exists(f"{cluster_dir}Nx.tif"):

        # Align and refine normals
        Nx_est, Ny_est, Nz_est, Nx_sigma, Ny_sigma, Nz_sigma, metrics = calculate_normals_main(
            pdir=cluster_dir,
            extraction_images=imgs_cluster,
            reference_grid=reference_grid,
            csv_path=selection_df_path,
            tol=1e-4,
            lambda_prior=1.,
            max_iter=1
        )

        # Reassign coordinates to normals
        Nx_est, Ny_est, Nz_est = reassign_normals_with_coords(Nx_est, Ny_est, Nz_est, reference_grid)

        Nx_est = Nx_est.rio.reproject_match(reference_grid, resampling=Resampling.cubic_spline)
        Ny_est = Ny_est.rio.reproject_match(reference_grid, resampling=Resampling.cubic_spline)
        Nz_est = Nz_est.rio.reproject_match(reference_grid, resampling=Resampling.cubic_spline)

        # Save normals
        Nx_est.rio.to_raster(f"{cluster_dir}Nx.tif")
        Ny_est.rio.to_raster(f"{cluster_dir}Ny.tif")
        Nz_est.rio.to_raster(f"{cluster_dir}Nz.tif")
        # Save normals' uncertainties
        Nx_sigma.rio.to_raster(f"{cluster_dir}Nx_sigma.tif")
        Ny_sigma.rio.to_raster(f"{cluster_dir}Ny_sigma.tif")
        Nz_sigma.rio.to_raster(f"{cluster_dir}Nz_sigma.tif")
    else:
        print("- Reading existing normals.")
        Nx_est = xr.open_dataarray(f"{cluster_dir}Nx.tif").squeeze()
        Ny_est = xr.open_dataarray(f"{cluster_dir}Ny.tif").squeeze()
        Nz_est = xr.open_dataarray(f"{cluster_dir}Nz.tif").squeeze()

    hs_list = []
    for sun_azimuth in tqdm(sun_azi):

        hillshade_out = f"{cluster_dir}sim_{sun_elev}_{sun_azimuth}_hs.tif"
        hs_list.append(hillshade_out)
        if os.path.exists(hillshade_out):
            continue

        print(f"- Simulating img with elev/azi={round(sun_elev,2)}/{round(sun_azimuth,2)} deg.")
        hillshade_est = simulate_hillshade(Nx_est, Ny_est, Nz_est, sun_azimuth, sun_elev)

        # hillshade_est.plot(robust=True)
        # plt.show()
        hillshade_est.rio.to_raster(hillshade_out)

    # generate mosaic of meas
    dem_mosaic(imgs=hs_list,
               dirnam=pdir, tr=1,
               max=None, output_prefix=f"{cluster_dir}max_lit_{idx_cluster}_hs.tif",
               tif_compress='Deflate')

max_lits_to_align = glob.glob(f"{output_dir}cluster_*/max_lit_*_hs.tif")
ref_max_lit = xr.open_dataarray(max_lits_to_align[0]).squeeze()
for idx, max_lit in enumerate(max_lits_to_align[1:]):

    filnam = os.path.basename(max_lit).split('.tif')[0]
    print(filnam)

    if not os.path.exists(f"{output_dir}/run-{idx}-transform.txt"):
        # align mosaics
        image_align(pdir, images=[max_lits_to_align[0], max_lit], output_prefix=f"{output_dir}/run",
                    inlier_threshold=100,
                    ip_per_image=100000,
                    alignment_transform="translation",  # "rigid", #
                    o=f"{output_dir}/run-align-intensity.tif",
                    stdout=f"{output_dir}/log_ia.txt")
        os.rename(f"{output_dir}/run-transform.txt", f"{output_dir}/run-{filnam}-transform.txt")


    df = pd.read_csv(f"{output_dir}/run-{filnam}-transform.txt", header=None, index_col=None)
    df = df[0].str.split('\s+', expand=True)
    pixel_transformation = df.astype('float').values
    print(pixel_transformation)

    # Convert binary match file to ASCII format using parse_match_file.py
    original_affine = ref_max_lit.rio.transform()
    stereo_affine = affine.Affine(*original_affine[:6])
    match_file_binary = f"{output_dir}run-max_lit_0_hs__{filnam}-clean.match"

    # Align and calculate residuals
    try:
        residuals_pre, residuals_post = apply_transformation_to_match_residuals(match_file_binary,
                                                                                pixel_transformation,
                                                                                stereo_affine,
                                                                                aspdir)
    except:
        print(f"- Compute matches residuals failed for {filnam}. Skip.")
        continue

    # aligned_img = apply_transformation_to_da(not_aligned_img, pixel_transformation)
    # aligned_img = aligned_img.rio.reproject_match(not_aligned_img, resampling=Resampling.cubic_spline)
    # aligned_img.rio.to_raster(prj_img_path)

    residuals = [
        rms_robust(residuals_pre,95),
        mad(residuals_pre),
        np.nanpercentile(residuals_pre, 85),
        rms_robust(residuals_post,95),
        mad(residuals_post),
        np.nanpercentile(residuals_post, 85),
        len(residuals_post),
        filnam
    ]
    print(residuals)

exit()