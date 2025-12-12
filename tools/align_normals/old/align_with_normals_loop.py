import glob
import os
import shutil
from functools import partial
from pathlib import Path

import affine

import numpy as np
import pandas as pd
import xarray as xr
from rasterio.enums import Resampling
from tqdm import tqdm

from asp.functions import image_align, set_asp, dem_mosaic
from sfs.processing.sfs_pipeline_tools import rms_robust, mad
from tools.align_normals.coordinates_operations import apply_transformation_to_da, apply_transformation_to_match_residuals
from tools.calculate_normals_from_images import calculate_normals_main
from tools.photometry.helpers import simulate_hillshade
from tools.io_utils import load_dem_geotiff
from tools.normals import compute_cartesian_normals
from tools.general_util import reassign_normals_with_coords
from tools.sun_angles import calculate_sun_angles
from p_tqdm import p_umap

aspdir = "/explore/nobackup/people/sberton2/.local/opt/StereoPipeline-3.4.0-2024-06-19-x86_64-Linux/"
isisdir = "/home/sberton2/nobackup/.conda/envs/isis72/"
isisdata = "/home/sberton2/nobackup/isis-data/"

lunar_cartesian_crs = "+proj=geocent +a=1737400 +b=1737400 +units=m +no_defs"
crs_stereo_meters = "+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=m +a=1737.4e3 +b=1737.4e3 +no_defs"

def refine_normals_to_convergence(
    pdir,
    max_iter=5,
    restart_iter=0,
    lambda_prior=1.,
    lambda_norm=1.e-3,
    tol=1e-4,
    albedo=1.0,
    save_metrics=True,
):
    """
    Iteratively refine surface normals (Nx, Ny, Nz) using LSQR, align images, and evaluate residuals.

    Parameters:
    - pdir: Base directory for input and output data.
    - max_iter: Maximum number of iterations to refine normals.
    - restart_iter: Iteration to restart from.
    - lambda_prior: Regularization weight for prior constraints.
    - tol: Convergence tolerance for LSQR.
    - albedo: Fixed albedo for hillshade simulation.
    - save_metrics: Whether to save match residuals and align metrics.

    Returns:
    - None
    """

    # Paths
    base_dem_path = os.path.join(pdir, "ldem_0.tif")
    reference_grid = load_dem_geotiff(base_dem_path)
    selection_df_path = os.path.join(pdir, "filtered_selection_CH3v2_0.csv")

    # Iterate through refinements
    done_imgs = []
    for iter in range(restart_iter, max_iter):
        print(f"Starting iteration {iter}...")

        input_dir = f"{pdir}lima_align/iter_{iter-1}/" if iter > 0 else f"{pdir}prj/ba_iter0/"
        output_dir = f"{pdir}lima_align/iter_{iter}/"
        done_dir = f"{pdir}lima_align/done/"
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        Path(done_dir).mkdir(parents=True, exist_ok=True)

        if restart_iter > 0:
            aligned = glob.glob(f"{pdir}lima_align/done/*_map.tif")
            done_imgs.extend([os.path.basename(x).split('_map.tif')[0] for x in aligned])

        # Symlink or copy the base DEM
        local_copy_dem = f"{output_dir}ldem_0.tif"
        if iter == 0:
            if os.path.exists(local_copy_dem):
                os.remove(local_copy_dem)
            os.symlink(base_dem_path, local_copy_dem)
        else:
            shutil.copyfile(f"{input_dir}ldem_0.tif", local_copy_dem)

        # Load prior normals
        if iter == 0:
            Nx_prior, Ny_prior, Nz_prior = compute_cartesian_normals(reference_grid)
        else:
            Nx_prior = xr.open_dataarray(f"{input_dir}Nx.tif").squeeze()
            Ny_prior = xr.open_dataarray(f"{input_dir}Ny.tif").squeeze()
            Nz_prior = xr.open_dataarray(f"{input_dir}Nz.tif").squeeze()

        # Filter images for alignment
        if iter > 0:
            df = pd.read_csv(f"{input_dir}match_res_mad.csv")
            df_best = df.loc[(df.mad_post >= 0.) & (df.mad_post <= 0.5) &
                        (df.rms_post >= 0.) & (df.rms_post <= 1.5)]
            extraction_images = [
                img
                for img in df_best.iloc[:, 0].values
                if os.path.exists(f"{input_dir}{img}_map.tif")
            ]
            df_notbad = df.loc[(df.mad_post >= 0.) & (df.mad_post <= 1.) &
                        (df.rms_post >= 0.) & (df.rms_post <= 2.)]
            additional_images = [
                img
                for img in df_notbad.iloc[:, 0].values
                if os.path.exists(f"{input_dir}{img}_map.tif")
                if img not in extraction_images
            ]
        else:
            extraction_images = [
                "M165647365RE", "M180936077RE",
                "M1312876876RE", "M1371614436LE", "M1371614436RE",
                "M1118637352RE", "M1299815827RE", "M1299815827LE", "M155015381RE"
            ]
            additional_images = []

        validation_images = []  # Define any validation images if required

        # add images
        done_imgs.extend(extraction_images)
        done_imgs = [x for x in np.unique(done_imgs)]
        print(f"- Using {len(extraction_images)} new images to get normals"
              f"(total = {np.unique(done_imgs)}).")

        # copy new images to done imgs (with transform)
        for img in extraction_images:
            local_copy_meas = f"{done_dir}{img}_map.tif"
            if (os.path.exists(local_copy_meas)) or (os.path.islink(local_copy_meas)):
                os.remove(local_copy_meas)
            os.symlink(f"{input_dir}{img}_map.tif", local_copy_meas)

            local_copy_meas = f"{done_dir}{img}_orig.tif"
            if (os.path.exists(local_copy_meas)) or (os.path.islink(local_copy_meas)):
                os.remove(local_copy_meas)
            os.symlink(f"{input_dir}{img}_orig.tif", local_copy_meas)

            if iter > 0:

                local_copy_meas = f"{done_dir}{img}_hs.tif"
                if (os.path.exists(local_copy_meas)) or (os.path.islink(local_copy_meas)):
                    os.remove(local_copy_meas)
                os.symlink(f"{input_dir}{img}_hs.tif", local_copy_meas)

                shutil.copy(f"{input_dir}run-{img}-transform.txt",
                            f"{done_dir}run-{img}-transform.txt")

        for img in np.unique(done_imgs):
            local_copy_meas = f"{output_dir}{img}_map.tif"
            if (os.path.exists(local_copy_meas)) or (os.path.islink(local_copy_meas)):
                os.remove(local_copy_meas)
            os.symlink(f"{done_dir}{img}_map.tif", local_copy_meas)

        if os.path.exists(f"{output_dir}Nx.tif"):
            print("- Reading existing normals.")
            Nx = xr.open_dataarray(f"{output_dir}Nx.tif")
            Ny = xr.open_dataarray(f"{output_dir}Ny.tif")
            Nz = xr.open_dataarray(f"{output_dir}Nz.tif")
        else:
            # Align and refine normals
            Nx, Ny, Nz, Nx_sigma, Ny_sigma, Nz_sigma, metrics = calculate_normals_main(
                output_dir,
                np.unique(done_imgs+additional_images),
                validation_images,
                Nx_prior, Ny_prior, Nz_prior,
                reference_grid,
                csv_path=selection_df_path,
                max_iter=100,
                lambda_prior=lambda_prior,
                lambda_norm=lambda_norm,
                albedo=albedo,
                tol=tol,
                iteration=iter
            )

            # Save normals
            Nx.rio.to_raster(f"{output_dir}Nx.tif")
            Ny.rio.to_raster(f"{output_dir}Ny.tif")
            Nz.rio.to_raster(f"{output_dir}Nz.tif")
            # Save normals' uncertainties
            Nx_sigma.rio.to_raster(f"{output_dir}Nx_sigma.tif")
            Ny_sigma.rio.to_raster(f"{output_dir}Ny_sigma.tif")
            Nz_sigma.rio.to_raster(f"{output_dir}Nz_sigma.tif")

            print("Nx_sigma", np.sum(~np.isnan(Nx_sigma))/(Nx_sigma.data.size), np.nanpercentile(Nx_sigma, 75), np.nanpercentile(Nx_sigma, 85),
                  np.nanpercentile(Nx_sigma, 95))
            print("Ny_sigma", np.sum(~np.isnan(Ny_sigma))/(Ny_sigma.data.size), np.nanpercentile(Ny_sigma, 75), np.nanpercentile(Ny_sigma, 85),
                  np.nanpercentile(Ny_sigma, 95))
            print("Nz_sigma", np.sum(~np.isnan(Nz_sigma))/(Nz_sigma.data.size), np.nanpercentile(Nz_sigma, 75), np.nanpercentile(Nz_sigma, 85),
                  np.nanpercentile(Nz_sigma, 95))

        # remove local copies of aligned input images
        for img in np.unique(done_imgs):
            local_copy_meas = f"{output_dir}{img}_map.tif"
            if os.path.exists(local_copy_meas):
                os.remove(local_copy_meas)

        # Align images and evaluate residuals
        residuals = {}
        selection_df = pd.read_csv(selection_df_path)
        not_aligned_imgs = [x for x in selection_df.img_name.values if x not in done_imgs]
        if len(not_aligned_imgs) == 0:
            print("- Done aligning all images. Now what?")
        else:
            print(f"- {len(done_imgs)} images aligned, {len(not_aligned_imgs)} left.")

        image_info_list = []
        for img in tqdm(not_aligned_imgs, desc=f"Aligning images for iter {iter}"):
            image_info_list.append(selection_df[selection_df['img_name'] == img])

            local_copy_meas = f"{output_dir}{img}_orig.tif"
            if (os.path.isfile(local_copy_meas)) or (os.path.islink(local_copy_meas)):
                os.remove(local_copy_meas)
            os.symlink(f"{pdir}prj/ba_iter0/{img}_map.tif", local_copy_meas)

            # residuals[img] = align_and_evaluate_image(
            #     image_info, output_dir, Nx, Ny, Nz, reference_grid
            # )
        residuals = p_umap(partial(align_and_evaluate_image,output_dir=output_dir,
                                 Nx=Nx, Ny=Ny, Nz=Nz, reference_grid=reference_grid),
                         image_info_list,
                         total=len(image_info_list),
                         desc=f"Aligning images for iter {iter}",
                         num_cpus=8)
        residuals = [x for x in residuals if x is not None]

        # Save residuals and metrics
        if save_metrics:
            residuals_df = pd.DataFrame(residuals)
            residuals_df = residuals_df.dropna(how='all')
            residuals_df.columns = ["rms_pre", "mad_pre", "85p_pre", "rms_post", "mad_post", "85p_post", "nb_matches", "image_id"]
            residuals_df = residuals_df.set_index("image_id")
            pd.set_option('display.max_columns', None)
            print(residuals_df)
            residuals_df.to_csv(f"{output_dir}match_res_mad.csv")

            # generate_mosaics(residuals_df, output_dir, pdir)

        print(f"Iteration {iter} complete. Results saved to {output_dir}.\n")


def align_and_evaluate_image(image_info, output_dir, Nx, Ny, Nz, reference_grid):
    """
    Align a single image and evaluate match residuals.

    Parameters:
    - image_info: Image info.
    - input_dir: Directory of input images.
    - output_dir: Directory to save aligned images.
    - Nx, Ny, Nz: Current normals.
    - reference_grid: Reference DEM grid for alignment.
    - tol: Tolerance for alignment.

    Returns:
    - residuals: List of residual metrics [rms_pre, mad_pre, rms_post, mad_post, nb_matches].
    """

    image_id = image_info.img_name.values[0]
    dem_path = os.path.join(pdir, "ldem_0.tif")

    # Simulate hillshade for alignment
    sun_elevation, sun_azimuth = calculate_sun_angles(image_info.iloc[0])
    # hillshade_est = simulate_hillshade(Nx, Ny, Nz, sun_azimuth, sun_elevation)
    # hillshade_est = hillshade_est.rio.reproject_match(reference_grid, resampling=Resampling.cubic_spline)

    # Load actual hillshade for comparison (real image hillshade in this case)
    image_path = os.path.join(output_dir, f"{image_id}_orig.tif")
    if not os.path.exists(image_path):
        print(f"Image {image_id}_orig.tif not found. Skipping...")
        return

    orig_image_path = f"{output_dir}{image_id}_orig.tif"
    if not os.path.exists(orig_image_path):
        print(f"Image {orig_image_path} not found. Skipping...")
        return
    # define paths and only proceed if mapproj doesn't exist
    prj_img_path = f"{output_dir}{image_id}_map.tif"

    comp = f"{output_dir}{image_id}_hs.tif"
    meas = orig_image_path
    meas_aligned = prj_img_path

    if (not os.path.exists(prj_img_path) or
            not os.path.exists(f"{output_dir}run-{image_id}_hs__{image_id}_orig-clean.match")):

        # Open and reproject hillshade_true to align with the DEM grid
        not_aligned_img = xr.open_dataarray(image_path).squeeze()
        # not_aligned_img = not_aligned_img.where(not_aligned_img > 0.0001, np.nan)
        not_aligned_img = not_aligned_img.rio.reproject_match(reference_grid, resampling=Resampling.cubic_spline)

        # Generate hillshade based on the estimated normals
        hillshade_est = simulate_hillshade(Nx, Ny, Nz, sun_azimuth, sun_elevation)
        # hillshade_est = hillshade_est.where(hillshade_est > 0.0001, np.nan)
        hillshade_est = hillshade_est.rio.reproject_match(not_aligned_img, resampling=Resampling.cubic_spline)
        # hillshade_est.rio.to_raster(f"{lima_align_dir}{image_id}_hs.tif")

        # cross match footprints
        not_aligned_img = not_aligned_img.rio.reproject_match(hillshade_est, resampling=Resampling.cubic_spline)

        # Calculate offset (e.g., ratio) between actual brightness and simulated hillshade
        actual_brightness = not_aligned_img.data
        actual_brightness = np.where(actual_brightness > 0., actual_brightness, np.nan)
        robust_min = np.nanpercentile(actual_brightness, 2)
        robust_max = np.nanpercentile(actual_brightness, 98)
        clean_brightness = np.where((actual_brightness >= robust_min) &
                                    (actual_brightness <= robust_max),
                                    actual_brightness, np.nan)
        simulated_brightness = hillshade_est.data
        simulated_brightness = np.where(simulated_brightness > 0., simulated_brightness, np.nan)
        robust_min = np.nanpercentile(simulated_brightness, 2)
        robust_max = np.nanpercentile(simulated_brightness, 98)
        clean_simulated = np.where((simulated_brightness >= robust_min) &
                                   (simulated_brightness <= robust_max),
                                   simulated_brightness, np.nan)
        brightness_ratio = np.nanmedian(clean_brightness / clean_simulated)
        hillshade_est = hillshade_est * brightness_ratio  # Apply offset normalization
        print(f"- {image_id}: {brightness_ratio}, "
              f"img_brightness: {np.nanmedian(clean_brightness)}+-{np.nanstd(clean_brightness)}, "
              f"hs_brightness: {np.nanmedian(clean_simulated)}+-{np.nanstd(clean_simulated)}")

        if not brightness_ratio > 0.:
            print(f"- Issue with {image_id}: brightness ratio is {brightness_ratio}. Skip.")
            return

        # save images with reduced outliers
        not_aligned_img.rio.to_raster(orig_image_path)
        hillshade_est.rio.to_raster(comp)

        print(f"Aligning {meas} to {comp} .")
        image_align(pdir, images=[comp, meas], output_prefix=f"{output_dir}/run",
                    inlier_threshold=100,
                    ip_per_image=1000000,
                    alignment_transform="translation",  # "rigid", #
                    ecef_transform_type="translation",  # "rigid", #
                    dem1=dem_path,
                    dem2=dem_path,
                    o=f"{output_dir}/run-align-intensity.tif",
                    stdout=f"{output_dir}/log_ia_{image_id}.txt")

        try:
            os.rename(f"{output_dir}/run-transform.txt", f"{output_dir}/run-{image_id}-transform.txt")
            os.rename(f"{output_dir}/run-ecef-transform.txt", f"{output_dir}/run-{image_id}-ecef-transform.txt")
        except:
            f"{output_dir}/run-(ecef-)transform.txt not found. Skip."
            return
    else:
        print(f"- {image_id} already aligned.")
        not_aligned_img = xr.open_dataarray(meas)

    try:
        df = pd.read_csv(f"{output_dir}/run-{image_id}-transform.txt", header=None, index_col=None)
    except:
        f"{output_dir}/run-{image_id}-transform.txt not found. Skip."
        return

    df = df[0].str.split('\s+', expand=True)
    pixel_transformation = df.astype('float').values
    # print(pixel_transformation)

    # Convert binary match file to ASCII format using parse_match_file.py
    original_affine = not_aligned_img.rio.transform()
    stereo_affine = affine.Affine(*original_affine[:6])
    match_file_binary = f"{output_dir}run-{image_id}_hs__{image_id}_orig-clean.match"

    # Align and calculate residuals
    try:
        residuals_pre, residuals_post = apply_transformation_to_match_residuals(match_file_binary,
                                                                                pixel_transformation,
                                                                                stereo_affine,
                                                                                aspdir)
    except:
        print(f"- Compute matches residuals failed for {image_id}. Skip.")
        return

    aligned_img = apply_transformation_to_da(not_aligned_img, pixel_transformation)
    aligned_img = aligned_img.rio.reproject_match(not_aligned_img, resampling=Resampling.cubic_spline)
    aligned_img.rio.to_raster(prj_img_path)

    residuals = [
        rms_robust(residuals_pre,95),
        mad(residuals_pre),
        np.nanpercentile(residuals_pre, 85),
        rms_robust(residuals_post,95),
        mad(residuals_post),
        np.nanpercentile(residuals_post, 85),
        len(residuals_post),
        image_id
    ]

    print("RMS:", image_id, residuals[0], residuals[3], residuals[6])
    print("MAD:", image_id, residuals[1], residuals[4], residuals[6])
    print("85%:", image_id, residuals[2], residuals[5], residuals[6])

    return residuals


def generate_mosaics(residuals_df, output_dir, pdir):
    """
    Generate mosaics from residuals data.

    Parameters:
    - residuals_df: DataFrame of residual metrics.
    - output_dir: Directory to save mosaics.
    - pdir: Base directory for input data.

    Returns:
    - None
    """
    # Generate mosaics for different data
    for key in ["comp_list", "meas_list", "meas_aligned_list"]:
        dem_mosaic(
            imgs=residuals_df[key],
            dirnam=pdir,
            tr=1,
            max=None,
            output_prefix=f"{output_dir}max_lit_{key}.tif",
            tif_compress="Deflate",
        )

if __name__ == '__main__':

    # Set directory and path to CSV file
    # pdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Moon/CH3v2/proc/tile_0/"
    pdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Mercury/MSP/proc/tile_0/"
    set_asp(aspdir)

    refine_normals_to_convergence(
        pdir,
        max_iter=10,
        restart_iter=0,
        lambda_prior=0.5,
        # lambda_norm=1,
        tol=1e-3,
        albedo=1.0,
        save_metrics=True,
    )

    exit()

    # Align images and evaluate residuals
    residuals = {}
    last_iter = 9
    selection_df_path = os.path.join(pdir, "filtered_selection_CH3v2_0.csv")
    selection_df = pd.read_csv(selection_df_path)
    not_aligned_imgs = selection_df.img_name.values
    input_dir = f"{pdir}lima_align/iter_{last_iter}/"

    base_dem_path = os.path.join(pdir, "ldem_0.tif")
    reference_grid = load_dem_geotiff(base_dem_path)

    Nx = xr.open_dataarray(f"{input_dir}Nx.tif").squeeze().data
    Ny = xr.open_dataarray(f"{input_dir}Ny.tif").squeeze().data
    Nz = xr.open_dataarray(f"{input_dir}Nz.tif").squeeze().data

    # Reassign coordinates to normals
    Nx, Ny, Nz = reassign_normals_with_coords(Nx, Ny, Nz, reference_grid)

    Nx = Nx.rio.reproject_match(reference_grid, resampling=Resampling.cubic_spline)
    Ny = Ny.rio.reproject_match(reference_grid, resampling=Resampling.cubic_spline)
    Nz = Nz.rio.reproject_match(reference_grid, resampling=Resampling.cubic_spline)

    for iteration in np.arange(0,5):

        if iteration > 0:
            old_residuals_df = pd.read_csv(f"{pdir}lima_align/final_iters_{iteration-1}/match_res_mad.csv")

        output_dir = f"{pdir}lima_align/final_iters_{iteration}/"
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        if iteration > 0:
            df_aligned = old_residuals_df.loc[(old_residuals_df.mad_post >= 0.) &
                                              (old_residuals_df.mad_post <= 0.5) &
                                              (old_residuals_df.rms_post >= 0.) &
                                              (old_residuals_df.rms_post <= 1.5)]
            for img in df_aligned.image_id.values:
                local_copy_meas = f"{output_dir}{img}_map.tif"
                if (os.path.isfile(local_copy_meas)) or (os.path.islink(local_copy_meas)):
                    os.remove(local_copy_meas)
                os.symlink(f"{pdir}lima_align/final_iters_{iteration - 1}/{img}_map.tif",
                           local_copy_meas)
            # only align missing images
            not_aligned_imgs = [x for x in not_aligned_imgs if x not in df_aligned.image_id.values]
            print(f"- Iter {iteration}: aligning {len(not_aligned_imgs)} images "
                  f"({len(df_aligned)} already ok).")

        image_info_list = []
        for img in tqdm(not_aligned_imgs, desc=f"Aligning images for final iter"):
            image_info_list.append(selection_df[selection_df['img_name'] == img])

            local_copy_meas = f"{output_dir}{img}_orig.tif"
            if (os.path.isfile(local_copy_meas)) or (os.path.islink(local_copy_meas)):
                os.remove(local_copy_meas)

            if iteration == 0:
                os.symlink(f"{pdir}prj/ba_iter0/{img}_map.tif", local_copy_meas)
            else:
                os.symlink(f"{pdir}lima_align/final_iters_{iteration-1}/{img}_map.tif", local_copy_meas)

        residuals = p_umap(partial(align_and_evaluate_image, output_dir=output_dir,
                                   Nx=Nx, Ny=Ny, Nz=Nz, reference_grid=reference_grid),
                           image_info_list,
                           total=len(image_info_list),
                           desc=f"Aligning images for final iter",
                           num_cpus=8
                           )
        residuals = [x for x in residuals if x is not None]

        # Save residuals and metrics
        residuals_df = pd.DataFrame(residuals)
        residuals_df = residuals_df.dropna(how='all')
        residuals_df.columns = ["rms_pre", "mad_pre", "85p_pre", "rms_post", "mad_post", "85p_post", "nb_matches",
                                "image_id"]
        residuals_df = residuals_df.set_index("image_id")

        if iteration > 0:
            residuals_df = pd.concat([residuals_df, df_aligned.set_index('image_id')], axis=0)

        print(residuals_df.sort_values(by=["mad_post", "rms_post"]).reset_index(drop=True))
        residuals_df.to_csv(f"{output_dir}match_res_mad.csv")
        old_residuals_df = residuals_df.copy()

    generate_mosaics(residuals_df, output_dir, pdir)

    print(f"Iteration {iter} complete. Results saved to {output_dir}.\n")
