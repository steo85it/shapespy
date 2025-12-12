import glob
import json
import os
import shutil
import gc
import random
import time

import numpy as np
import pandas as pd
import xarray as xr
from p_tqdm import p_umap, t_map
from tqdm import tqdm
from scipy.sparse import save_npz

# Import helper functions from our modules.
from tools.align_normals.align_with_normals_helpers import (
    setup_iteration_directory,
    build_sparse_lsqr_system_iteration,
    exclude_images_compute_normals,
    align_excluded_images_parallel,
    aspdir,
    align_single_image,
    generate_bins,
    compute_adjustment_for_image,
    load_transform_add_in_batches
)
from tools.align_normals.normal_calculations import initial_iterations
from tools.general_util import replace_with_symlink
from tools.image_processing import create_brightness_stack_zarr, update_brightness_stack_zarr
from tools.io_utils import load_dem_geotiff, fill_nan_update_links
from tools.normals import compute_cartesian_normals, plot_normals_and_uncertainties


def iterative_alignment_workflow(base_dir, extraction_images, selection_df, base_dem_path,
                                 iter_start=0, iter_stop=5, coarsen=1, percentage=10,
                                 batch_size=2, lambda_prior=1):
    """
    Run the iterative alignment workflow.

    The main steps are:
      1. Load the reference DEM (optionally coarsened) and compute (or load) a priori normals.
      2. For each iteration:
         - Set up the iteration directory.
         - Generate a brightness stack (and associated sun angle arrays) from the input images.
         - Build the global sparse LSQR system (A and b) from the Zarr datasets (with checkpointing).
         - (On iteration 0) Compute initial normals and update the prior normals.
         - For each bin (random subset) of images:
              • Update the brightness stack and LSQR system if needed.
              • Exclude the images from the system and re-solve for normals.
              • Align the excluded images via parallel processing and compute alignment residuals.
         - Update the newest normals (using fill_nan_update_links) and aggregate residuals.
      3. Save a residuals DataFrame for later analysis.
    """
    # Create the base output directory.
    pdir_out = os.path.join(base_dir, f"lima_ba_{coarsen}/")
    os.makedirs(pdir_out, exist_ok=True)

    # Load the reference DEM (and coarsen if requested).
    reference_grid = load_dem_geotiff(base_dem_path, coarsen=coarsen)
    if coarsen > 1:
        coarse_dem_path = os.path.join(pdir_out, f"reference_grid_cox{coarsen}.tif")
        reference_grid.rio.to_raster(coarse_dem_path, compress='LZW')
        base_dem_path = coarse_dem_path

    # Compute or load a priori normals.
    a_priori_normals = os.path.join(pdir_out, "Nx_prior.npy")
    if not os.path.exists(a_priori_normals):
        Nx_prior_path, Ny_prior_path, Nz_prior_path = compute_cartesian_normals(reference_grid, pdir_out)
    else:
        print("- Loading a priori normals from file.")
        Nx_prior_path = os.path.join(pdir_out, "Nx_prior.npy")
        Ny_prior_path = os.path.join(pdir_out, "Ny_prior.npy")
        Nz_prior_path = os.path.join(pdir_out, "Nz_prior.npy")

    # Iterate over the defined iterations.
    for iteration in range(iter_start, iter_stop):
        print(f"\n=== Starting iteration {iteration} ===")
        iteration_dir, _ = setup_iteration_directory(pdir_out, iteration, extraction_images, coarsen=coarsen)
        # Define the brightness stack store path.
        zarr_store_path = os.path.join(iteration_dir, "brightness_stack_group.zarr")

        # If updated normals exist from a previous step, use them.
        newest_normals = os.path.join(iteration_dir, "Nx_newest.npy")
        if os.path.exists(newest_normals):
            Nx_prior_path = newest_normals
            Ny_prior_path = os.path.join(iteration_dir, "Ny_newest.npy")
            Nz_prior_path = os.path.join(iteration_dir, "Nz_newest.npy")
            print(f"- Using updated normals: {Nx_prior_path}")

        # Filter images to those with an associated map file.
        extraction_images = [img for img in extraction_images
                             if os.path.exists(os.path.join(iteration_dir, f"{img}_map.tif"))]
        if not extraction_images:
            print("No images to process in this iteration. Exiting workflow.")
            return

        # Ensure the reference grid is valid.
        try:
            print(f"Reference grid shape: {reference_grid.shape}")
        except Exception as e:
            print("Reference grid not valid. Reloading DEM.")
            reference_grid = load_dem_geotiff(base_dem_path)

        # Define file paths and save outputs
        os.makedirs(iteration_dir, exist_ok=True)
        A_file = os.path.join(iteration_dir, "A.npz")
        b_file = os.path.join(iteration_dir, "b.npy")
        valid_pixels_file = os.path.join(iteration_dir, "valid_pixels.npy")

        if not os.path.exists(A_file):

            # Generate brightness stack and sun angle arrays.
            create_brightness_stack_zarr(
                extraction_images, list(range(len(extraction_images))),
                iteration_dir, selection_df, 1,
                Nx_prior_path, Ny_prior_path, Nz_prior_path,
                reference_grid, zarr_store_path,
                replace=True
            )

            # Build the global LSQR system using checkpointing.
            A, b, valid_pixels = build_sparse_lsqr_system_iteration(
                iteration_dir=iteration_dir,
                alb=os.path.join(zarr_store_path, "albedo_array"),
                dr3=os.path.join(zarr_store_path, "brightness_stack"),
                sazim3=os.path.join(zarr_store_path, "sazim3"),
                salt3=os.path.join(zarr_store_path, "salt3"),
                lambda_prior=lambda_prior,
                padding=1,
                Nx_prior=Nx_prior_path,
                Ny_prior=Ny_prior_path,
                Nz_prior=Nz_prior_path
            )

            # save files
            save_npz(A_file, A)
            np.save(b_file, b)
            np.save(valid_pixels_file, valid_pixels)

            del(A, b)
            gc.collect()
        else:
            valid_pixels = np.load(valid_pixels_file)
            print("- A, b, valid_pixels files already exist. Load valid_pixels and skip.")

        # run initial normal estimation.
        Nx_old = np.load(Nx_prior_path)
        Ny_old = np.load(Ny_prior_path)
        Nz_old = np.load(Nz_prior_path)

        Nx_init_path = os.path.join(iteration_dir, "Nx_from_init.tif")
        Ny_init_path = os.path.join(iteration_dir, "Ny_from_init.tif")
        Nz_init_path = os.path.join(iteration_dir, "Nz_from_init.tif")

        max_iter_normals = 10 if iteration == 0 else 3

        if not os.path.exists(Nx_init_path):
            Nx_init, Ny_init, Nz_init, init_niter = initial_iterations(
                reference_grid, Nx_prior_path, Ny_prior_path, Nz_prior_path, pdir_out,
                iteration, extraction_images, selection_df, lambda_prior, iteration_dir,
                zarr_store_path, A_file, b_file, valid_pixels, max_iter=max_iter_normals
            )
            replace_with_symlink(Nx_init_path, Nx_init)
            replace_with_symlink(Ny_init_path, Ny_init)
            replace_with_symlink(Nz_init_path, Nz_init)
        else:
            last_iter = os.readlink(Nx_init_path).split('test_')[-1].split(os.path.sep + "Nx.tif")[0]
            init_niter = int(last_iter)
            print(f"- Retrieved normals from test iteration {init_niter}.")

        # Load and fill initial normals.
        Nx_ = xr.open_dataarray(Nx_init_path).squeeze().values
        Ny_ = xr.open_dataarray(Ny_init_path).squeeze().values
        Nz_ = xr.open_dataarray(Nz_init_path).squeeze().values
        Nx_ = np.where(~np.isnan(Nx_), Nx_, Nx_old)
        Ny_ = np.where(~np.isnan(Ny_), Ny_, Ny_old)
        Nz_ = np.where(~np.isnan(Nz_), Nz_, Nz_old)

        Nx_prior_path = Nx_init_path.split('.tif')[0] + ".npy"
        np.save(Nx_prior_path, Nx_)
        Ny_prior_path = Ny_init_path.split('.tif')[0] + ".npy"
        np.save(Ny_prior_path, Ny_)
        Nz_prior_path = Nz_init_path.split('.tif')[0] + ".npy"
        np.save(Nz_prior_path, Nz_)

        plot_normals_and_uncertainties(Nx_, Ny_, Nz_, Nx_old, Ny_old, Nz_old)
        print("- Plotted normals and a priori normals.")

        brightness_zarr = os.path.join(iteration_dir, "brightness_stack_group.zarr")
        if os.path.exists(brightness_zarr):
            shutil.rmtree(brightness_zarr)
        src_zarr = os.path.join(iteration_dir, f"test_{init_niter}", "brightness_stack_group.zarr")
        shutil.copytree(src_zarr, brightness_zarr)
        replace_with_symlink(
            os.path.join(iteration_dir, "A.npz"),
            os.path.join(iteration_dir, f"test_{init_niter}", "A.npz")
        )
        replace_with_symlink(
            os.path.join(iteration_dir, "b.npy"),
            os.path.join(iteration_dir, f"test_{init_niter}", "b.npy")
        )
        replace_with_symlink(
            os.path.join(iteration_dir, "valid_pixels.npy"),
            os.path.join(iteration_dir, f"test_{init_niter}", "valid_pixels.npy")
        )

        # Free memory.
        del reference_grid
        gc.collect()

        exit()

        # Generate bins of images to exclude.
        bins = generate_bins(extraction_images, random_seed=iteration, percentage=percentage)

        # Process each bin.
        for bin_index, excluded_images in tqdm(enumerate(bins), total=len(bins),
                                               desc="Processing bins"):
            print(f"\n--- Processing bin #{bin_index} ---")
            bin_output_dir = os.path.join(iteration_dir, "excluded_images", f"bin_{bin_index}")
            os.makedirs(bin_output_dir, exist_ok=True)
            resid_json = os.path.join(bin_output_dir, f"residuals_bin_{bin_index}.json")
            if os.path.exists(resid_json):
                print(f"Bin #{bin_index} already processed. Skipping.")
                continue

            # Reload reference grid if necessary.
            try:
                print(f"Reference grid shape: {reference_grid.shape}")
            except Exception:
                reference_grid = load_dem_geotiff(base_dem_path)

            # Determine which LSQR system (A and b) to use.
            A_aligned_path = os.path.join(bin_output_dir, "A_aligned.npz")
            b_aligned_path = os.path.join(bin_output_dir, "b_aligned.npy")
            if os.path.exists(A_aligned_path) and os.path.exists(b_aligned_path):
                print(f"- Using existing adjusted system for bin {bin_index}.")
            elif bin_index > 0:
                prev_bin_dir = os.path.join(iteration_dir, "excluded_images", f"bin_{bin_index - 1}")
                old_excluded_img_ids = [extraction_images[x] for x in bins[bin_index - 1]]
                for old_img in old_excluded_img_ids:
                    replace_with_symlink(
                        os.path.join(bin_output_dir, f"{old_img}_map.tif"),
                        os.path.join(prev_bin_dir, old_img, f"{old_img}_new.tif")
                    )
                    replace_with_symlink(
                        os.path.join(bin_output_dir, "tmp_reference_grid.tif"),
                        os.path.join(iteration_dir, "tmp_reference_grid.tif")
                    )
                print(f"- Updating brightness stack for images {old_excluded_img_ids}.")
                zarr_group = create_brightness_stack_zarr(
                    old_excluded_img_ids, bins[bin_index - 1], iteration_dir, selection_df, 1,
                    Nx_prior_path, Ny_prior_path, Nz_prior_path,
                    reference_grid, zarr_store_path
                )
                update_brightness_stack_zarr(
                    old_excluded_img_ids, bins[bin_index - 1], bin_output_dir, selection_df, 1,
                    Nx_prior_path, Ny_prior_path, Nz_prior_path,
                    reference_grid, zarr_group
                )
                del zarr_group
                compute_adjustment_for_image(
                    bins[bin_index - 1], extraction_images,
                    alb=os.path.join(zarr_store_path, "albedo_array"),
                    dr3=os.path.join(zarr_store_path, "brightness_stack"),
                    sazim3=os.path.join(zarr_store_path, "sazim3"),
                    salt3=os.path.join(zarr_store_path, "salt3"),
                    output_dir=bin_output_dir, valid_pixels=valid_pixels
                )

                # read and update previous bin A and b
                A_prev_bin_path = os.path.join(prev_bin_dir, "A_adjusted.npz")
                b_prev_bin_path = os.path.join(prev_bin_dir, "b_adjusted.npy")

                A_adjusted, b_adjusted = load_transform_add_in_batches(
                    bin_output_dir, bins[bin_index - 1], extraction_images, valid_pixels,
                    A_prev_bin_path, b_prev_bin_path, batch_size=batch_size
                )
                save_npz(A_aligned_path, A_adjusted)
                np.save(b_aligned_path, b_adjusted)
                del A_adjusted, b_adjusted
                print(f"- LSQR system updated with modifications from bin {bin_index - 1}.")
            else:
                A_aligned_path = A_file
                b_aligned_path = b_file

            excluded_img_ids = [extraction_images[x] for x in excluded_images]
            print(f"- Excluding images: {excluded_img_ids}.")
            Nx_path, Ny_path, Nz_path = exclude_images_compute_normals(
                excluded_images, extraction_images, iteration_dir,
                A_path=A_aligned_path, b_path=b_aligned_path,
                alb=os.path.join(zarr_store_path, "albedo_array"),
                dr3=os.path.join(zarr_store_path, "brightness_stack"),
                sazim3=os.path.join(zarr_store_path, "sazim3"),
                salt3=os.path.join(zarr_store_path, "salt3"),
                valid_pixels=valid_pixels, reference_grid=reference_grid,
                Nx_priori=Nx_prior_path, Ny_priori=Ny_prior_path,
                output_dir=bin_output_dir, idx=bin_index, batch_size=batch_size
            )
            del reference_grid

            align_args = align_excluded_images_parallel(
                excluded_images=excluded_images,
                extraction_images=extraction_images,
                selection_df=selection_df,
                pdir=iteration_dir,
                output_dir=bin_output_dir,
                Nx=Nx_path,
                Ny=Ny_path,
                Nz=Nz_path,
                aspdir=aspdir,
                dem=base_dem_path
            )
            args = list(align_args)
            del align_args

            results_list = p_umap(
                lambda a: align_single_image(*a),
                args,
                desc="Align excluded images",
                num_cpus=5
            )
            results = {img: res for img, res in results_list if res is not None}
            with open(resid_json, "w") as f:
                json.dump(results, f)

            # Bundle adjustment and map projection.
            from asp.functions import bundle_adjust, mapproject

            def apply_align(img, meas_path, hs_out, robust_out, out_dir, aspdir, dem):
                if iteration == 0:
                    input_adj_prefix = os.path.join(pdir_out, "../ba_iter0", "run")
                else:
                    glob_pattern = os.path.join(pdir_out, f"iteration_{iteration - 1}", "excluded_images", "bin_*",
                                                f"run-{img}.adjust")
                    input_adj_prefix = glob.glob(glob_pattern)[0]
                    input_adj_prefix = input_adj_prefix.split(f"-{img}.adjust")[0]
                    print(f"Input adjustments prefix: {input_adj_prefix}")
                bundle_adjust(
                    [f"{img}.cub"],
                    dem=dem,
                    dirnam=os.path.join(pdir_out, "../prj", "test_5mpp/"),
                    num_passes=1,
                    apply_initial_transform_only=None,
                    input_adjustments_prefix=input_adj_prefix,
                    output_prefix=os.path.join(out_dir, "run"),
                    parallel=False,
                    use_csm=True,
                    initial_transform=os.path.join(out_dir, f"{img}", f"run-{img}-ecef-transform.txt"),
                    stdout=os.path.join(out_dir, f"tmp_ba_{img}.log")
                )

            def apply_mapproj(img, meas_path, hs_out, robust_out, out_dir, aspdir_out, dem):
                prj_img_out = robust_out.split('_orig.tif')[0] + '_new.tif'
                target_mpp = 5
                mapproject(
                    from_=os.path.join(pdir_out, "../prj", "test_5mpp", f"{img}.cub"),
                    to=prj_img_out,
                    bundle_adjust_prefix=os.path.join(out_dir, "run"),
                    dem=dem,
                    dirnam=pdir_out,
                    use_csm=True,
                    mpp=target_mpp,
                    threads=1,
                    tif_compress='LZW',
                    stdout=os.path.join(out_dir, f"tmp_mapproj_{img}.log")
                )

            t_map(lambda a: apply_align(*a), args, desc="Bundle adjust")
            p_umap(lambda a: apply_mapproj(*a), args,
                   desc="Mapproject excluded images", num_cpus=min(len(excluded_images), 12))
            del results, results_list

        # After all bins, update the newest normals.
        newest_bin_dir = os.path.join(iteration_dir, "excluded_images", f"bin_{len(bins) - 1}")
        Nx_path = os.path.join(newest_bin_dir, "Nx.tif")
        Ny_path = os.path.join(newest_bin_dir, "Ny.tif")
        Nz_path = os.path.join(newest_bin_dir, "Nz.tif")
        Nx_path_new = os.path.join(iteration_dir, "Nx_newest.npy")
        Ny_path_new = os.path.join(iteration_dir, "Ny_newest.npy")
        Nz_path_new = os.path.join(iteration_dir, "Nz_newest.npy")
        Nx_prior_path, Ny_prior_path, Nz_prior_path = fill_nan_update_links(
            Nx_path, Ny_path, Nz_path,
            Nx_prior_path, Ny_prior_path, Nz_prior_path,
            Nx_path_new, Ny_path_new, Nz_path_new
        )

        # Collect residuals from each bin.
        residuals_all = []
        output_dirs = [os.path.join(iteration_dir, "excluded_images", f"bin_{i}")
                       for i in range(len(bins))]
        for bin_index, out_dir in enumerate(output_dirs):
            file_path = os.path.join(out_dir, f"residuals_bin_{bin_index}.json")
            with open(file_path, "r") as f:
                data = json.load(f)
                residuals_all.append(data)
        residuals_all = {k: v for d in residuals_all for k, v in d.items()}
        residuals_all = list(residuals_all.values())
        columns = [
            "rms_residuals_pre_95",
            "mad_residuals_pre",
            "percentile_85_residuals_pre",
            "rms_residuals_post_95",
            "mad_residuals_post",
            "percentile_85_residuals_post",
            "num_residuals_post",
            "x_shift",
            "y_shift",
            "image"
        ]
        residuals_df = pd.DataFrame([x for x in residuals_all if x is not None], columns=columns)
        output_path = os.path.join(iteration_dir, "residuals_data.parquet")
        residuals_df.to_parquet(output_path, index=False)
        print(f"Iteration {iteration} completed. Residuals summary:\n{residuals_df}")

    print("All iterations completed.")
