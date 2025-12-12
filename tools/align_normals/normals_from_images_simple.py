import json
import os

import numpy as np
import pandas as pd
import zarr
from p_tqdm import p_umap
from tqdm import tqdm
from scipy.sparse import save_npz

from tools.align_normals.align_with_normals_helpers import setup_iteration_directory, \
    build_sparse_lsqr_system_iteration, \
    exclude_images_compute_normals, align_excluded_images_parallel, aspdir, align_single_image, generate_bins, \
    compute_adjustment_for_image, load_transform_add_in_batches
from tools.general_util import replace_with_symlink
from tools.image_processing import create_brightness_stack_zarr, update_brightness_stack_zarr
from tools.io_utils import load_dem_geotiff
from tools.normals import compute_cartesian_normals, solve_normals_with_checkpoint, plot_normals_and_uncertainties


def iterative_alignment_workflow(base_dir, extraction_images, selection_df, base_dem_path,
                                 iter_start=0, iter_stop=5, coarsen=1, percentage=10, batch_size=2, lambda_prior=1):
    """Run the iterative alignment workflow."""
    pdir = os.path.join(base_dir, "lima_ba_test/")
    os.makedirs(pdir, exist_ok=True)

    # load reference grid from (upsampled) a priori DEM
    reference_grid = load_dem_geotiff(base_dem_path, coarsen=coarsen)
    if coarsen > 1:
        base_dem_path = f"{pdir}reference_grid_cox{coarsen}.tif"
        reference_grid.rio.to_raster(base_dem_path, compress='LZW')

    # compute and save a priori normals from apriori DEM (even just for brightness calibration)
    if not os.path.exists(f"{pdir}Nx_prior.npy"):
        Nx_prior_path, Ny_prior_path, Nz_prior_path = compute_cartesian_normals(reference_grid, pdir)
    else:
        print("- Loading a priori normals from file.")
        Nx_prior_path = f"{pdir}Nx_prior.npy"
        Ny_prior_path = f"{pdir}Ny_prior.npy"
        Nz_prior_path = f"{pdir}Nz_prior.npy"

    # iterate by excluding different images
    for iteration in np.arange(iter_start, iter_stop):

        print(f"Starting iteration {iteration}")
        iteration_dir = setup_iteration_directory(pdir, iteration, extraction_images, coarsen=coarsen)

        if os.path.exists(f"{iteration_dir}Nx_newest.tif"):
            print("- Loading most recent normals from file.")
            Nx_prior_path = f"{iteration_dir}Nx_newest.tif"
            Ny_prior_path = f"{iteration_dir}Ny_newest.tif"
            Nz_prior_path = f"{iteration_dir}Nz_newest.tif"

        # ignore missing images
        extraction_images = [x for x in extraction_images if os.path.exists(f"{iteration_dir}{x}_map.tif")]
        if len(extraction_images) == 0:
            print("No images to process. Exit.")
            exit()

        zarr_store_path = os.path.join(iteration_dir, "brightness_stack_group.zarr")

        try:
            print(reference_grid.shape)
        except:
            reference_grid = load_dem_geotiff(base_dem_path)

        # Generate brightness stack and Sun angle arrays lazily
        create_brightness_stack_zarr(
            extraction_images, range(len(extraction_images)), iteration_dir, selection_df, 1,
            Nx_prior_path, Ny_prior_path, Nz_prior_path,
            reference_grid, zarr_store_path
        )

        # Build sparse LSQR system using the Zarr datasets
        A_file, b_file, valid_pixels = build_sparse_lsqr_system_iteration(
            iteration_dir=iteration_dir,
            alb=zarr_store_path+"/albedo_array",
            dr3=zarr_store_path+"/brightness_stack",
            sazim3=zarr_store_path+"/sazim3",
            salt3=zarr_store_path+"/salt3",
            lambda_prior=lambda_prior,
            padding=1,
            Nx_prior=Nx_prior_path,
            Ny_prior=Ny_prior_path,
            Nz_prior=Nz_prior_path
        )

        # ### TEST!!
        # dr3_file = zarr.open(zarr_store_path+"/brightness_stack", mode='r')
        # dr3_file_shape = dr3_file.shape
        # Nx, Ny, Nz, Nx_unc, Ny_unc, Nz_unc = solve_normals_with_checkpoint(
        #     A_file, b_file, valid_pixels, reference_grid,
        #     dr3_shape=dr3_file_shape[1:], padding=1, output_dir=iteration_dir, pdir=iteration_dir
        # )
        #
        # print(Nz)
        # import xarray as xr
        # import rioxarray
        # from matplotlib import pyplot as plt
        #
        # Nx_old = np.load(Nx_prior_path)
        # Ny_old = np.load(Ny_prior_path)
        # Nz_old = np.load(Nz_prior_path)
        #
        # Nx_ = xr.open_dataarray(Nx).squeeze().values
        # Ny_ = xr.open_dataarray(Ny).squeeze().values
        # Nz_ = xr.open_dataarray(Nz).squeeze().values
        #
        # # Fill nan
        # Nx_ = np.where(~np.isnan(Nx_), Nx_, Nx_old)
        # Ny_ = np.where(~np.isnan(Ny_), Ny_, Ny_old)
        # Nz_ = np.where(~np.isnan(Nz_), Nz_, Nz_old)
        #
        # Nx = Nx.split('.tif')[0] + ".npy"
        # np.save(Nx, Nx_)
        # Ny = Ny.split('.tif')[0] + ".npy"
        # np.save(Ny, Ny_)
        # Nz = Nx.split('.tif')[0] + ".npy"
        # np.save(Nz, Nz_)
        #
        # # plot estimated normals
        # plot_normals_and_uncertainties(Nx_, Ny_, Nz_, Nx_old, Ny_old, Nz_old)
        # print("Plotted Nxyz and Nxyz_priori")
        # plot_normals_and_uncertainties(Nx_old, Ny_old, Nz_old,
        #                                Nx_-Nx_old, Ny_-Ny_old, Nz_-Nz_old)
        # print("Plotted Nxyz and differences to Nxyz_priori")
        #
        # # test iterating
        # max_iter = 10
        # tol = 1.e-3
        # for i in tqdm(range(max_iter), desc="iterate normals"):
        #     iteration_dir = pdir+f"iteration_{iteration}/test_{i}/"
        #     os.makedirs(iteration_dir, exist_ok=True)
        #     for img in tqdm(extraction_images, desc="prepare input images"):
        #         replace_with_symlink(f"{iteration_dir}{img}_map.tif", f"{pdir}../prj/ba_iter0/{img}_map.tif")
        #
        #     zarr_store_path = os.path.join(iteration_dir, f"brightness_stack_group.zarr")
        #
        #     Nx_old = Nx_.copy()
        #     Ny_old = Ny_.copy()
        #     Nz_old = Nz_.copy()
        #
        #     # Generate brightness stack and Sun angle arrays lazily
        #     create_brightness_stack_zarr(
        #         extraction_images, range(len(extraction_images)), iteration_dir, selection_df, 1,
        #         Nx, Ny, Nz,
        #         reference_grid, zarr_store_path
        #     )
        #
        #     # Build sparse LSQR system using the Zarr datasets
        #     A_file, b_file, valid_pixels = build_sparse_lsqr_system_iteration(
        #         iteration_dir=iteration_dir,
        #         alb=zarr_store_path+"/albedo_array",
        #         dr3=zarr_store_path+"/brightness_stack",
        #         sazim3=zarr_store_path+"/sazim3",
        #         salt3=zarr_store_path+"/salt3",
        #         lambda_prior=lambda_prior,
        #         padding=1,
        #         Nx_prior=Nx,
        #         Ny_prior=Ny,
        #         Nz_prior=Nz
        #     )
        #
        #     dr3_file = zarr.open(zarr_store_path+"/brightness_stack", mode='r')
        #     dr3_file_shape = dr3_file.shape
        #     Nx, Ny, Nz, Nx_unc, Ny_unc, Nz_unc = solve_normals_with_checkpoint(
        #         A_file, b_file, valid_pixels, reference_grid,
        #         dr3_shape=dr3_file_shape[1:], padding=1, output_dir=iteration_dir, pdir=iteration_dir+"../"
        #     )
        #
        #     # open a priori normals (try here, else put inside each p_umap call)
        #     Nx_ext = os.path.splitext(Nx)[1]
        #     print(f"loading {Nx_ext} normals")
        #     if Nx_ext == '.npy':
        #         Nx_ = np.load(Nx)
        #         Ny_ = np.load(Ny)
        #         Nz_ = np.load(Nz)
        #     elif Nx_ext == '.tif':
        #         Nx_ = xr.open_dataarray(Nx).squeeze()
        #         Nx_ = Nx_.values
        #         Ny_ = xr.open_dataarray(Ny).squeeze().values
        #         Nz_ = xr.open_dataarray(Nz).squeeze().values
        #
        #         # Fill nan
        #         Nx_ = np.where(~np.isnan(Nx_), Nx_, Nx_old)
        #         Ny_ = np.where(~np.isnan(Ny_), Ny_, Ny_old)
        #         Nz_ = np.where(~np.isnan(Nz_), Nz_, Nz_old)
        #         # print(Nx_)
        #
        #         Nx = Nx.split('.tif')[0]+".npy"
        #         np.save(Nx, Nx_)
        #         Ny = Ny.split('.tif')[0]+".npy"
        #         np.save(Ny, Ny_)
        #         Nz = Nx.split('.tif')[0]+".npy"
        #         np.save(Nz, Nz_)
        #
        #     else:
        #         print(f"** Unknown extension in simulate_hillshade: {Nx_ext}. Exit.")
        #         exit()
        #
        #     # plot estimated normals
        #     plot_normals_and_uncertainties(Nx_, Ny_, Nz_, Nx_old, Ny_old, Nz_old)
        #     print(f"Plotted Nxyz and Nxyz_priori (iter {i})")
        #     plot_normals_and_uncertainties(Nx_old, Ny_old, Nz_old,
        #                                    Nx_ - Nx_old, Ny_ - Ny_old, Nz_ - Nz_old)
        #     print(f"Plotted Nxyz and differences to Nxyz_priori (iter {i})")
        #
        #     # Calculate RMS difference for convergence
        #     rms_diff = np.sqrt(np.nanmean((Nz_ - Nz_old) ** 2))
        #     print(f"Iteration {i + 1}: RMS difference in Nz = {rms_diff:.4f}")
        #     if rms_diff < tol:
        #         break
        # ## END TEST


        # clean up memory
        del(reference_grid)

        # generate bins from the list of images to exclude at this iteration
        bins = generate_bins(extraction_images, random_seed=int(iteration), percentage=percentage)

        for bin_index, excluded_images in tqdm(enumerate(bins), total=len(bins), desc="iterating bins"):

            print(f"- Processing bin #{bin_index}.")

            output_dir = os.path.join(iteration_dir, f"excluded_images/bin_{bin_index}/")
            os.makedirs(output_dir, exist_ok=True)

            resid_json = os.path.join(output_dir, f"residuals_bin_{bin_index}.json")
            if os.path.exists(resid_json):
                print(f"- Bin #{bin_index} already processed. Continue.")
                continue

            try:
                print(reference_grid.shape)
            except:
                reference_grid = load_dem_geotiff(base_dem_path) #, coarsen=coarsen)

            # if images have been aligned, update A and b
            A_aligned_path = f"{output_dir}A_aligned.npz"
            b_aligned_path = f"{output_dir}b_aligned.npy"

            if os.path.exists(A_aligned_path) and os.path.exists(b_aligned_path):

                print(f"- A_aligned and b_aligned already computed for {bin_index}.")

            elif bin_index > 0 and False:

                input_dir = os.path.join(iteration_dir, f"excluded_images/bin_{bin_index-1}/")

                # extracted images only
                old_excluded_images = bins[bin_index-1]
                old_excluded_img_ids = [extraction_images[x] for x in old_excluded_images]
                for old_excluded_img_id in old_excluded_img_ids:
                    replace_with_symlink(output_dir+f"{old_excluded_img_id}_map.tif",
                                         input_dir+f"{old_excluded_img_id}/{old_excluded_img_id}_new.tif")
                    replace_with_symlink(output_dir+f"tmp_reference_grid.tif", iteration_dir+f"tmp_reference_grid.tif")
                print(f"- Updating zarr with updated {old_excluded_img_ids}.")

                print(Nx_prior_path)

                # Generate brightness stack and Sun angle arrays lazily (just re-open it)
                zarr_group = create_brightness_stack_zarr(
                    old_excluded_img_ids, old_excluded_images, iteration_dir, selection_df, 1,
                    Nx_prior_path, Ny_prior_path, Nz_prior_path,
                    reference_grid, zarr_store_path
                )

                # update brightnesses for processed images
                update_brightness_stack_zarr(
                        old_excluded_img_ids, old_excluded_images, output_dir, selection_df, 1,
                    Nx_prior_path, Ny_prior_path, Nz_prior_path,
                    reference_grid, zarr_group
                )
                del(zarr_group)

                compute_adjustment_for_image(old_excluded_images, extraction_images,
                                              alb=zarr_store_path + "/albedo_array",
                                              dr3=zarr_store_path + "/brightness_stack",
                                              sazim3=zarr_store_path + "/sazim3",
                                              salt3=zarr_store_path + "/salt3",
                                              output_dir=output_dir, valid_pixels=valid_pixels)

                A_adjusted_path = f"{input_dir}A_adjusted.npz"
                b_adjusted_path = f"{input_dir}b_adjusted.npy"
                A_adjusted, b_adjusted = load_transform_add_in_batches(
                    output_dir, old_excluded_images, extraction_images, valid_pixels,
                    A_adjusted_path, b_adjusted_path, batch_size=batch_size
                )
                # Save the adjusted A and b if output directory is provided
                save_npz(A_aligned_path, A_adjusted)
                np.save(b_aligned_path, b_adjusted)
                del(A_adjusted, b_adjusted)
                print(f"- A and b updated with modified images from bin#{bin_index-1}.")
            else:
                A_aligned_path = A_file # f'{iteration_dir}A.npz'
                b_aligned_path = b_file # f'{iteration_dir}b.npy'

            excluded_img_ids = [extraction_images[x] for x in excluded_images]
            print(f"- Excluding {excluded_img_ids}.")

            Nx_path, Ny_path, Nz_path = exclude_images_compute_normals(
                excluded_images, extraction_images, iteration_dir,
                A_path=A_aligned_path, b_path=b_aligned_path, alb=zarr_store_path + "/albedo_array",
                dr3=zarr_store_path + "/brightness_stack", sazim3=zarr_store_path + "/sazim3",
                salt3=zarr_store_path + "/salt3",
                valid_pixels=valid_pixels, reference_grid=reference_grid, #selection_df=selection_df,
                Nx_priori=Nx_prior_path, Ny_priori=Ny_prior_path,
                output_dir=output_dir, idx=bin_index, batch_size=batch_size
            )
            del(reference_grid) #, valid_pixels)

            align_args = align_excluded_images_parallel(
                excluded_images=excluded_images,
                extraction_images=extraction_images,
                selection_df=selection_df,
                pdir=iteration_dir,
                output_dir=output_dir,
                Nx=Nx_path,
                Ny=Ny_path,
                Nz=Nz_path,
                aspdir=aspdir,
                dem=base_dem_path
            )

            # Prepare arguments for parallel execution
            args = [
                (arg)
                for arg in align_args
            ]

            # Perform parallel alignment
            results_list = p_umap(
                lambda args: align_single_image(*args),
                args,
                desc="align excluded imgs",
                num_cpus=5
            )

            # Collect results into a dictionary
            results = {img: residuals for img, residuals in results_list if residuals is not None}

            # Save the results to a file
            with open(resid_json, "w") as f:
                json.dump(results, f)

            # Update Nx_prior, Ny_prior, Nz_prior if the solution improves
            print("- Updating priori normals from latest Nx, Ny, Nz.")
            Nx_prior_path = Nx_path
            Ny_prior_path = Ny_path
            Nz_prior_path = Nz_path
            replace_with_symlink(f"{iteration_dir}Nx_newest.tif", Nx_path)
            replace_with_symlink(f"{iteration_dir}Ny_newest.tif", Ny_path)
            replace_with_symlink(f"{iteration_dir}Nz_newest.tif", Nz_path)

        # Re-read saved files to construct the DataFrame
        residuals = []
        output_dirs = [os.path.join(iteration_dir, f"excluded_images/bin_{bin_index}/")
                       for bin_index, bin in enumerate(bins)]
        for bin_index, output_dir in enumerate(output_dirs):
            file_path = os.path.join(output_dir, f"residuals_bin_{bin_index}.json")
            with open(file_path, "r") as f:
                data = json.load(f)
                residuals.append(data)  # Add all residuals from the file

        # # Run parallel processing
        # residuals = t_map(lambda x: process_bin(*x), list(enumerate(bins)))  # , num_cpus=2)
        # Merge dictionaries
        residuals = {k: v for d in residuals for k, v in d.items()}
        # Flatten the dictionary to a list of lists for DataFrame creation
        residuals = list(residuals.values())

        # Define column names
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

        # Create a DataFrame
        residuals = [x for x in residuals if x is not None]
        residuals = pd.DataFrame(residuals, columns=columns)

        # Save to Parquet
        output_path = f"{iteration_dir}residuals_data.parquet"
        residuals.to_parquet(output_path, index=False)

        # Check residuals and update Nx, Ny, Nz_prior if necessary
        print(f"Iteration {iteration} completed. Residuals: {residuals}")

    print("All iterations completed.")
