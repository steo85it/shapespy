import gc
import os
import time

import numpy as np
import xarray as xr
import zarr
from scipy.sparse import save_npz
from tqdm import tqdm

from tools.align_normals.align_with_normals_helpers import build_sparse_lsqr_system_iteration
from tools.general_util import replace_with_symlink
from tools.image_processing import create_brightness_stack_zarr
from tools.general_util import reassign_normals_with_coords
from tools.normals import (
    compute_cartesian_normals,
    solve_normals_with_checkpoint,
    plot_normals_and_uncertainties
)

def calculate_and_save_normals(pdir, extraction_images, validation_images, csv_path):
    """
    Calculate normals using the main pipeline and save the results to disk.
    """
    Nx_est, Ny_est, Nz_est, _ = calculate_normals_main(
        pdir, extraction_images, validation_images, csv_path,
        max_iter=5, lambda_prior=2., albedo=1
    )
    Nx_est.rio.to_raster(os.path.join(pdir, "Nx.tif"))
    Ny_est.rio.to_raster(os.path.join(pdir, "Ny.tif"))
    Nz_est.rio.to_raster(os.path.join(pdir, "Nz.tif"))
    return Nx_est, Ny_est, Nz_est

def load_normals(pdir):
    """
    Load normals from disk.
    """
    Nx_est = xr.open_dataarray(os.path.join(pdir, "Nx.tif"))
    Ny_est = xr.open_dataarray(os.path.join(pdir, "Ny.tif"))
    Nz_est = xr.open_dataarray(os.path.join(pdir, "Nz.tif"))
    return Nx_est, Ny_est, Nz_est

def initial_iterations(reference_grid, Nx_prior_path, Ny_prior_path, Nz_prior_path, pdir, iteration, extraction_images,
                       selection_df, lambda_prior, iteration_dir, zarr_store_path, A_file, b_file, valid_pixels, max_iter=10):
    """
    Perform initial iterations to refine normals and save the results.
    """
    dr3_file = zarr.open(os.path.join(zarr_store_path, "brightness_stack"), mode='r')
    dr3_file_shape = dr3_file.shape
    Nx, Ny, Nz, _, _, _ = solve_normals_with_checkpoint(
        A_file, b_file, valid_pixels, reference_grid,
        Nx_priori=Nx_prior_path, Ny_priori=Ny_prior_path,
        dr3_shape=dr3_file_shape[1:], padding=1, output_dir=iteration_dir, pdir=iteration_dir
    )
    Nx_old = np.load(Nx_prior_path)
    Ny_old = np.load(Ny_prior_path)
    Nz_old = np.load(Nz_prior_path)

    Nx_ = xr.open_dataarray(Nx).squeeze().values
    Ny_ = xr.open_dataarray(Ny).squeeze().values
    Nz_ = xr.open_dataarray(Nz).squeeze().values

    Nx_ = np.where(~np.isnan(Nx_), Nx_, Nx_old)
    Ny_ = np.where(~np.isnan(Ny_), Ny_, Ny_old)
    Nz_ = np.where(~np.isnan(Nz_), Nz_, Nz_old)

    Nx_npy = Nx.split('.tif')[0] + ".npy"
    np.save(Nx_npy, Nx_)
    Ny_npy = Ny.split('.tif')[0] + ".npy"
    np.save(Ny_npy, Ny_)
    Nz_npy = Nz.split('.tif')[0] + ".npy"
    np.save(Nz_npy, Nz_)
    del (Nx_, Ny_, Nz_, dr3_file)
    gc.collect()

    start = time.time()
    # plot_normals_and_uncertainties(Nx_, Ny_, Nz_, Nx_old, Ny_old, Nz_old)
    print(f"Plotted normals and a priori normals after {round(time.time()-start, 2)} seconds.")
    # plot_normals_and_uncertainties(Nx_old, Ny_old, Nz_old,
    #                                Nx_ - Nx_old, Ny_ - Ny_old, Nz_ - Nz_old)
    # print("Plotted differences to prior normals.")

    tol = 1.e-4
    for init_iter in tqdm(range(max_iter), desc="Iterating normals"):
        test_dir = os.path.join(pdir, f"iteration_{iteration}", f"test_{init_iter}")
        os.makedirs(test_dir, exist_ok=True)

        if os.path.exists(os.path.join(test_dir, "Nx.tif")):
            Nx = os.path.join(test_dir, "Nx.tif")
            Ny = os.path.join(test_dir, "Ny.tif")
            Nz = os.path.join(test_dir, "Nz.tif")
            Nx_ = xr.open_dataarray(Nx).squeeze().values
            Ny_ = xr.open_dataarray(Ny).squeeze().values
            Nz_ = xr.open_dataarray(Nz).squeeze().values
            Nx_ = np.where(~np.isnan(Nx_), Nx_, Nx_old)
            Ny_ = np.where(~np.isnan(Ny_), Ny_, Ny_old)
            Nz_ = np.where(~np.isnan(Nz_), Nz_, Nz_old)
            Nx_npy = Nx.split('.tif')[0] + ".npy"
            np.save(Nx_npy, Nx_)
            Ny_npy = Ny.split('.tif')[0] + ".npy"
            np.save(Ny_npy, Ny_)
            Nz_npy = Nz.split('.tif')[0] + ".npy"
            np.save(Nz_npy, Nz_)
            print(f"- Loaded existing normals at test iteration {init_iter}")
            del (Nx_, Ny_, Nz_)
            continue

        for img in tqdm(extraction_images, desc="Symlinking input images"):
            # this should be updated to the latest "position"
            img_map_path = os.path.join(pdir, f"iteration_{iteration}", f"{img}_map.tif")

            replace_with_symlink(os.path.join(test_dir, f"{img}_map.tif"),
                                   img_map_path)

        zarr_store_path_test = os.path.join(test_dir, "brightness_stack_group.zarr")

        create_brightness_stack_zarr(
            extraction_images, range(len(extraction_images)), test_dir,
            selection_df, 1,
            Nx_npy, Ny_npy, Nz_npy,
            reference_grid, zarr_store_path_test
        )
        A, b, valid_pixels = build_sparse_lsqr_system_iteration(
            iteration_dir=test_dir,
            alb=os.path.join(zarr_store_path_test, "albedo_array"),
            dr3=os.path.join(zarr_store_path_test, "brightness_stack"),
            sazim3=os.path.join(zarr_store_path_test, "sazim3"),
            salt3=os.path.join(zarr_store_path_test, "salt3"),
            lambda_prior=lambda_prior,
            padding=1,
            Nx_prior=Nx_npy, Ny_prior=Ny_npy, Nz_prior=Nz_npy
        )

        # Define file paths and save outputs
        os.makedirs(test_dir, exist_ok=True)
        A_file = os.path.join(test_dir, "A.npz")
        b_file = os.path.join(test_dir, "b.npy")
        valid_pixels_file = os.path.join(test_dir, "valid_pixels.npy")
        save_npz(A_file, A)
        np.save(b_file, b)
        np.save(valid_pixels_file, valid_pixels)

        del(A, b)

        Nx, Ny, Nz, _, _, _ = solve_normals_with_checkpoint(
            A_file, b_file, valid_pixels, reference_grid,
            dr3_shape=zarr.open(os.path.join(zarr_store_path_test, "brightness_stack"), mode='r').shape[1:],
            Nx_priori=Nx_npy, Ny_priori=Ny_npy,
            padding=1,
            output_dir=test_dir, pdir=pdir
        )

        # crop new Nx and replace gaps with old one or a priori
        Nx_old = np.load(Nx_npy)
        Ny_old = np.load(Ny_npy)
        Nz_old = np.load(Nz_npy)
        Nx_ = xr.open_dataarray(Nx).squeeze().values
        Ny_ = xr.open_dataarray(Ny).squeeze().values
        Nz_ = xr.open_dataarray(Nz).squeeze().values
        Nx_ = np.where(~np.isnan(Nx_), Nx_, Nx_old)
        Ny_ = np.where(~np.isnan(Ny_), Ny_, Ny_old)
        Nz_ = np.where(~np.isnan(Nz_), Nz_, Nz_old)
        Nx_npy = Nx.split('.tif')[0] + ".npy"
        np.save(Nx_npy, Nx_)
        Ny_npy = Ny.split('.tif')[0] + ".npy"
        np.save(Ny_npy, Ny_)
        Nz_npy = Nz.split('.tif')[0] + ".npy"
        np.save(Nz_npy, Nz_)
        plot_normals_and_uncertainties(Nx_, Ny_, Nz_, Nx_old, Ny_old, Nz_old)
        print(f"Plotted normals and prior normals (test iter {init_iter}).")
        rms_diff = np.sqrt(np.nanmean((Nz_ - Nz_old) ** 2))
        print(f"Test iteration {init_iter + 1}: RMS difference = {rms_diff:.4f}")

        del(Nx_, Ny_, Nz_, Nx_old, Ny_old, Nz_old, valid_pixels)
        gc.collect()

        if rms_diff < tol:
            break

    print(f"Initial normals computed after test iteration {init_iter}.")
    return Nx, Ny, Nz, init_iter

# (Optional: Include additional legacy functions if needed.)
