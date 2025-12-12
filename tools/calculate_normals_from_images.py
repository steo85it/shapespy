import os

import matplotlib.pyplot as plt
import pandas as pd
from rasterio.enums import Resampling

from tools.io_utils import load_dem_geotiff
from tools.image_processing import create_brightness_stack
from tools.normals import compute_cartesian_normals, normals_from_2_images
from tools.general_util import reassign_normals_with_coords
from tools.normals_calculation import calculate_normals_from_brightness_stack
from tools.evaluation import evaluate_normals

def calculate_normals_main(pdir, extraction_images,
                           reference_grid, csv_path,
                           validation_images=[],
                           iteration=0,
                           Nx_prior=None, Ny_prior=None, Nz_prior=None,
                           albedo=1, max_iter=10, tol=1e-4,
                           lambda_prior=0, lambda_norm=1e-3):
    """
    Main script to calculate normals from extraction images and validate using validation images.

    Parameters:
    - pdir: Directory containing images.
    - extraction_images: List of images to be used for normal extraction.
    - validation_images: List of images for validation against estimated normals.
    - csv_path: Path to the CSV file containing Sun angle data.
    - albedo: Albedo for normalization.
    - max_iter: Max iterations for normal refinement.
    """
    # Load Sun angles and reference DEM
    selection_df = pd.read_csv(csv_path)

    if Nx_prior is None:
        print("- Computing Nxyz priori from input DEM (brightness normalization).")
        Nx_prior, Ny_prior, Nz_prior = compute_cartesian_normals(reference_grid)

    # Generate brightness stack and Sun angle arrays for extraction set
    brightness_stack, sazim3, salt3, albedo_array = create_brightness_stack(
        extraction_images, pdir, selection_df, albedo,
        Nx_prior, Ny_prior, Nz_prior, reference_grid
    )

    # Calculate normals from the extraction set
    if iteration == 0:
        Nx_prior = None; Ny_prior = None; Nz_prior = None
    else:
        Nx_prior = Nx_prior.data
        Ny_prior = Ny_prior.data
        Nz_prior = Nz_prior.data

    Nx_est, Ny_est, Nz_est, Nx_sigma, Ny_sigma, Nz_sigma = calculate_normals_from_brightness_stack(
        albedo_array, brightness_stack, sazim3, salt3, max_iter=max_iter, tol=tol,
        Nx_prior=Nx_prior, Ny_prior=Ny_prior, Nz_prior=Nz_prior,
        lambda_prior=lambda_prior, lambda_norm=lambda_norm
    )

    metrics = None
    if len(validation_images) > 0:
        Nx_true, Ny_true, Nz_true = compute_cartesian_normals(reference_grid)

        # Evaluate the estimated normals on the validation set
        metrics = evaluate_normals(Nx_true, Ny_true, Nz_true,
                                   Nx_est, Ny_est, Nz_est,
                                   validation_images, selection_df, pdir)

    # Reassign coordinates to normals
    Nx_est, Ny_est, Nz_est = reassign_normals_with_coords(Nx_est, Ny_est, Nz_est, reference_grid)

    Nx_est = Nx_est.rio.reproject_match(reference_grid, resampling=Resampling.cubic_spline)
    Ny_est = Ny_est.rio.reproject_match(reference_grid, resampling=Resampling.cubic_spline)
    Nz_est = Nz_est.rio.reproject_match(reference_grid, resampling=Resampling.cubic_spline)

    Nx_sigma, Ny_sigma, Nz_sigma = reassign_normals_with_coords(Nx_sigma, Ny_sigma, Nz_sigma, reference_grid)
    Nx_sigma = Nx_sigma.rio.reproject_match(reference_grid, resampling=Resampling.cubic_spline)
    Ny_sigma = Ny_sigma.rio.reproject_match(reference_grid, resampling=Resampling.cubic_spline)
    Nz_sigma = Nz_sigma.rio.reproject_match(reference_grid, resampling=Resampling.cubic_spline)

    return Nx_est, Ny_est, Nz_est, Nx_sigma, Ny_sigma, Nz_sigma, metrics

if __name__ == "__main__":
    # Set directory and path to CSV file
    pdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Moon/CH3v2/proc/tile_0/"
    extraction_images = [
        "M165647365RE", "M180936077RE",
        # "M1312876876RE", "M1371614436LE", "M1371614436RE", "M1443011203LE", "M1443011203RE",
        "M1118637352RE", "M1299815827RE", "M1299815827LE", #"M155015381RE"
    ]
    validation_images = [
        "M180936077LE", "M150299440RE",
    ]
    csv_path = os.path.join(pdir, "filtered_selection_CH3v2_0.csv")

    # Calculate normals and evaluate results
    Nx_est, Ny_est, Nz_est, metrics = calculate_normals_main(pdir, extraction_images, validation_images, csv_path)

    if Nx_est is not None:
        print("Normals calculation and evaluation complete.")
