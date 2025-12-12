# main/generate_simulated_normals.py
import os
import pandas as pd
import numpy as np
from tools.io_utils import load_dem_geotiff
from tools.image_processing import create_hillshade_stack, load_image_and_reproject
from tools.normals import compute_cartesian_normals
from tools.general_util import reassign_normals_with_coords
from tools.normals_calculation import calculate_normals_from_hillshades
from tools.evaluation import evaluate_normals


def generate_simulated_normals_main(pdir, selected_images, validation_images, csv_path, albedo=0.1, max_iter=10, lambda_prior=0):
    """Generate normals from simulated hillshades and evaluate their accuracy."""
    # Load Sun angles from CSV and reference DEM
    selection_df = pd.read_csv(csv_path)
    reference_grid = load_dem_geotiff(os.path.join(pdir, "ldem_0.tif"))
    Nx_true, Ny_true, Nz_true = compute_cartesian_normals(reference_grid)

    # Generate hillshade stack and Sun angle arrays
    albedo_array = np.full(reference_grid.shape, albedo) if np.isscalar(albedo) else albedo
    hillshade_stack, sazim3, salt3 = create_hillshade_stack(pdir, selected_images, selection_df, reference_grid)

    # Calculate normals from simulated hillshades
    Nx_est, Ny_est, Nz_est, hillshade_output = calculate_normals_from_hillshades(
        albedo_array, hillshade_stack, sazim3, salt3, max_iter=max_iter,
        Nx_prior=None, Ny_prior=None, Nz_prior=None, lambda_prior=lambda_prior
    )

    # Evaluate the estimated normals on the validation set
    metrics = evaluate_normals(Nx_true, Ny_true, Nz_true,
                               Nx_est, Ny_est, Nz_est,
                               validation_images, selection_df, pdir)

    # Reassign coordinates to normals
    Nx_est, Ny_est, Nz_est = reassign_normals_with_coords(Nx_est, Ny_est, Nz_est, reference_grid)

    return Nx_est, Ny_est, Nz_est, metrics

if __name__ == "__main__":

    # Define directory and path to the selection CSV file
    pdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Moon/CH3v2/proc/tile_0/"
    selected_images = [
        "M150299440LE", #"M165647365RE", "M180936077LE",  # "M150299440RE", # "M180936077RE",
        "M1312876876RE", #"M1371614436LE", "M1371614436RE", "M1443011203LE", "M1443011203RE",
        "M1118637352RE", #"M1299815827RE", "M1299815827LE", "M155015381RE"
    ]
    csv_path = os.path.join(pdir, "filtered_selection_CH3v2_0.csv")

    generate_simulated_normals_main(pdir, selected_images, csv_path)
