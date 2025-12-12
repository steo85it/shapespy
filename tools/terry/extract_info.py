import os
import sys

import numpy as np
import pandas as pd

# Import helper functions from our modules.
from tools.align_normals.align_with_normals_helpers import (
    setup_iteration_directory,
)
from tools.image_processing import create_brightness_stack_zarr
from tools.io_utils import load_dem_geotiff
from tools.normals import compute_cartesian_normals

def extract(base_dir, extraction_images, selection_df, base_dem_path,
                                 coarsen=1):
    """
    The main steps are:
      1. Load the reference DEM (optionally coarsened) and compute (or load) a priori normals.
      2. Set up the iteration directory.
      3. Generate a brightness stack (and associated sun angle arrays) from the input images.
      4. Convert to .mat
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
    iteration_dir, already_aligned = setup_iteration_directory(pdir_out, 0, extraction_images, coarsen=coarsen)

    # get images still to be aligned
    misaligned = [x for x in extraction_images if x not in already_aligned]
    print(f"- {len(misaligned)} images left to align.")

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

    print(A_file, b_file, valid_pixels_file)
    print(os.path.exists(A_file), os.path.exists(b_file), os.path.exists(valid_pixels_file))

    if not os.path.exists(A_file):

        # Generate brightness stack and sun angle arrays.
        create_brightness_stack_zarr(
            already_aligned, list(range(len(already_aligned))),
            iteration_dir, selection_df, 1,
            Nx_prior_path, Ny_prior_path, Nz_prior_path,
            reference_grid, zarr_store_path
        )

if __name__ == '__main__':

    tileid = int(sys.argv[1])
    # tdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_{tileid}/"
    tdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Moon/CAD1/proc/tile_{tileid}/"
    # clusters = pd.read_csv(f"{tdir}unique_best_2.0m.csv", header=None)
    base_dem_path = os.path.join(tdir, f"ldem_{tileid}_5mpp.tif")
    # if tileid == 0:
    #     selection_df_path = os.path.join(tdir, f"final_selection_{tileid}_sel0_upd.csv")
    # else:
    selection_df_path = os.path.join(tdir, f"final_selection_{tileid}_sel0.csv")
    selection_df = pd.read_csv(selection_df_path)
    input_imgs = selection_df.img_name.values

    # input_imgs = clusters.iloc[[0,1,7]].values.ravel()
    extraction_images = np.unique([x for x in input_imgs if x not in ['nan', np.nan]])
    extraction_images = extraction_images[:]
    nimg = len(extraction_images)
    print(f"{nimg} images to process.")
    if nimg == 0:
        print("- No images to procees. Stop.")
        exit()

    extract(tdir, extraction_images, selection_df, base_dem_path, coarsen=1)