import glob
import json
import os
import re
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

from asp.functions import image_align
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
from tools.general_util import replace_with_symlink, clip_and_resample_with_jit_cubic
from tools.image_processing import create_brightness_stack_zarr, update_brightness_stack_zarr
from tools.io_utils import load_dem_geotiff, fill_nan_update_links
from tools.normals import compute_cartesian_normals, plot_normals_and_uncertainties

import xarray as xr
import numpy as np


def crop_and_normalize_reference_and_image(reference_path, image_path,
                                           output_ref_path, output_img_path,
                                           subsample=10, lower_percentile=2, upper_percentile=98):
    """
    Crop the reference DataArray (stored as Byte, in 0–255) to match the grid of the image DataArray,
    then normalize both the reference and the measured image to the [0,255] range.

    For the reference:
      a. Reproject to match the image grid.
      b. Convert to float32.
      c. Compute a robust median (via subsampling and clipping) for both the reference and measured image.
      d. Multiply the reference by the ratio (median_img/median_ref) so that its median matches the image's.
      e. Then, perform a robust linear stretch (using percentiles) to map its values to [0,255].

    For the measured image:
      a. Use robust linear normalization (using percentiles) to stretch its values to [0,255].

    Both outputs are saved as uint8 GeoTIFFs.

    Parameters:
      reference_path (str): Path to the reference TIF (Byte, values 0–255).
      image_path (str): Path to the measured image TIF (float32, arbitrary range).
      output_ref_path (str): Output file path for the normalized reference.
      output_img_path (str): Output file path for the normalized measured image.
      subsample (int): Factor for subsampling when computing robust statistics (default=10).
      lower_percentile (float): Lower percentile for outlier clipping (default=2).
      upper_percentile (float): Upper percentile for outlier clipping (default=98).

    Returns:
      (ref_da_normalized, img_da_normalized): Tuple of xarray DataArrays (both uint8).
    """
    # Open the DataArrays.
    ref_da = xr.open_dataarray(reference_path).squeeze()
    img_da = xr.open_dataarray(image_path).squeeze()

    # Crop/reproject ref_da to match the grid of img_da.
    # ref_da_cropped = ref_da.rio.reproject_match(img_da)
    try:
        img_da, ref_da_cropped = clip_and_resample_with_jit_cubic(img_da, ref_da)
    except:
        print(f"Issue with cropping {image_path}. Continue.")
        return output_ref_path, output_img_path

    # Convert reference to float32 for computation.
    ref_float = ref_da_cropped.astype("float32")
    # For measured image, assume it is already float32.
    img_float = img_da

    # --- Normalize measured image ---
    # Subsample measured image.
    img_sub = img_float.data[::subsample, ::subsample]
    # Compute robust percentiles for measured image.
    lower_img, upper_img = np.nanpercentile(img_sub, [lower_percentile, upper_percentile])
    # Apply robust linear normalization.
    img_norm = (img_float - lower_img) / (upper_img - lower_img)
    img_norm = np.clip(img_norm, 0, 1) * 255
    img_da_normalized = img_norm.astype("uint8")

    # --- Normalize reference ---
    # Subsample the reference.
    ref_sub = ref_float.data[::subsample, ::subsample]
    # Compute robust percentiles for reference.
    lower_ref, upper_ref = np.nanpercentile(ref_sub, [lower_percentile, upper_percentile])
    # Compute robust medians.
    median_ref = np.nanmedian(ref_sub)
    median_img = np.nanmedian(img_sub)
    print(f"Measured image robust median: {median_img}")
    print(f"Reference robust median: {median_ref}")

    # Compute scaling factor so that reference median equals measured median.
    norm_factor = median_img / median_ref if median_ref != 0 else 1.0
    print(f"Normalization factor (for reference): {norm_factor}")
    ref_adjusted = ref_float * norm_factor

    # Now robustly stretch ref_adjusted to [0,255].
    ref_sub_adj = ref_adjusted.data[::subsample, ::subsample]
    lower_ref_adj, upper_ref_adj = np.nanpercentile(ref_sub_adj, [lower_percentile, upper_percentile])
    ref_norm = (ref_adjusted - lower_ref_adj) / (upper_ref_adj - lower_ref_adj)
    ref_norm = np.clip(ref_norm, 0, 1) * 255
    ref_da_normalized = ref_norm.astype("uint8")

    # Save both normalized outputs.
    ref_da_normalized.rio.to_raster(output_ref_path, compress="LZW")
    img_da_normalized.rio.to_raster(output_img_path, compress="LZW")

    print(f"Normalized reference saved to {output_ref_path}")
    print(f"Normalized measured image saved to {output_img_path}")

    return output_ref_path, output_img_path


def alignment_workflow(base_dir, extraction_images, selection_df, base_dem_path,
                                 iter_start=0, iter_stop=5, coarsen=1, percentage=10,
                                 batch_size=2, lambda_prior=1):

    # Create the base output directory.
    pdir_in = os.path.join(base_dir, "prj", "test_5mpp/")
    pdir_out = os.path.join(base_dir, f"align_to_sunbin/")
    os.makedirs(pdir_out, exist_ok=True)

    # List of file names.
    files = glob.glob("/explore/nobackup/people/sberton2/Moon/P892S2250/NAC_POLE_SOUTH_CM_*_P892S2250.TIF")

    # Function to extract the numeric value following "CM_".
    def extract_cm_value(file_name):
        m = re.search(r"CM_(\d+)", file_name)
        if m:
            return float(m.group(1))
        return None

    # Extract numeric values and sort files accordingly.
    file_values = np.array([extract_cm_value(f) for f in files])
    sorted_idx = np.argsort(file_values)
    sorted_files = [files[i] for i in sorted_idx]
    sorted_values = file_values[sorted_idx]

    print("Sorted file values:", sorted_values)
    print("Sorted files:", sorted_files)

    # For each row, find the file with the nearest numeric value.
    def find_nearest_file(x):
        idx = np.abs(sorted_values - x).argmin()
        return sorted_files[idx]

    selection_df["matched_file"] = [find_nearest_file(x) for x in selection_df["SUB_SOLAR_LONGITUDE"].values]

    tmp = []
    for idx, row in selection_df.iterrows():
        tmp.append(row["matched_file"].split("CM_")[-1].split("_P")[0])
    print(tmp)
    selection_df["matched_bin"] = tmp

    print(selection_df.loc[:, ['img_name', 'SUB_SOLAR_LONGITUDE', "matched_bin"]])
    # exit()

    # Bundle adjustment and map projection.
    from asp.functions import bundle_adjust, mapproject

    args = [(img,
             matched_file,
             os.path.join(pdir_out, "../prj", f"ba_iter0/{img}_map.tif"),
             pdir_out,
             aspdir,
             base_dem_path)
            for img, matched_file in selection_df[['img_name', "matched_file"]].values]

    def compute_align(img, reference, image, img_output_dir, aspdir, dem):

        output_intensity = os.path.join(img_output_dir, f"run-{img}-align-intensity.tif")
        if os.path.exists(output_intensity):
            print(f"Already aligned {img}. Skip.")
            return

        normalized_ref_path = f"{img_output_dir}{img}_normalized_reference.tif"
        normalized_img_path = f"{img_output_dir}{img}_normalized_image.tif"

        normalized_ref_path, normalized_img_path = crop_and_normalize_reference_and_image(
                                    reference, image, normalized_ref_path, normalized_img_path,
                                     subsample=10, lower_percentile=5, upper_percentile=95)

        if not os.path.exists(normalized_ref_path):
            print(f"Issue with cropping/normalizing {img}. Skip.")
            return

        image_align(
            img_output_dir,
            images=[normalized_ref_path, normalized_img_path],
            output_prefix=os.path.join(img_output_dir, f"run-{img}"),
            inlier_threshold=100,
            alignment_transform="translation",
            ecef_transform_type="translation",
            dem1=dem,
            dem2=dem,
            o=output_intensity,
            stdout=os.path.join(img_output_dir, f"tmp_ia_{img}.log")
        )

    def apply_align(img, meas_path, hs_out, out_dir, aspdir, dem):
        input_adj_prefix = os.path.join(pdir_out, "../ba_iter0", "run")
        bundle_adjust(
            [f"{img}.cub"],
            dem=dem,
            dirnam=pdir_in,
            num_passes=1,
            apply_initial_transform_only=None,
            input_adjustments_prefix=input_adj_prefix,
            output_prefix=os.path.join(out_dir, f"run"),
            parallel=False,
            use_csm=True,
            initial_transform=os.path.join(out_dir, f"run-{img}-ecef-transform.txt"),
            stdout=os.path.join(out_dir, f"tmp_ba_{img}.log")
        )

    def apply_mapproj(img, meas_path, hs_out, out_dir, aspdir_out, dem):
        prj_img_out = os.path.join(out_dir, f'{img}_new.tif')
        target_mpp = 5

        if not os.path.exists(os.path.join(out_dir, f"run-{img}-ecef-transform.txt")):
            print(f"# No adjust for {img}.")
            return

        mapproject(
            from_=os.path.join(pdir_in, f"{img}.cub"),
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

    # t_map(lambda a: compute_align(*a), args, desc="Align images")
    # p_umap(lambda a: compute_align(*a), args,
    #        desc="Align images", num_cpus=min(len(extraction_images), 3))
    t_map(lambda a: apply_align(*a), args, desc="Bundle adjust")
    p_umap(lambda a: apply_mapproj(*a), args,
           desc="Mapproject selected images", num_cpus=min(len(extraction_images), 10))
