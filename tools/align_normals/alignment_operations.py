# alignment_operations.py

import os
import re
import shutil
import pandas as pd
import numpy as np
import xarray as xr
from asp.functions import image_align, bundle_adjust, mapproject
from tools.align_normals.config import pdir
from tools.io_utils import load_image_as_array, calculate_normalization_factor


def align_images_batch(pdir, csv_path, extraction_images, validation_images, dem_path, lima_align_dir):
    selection_df = pd.read_csv(csv_path)
    not_aligned_images = selection_df.loc[~selection_df.img_name.isin(extraction_images + validation_images)]
    os.makedirs(lima_align_dir, exist_ok=True)

    for image_id in not_aligned_images.img_name.values:
        comp, meas, meas_aligned = setup_image_paths(image_id, lima_align_dir, pdir)

        # Skip if mapproject already exists
        if os.path.exists(meas_aligned):
            continue

        # Perform alignment and normalization
        brightness_ratio = align_and_normalize_image(image_id, comp, meas, dem_path, lima_align_dir)
        if brightness_ratio:
            print(f"{image_id} aligned with brightness ratio: {brightness_ratio:.4f}")


def setup_image_paths(image_id, lima_align_dir, pdir):
    comp = f"{lima_align_dir}{image_id}_hs.tif"
    meas = os.path.join(pdir, 'prj', 'ba_iter0', f"{image_id}_map.tif")
    meas_aligned = f"{lima_align_dir}{image_id}_map.tif"
    return comp, meas, meas_aligned


def align_and_normalize_image(image_id, comp, meas, dem_path, lima_align_dir):

    # Load aligned images and calculate brightness normalization factor
    actual_brightness = load_image_as_array(meas)
    simulated_brightness = load_image_as_array(comp)
    brightness_ratio = calculate_normalization_factor(actual_brightness, simulated_brightness)

    # Apply normalization
    aligned_img = xr.open_dataarray(f"{lima_align_dir}/run-align-intensity.tif") * brightness_ratio
    aligned_img.rio.to_raster(f"{lima_align_dir}{image_id}_hs.tif")

    # Perform image alignment
    alignment_log = f"{lima_align_dir}/log_ia_{image_id}.txt"
    image_align(pdir, images=[comp, meas], output_prefix=f"{lima_align_dir}/run", stdout=alignment_log)
    nb_matches, nb_inliers = parse_alignment_log(alignment_log)

    # Check for sufficient matches
    if nb_matches == 0 or nb_inliers == 0:
        print(f"Not enough matches for {image_id}. Skipping alignment.")
        return None

    return brightness_ratio


def parse_alignment_log(log_file):
    nb_matches, nb_inliers = 0, 0
    with open(log_file, "r") as file:
        for line in file:
            if "Found " in line and "inliers." in line:
                nb_inliers = int(line.split('/')[0].split('Found ')[-1].strip())
                nb_matches = int(line.split('/')[1].split(' inliers.')[0].strip())
    return nb_matches, nb_inliers
