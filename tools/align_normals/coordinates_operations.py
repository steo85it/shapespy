import os.path
import shutil

import affine
import numpy as np
import rioxarray
import xarray as xr
from rasterio.enums import Resampling
import numpy as np
import pandas as pd
import subprocess

from sfs.processing.sfs_pipeline_tools import rms_robust, mad


def apply_transformation_to_da(da, pixel_transformation):

    # save original for reprojection
    da_orig = da.copy()

    # Retrieve the affine transformation from the metadata to map pixels to stereo coordinates
    original_affine = da.rio.transform()
    stereo_affine = affine.Affine(*original_affine[:6])  # Construct affine with the first six parameters
    inverse_stereo_affine = ~stereo_affine  # Invert the affine transformation for stereo-to-pixel conversion

    # Convert stereo coordinates to pixel space
    x_coords, y_coords = np.meshgrid(da.x, da.y)
    flat_stereo_x, flat_stereo_y = x_coords.ravel(), y_coords.ravel()
    flat_pixel_x, flat_pixel_y = inverse_stereo_affine * (flat_stereo_x, flat_stereo_y)

    # Apply the pixel-space transformation matrix to pixel coordinates
    transformed_pixel_coords = pixel_transformation @ np.vstack([flat_pixel_x, flat_pixel_y, np.ones_like(flat_pixel_x)])
    transformed_pixel_x, transformed_pixel_y = transformed_pixel_coords[0], transformed_pixel_coords[1]

    # Convert transformed pixel coordinates back to stereo coordinates
    transformed_stereo_x, transformed_stereo_y = stereo_affine * (transformed_pixel_x, transformed_pixel_y)

    # Reshape the transformed coordinates back to the shape of the original grid
    transformed_x = transformed_stereo_x.reshape(x_coords.shape)
    transformed_y = transformed_stereo_y.reshape(y_coords.shape)

    # Assign the new coordinates to the DataArray
    da = da.assign_coords({"x": ("x", transformed_x[0, :]), "y": ("y", transformed_y[:, 0])})

    # reproject on original grid
    return da.rio.reproject_match(da_orig, resampling=Resampling.cubic_spline)


def apply_transformation_to_match_residuals(match_file_binary, pixel_transformation, stereo_affine, aspdir=None):
    # Convert the binary match file to ASCII
    match_file_ascii = match_file_binary.replace(".match", ".txt")
    subprocess.call([f"{aspdir}bin/parse_match_file.py", match_file_binary, match_file_ascii])

    # Retrieve number of matches from ASCII file
    with open(match_file_ascii) as input_file:
        nb_matches = int(input_file.readline().strip().split()[0])

    # Load the coordinates for each image from the ASCII file
    match_coords = pd.read_csv(match_file_ascii, skiprows=1, header=None, sep="\s+")
    img1_coords = match_coords.iloc[:nb_matches].values  # Pixel coordinates in img1
    img2_coords = match_coords.iloc[nb_matches:2 * nb_matches].values  # Pixel coordinates in img2
    img1_coords = img1_coords[:, :2]
    img2_coords = img2_coords[:, :2]

    # Arrange the coordinates as [[x1_img1, y1_img1, x1_img2, y1_img2], ...]
    combined_coords = np.hstack([img1_coords, img2_coords])
    # print("Combined pixel coordinates:\n", combined_coords)

    # Convert pixel coordinates to stereo coordinates
    def pixel_to_stereo(coords, affine_transf):
        """Convert pixel coordinates to stereo coordinates using affine transformation."""
        x_pixel, y_pixel = coords[:, 0], coords[:, 1]
        stereo_x, stereo_y = affine_transf * (x_pixel, y_pixel)
        return np.column_stack([stereo_x, stereo_y])

    # Extract rotation and translation from the 3x3 pixel transformation matrix
    rotation_matrix = pixel_transformation[:2, :2]
    translation_vector = pixel_transformation[:2, 2]

    # Apply the rotation and translation to img2_coords in pixel space
    rotated_coords = img2_coords @ rotation_matrix.T
    transformed_img2_coords = rotated_coords + translation_vector

    # Convert both sets of pixel coordinates to stereo coordinates
    img1_stereo_coords = pixel_to_stereo(img1_coords[:, :2], stereo_affine)
    img2_stereo_coords = pixel_to_stereo(img2_coords[:, :2], stereo_affine)
    transformed_img2_stereo_coords = pixel_to_stereo(transformed_img2_coords, stereo_affine)

    # Combine stereo coordinates for inspection
    combined_stereo_coords = np.hstack([img1_stereo_coords, img2_stereo_coords])
    # print("Combined stereo coordinates:\n", combined_stereo_coords)

    # Calculate residuals
    def calculate_residuals(points_a, points_b):
        """Calculate Euclidean distances between corresponding points in two sets."""
        return points_a - points_b, np.linalg.norm(points_a - points_b, axis=1)

    # Compute pre- and post-transformation residuals
    signed_residuals_pre, residuals_pre = calculate_residuals(img1_stereo_coords, img2_stereo_coords)
    signed_residuals_post, residuals_post = calculate_residuals(img1_stereo_coords, transformed_img2_stereo_coords)

    resoutpath = match_file_ascii.split('_hs__')[0]
    np.save(f"{resoutpath}_res.npy", signed_residuals_pre)
    np.save(f"{resoutpath}_res_post.npy", signed_residuals_post)
    np.save(f"{resoutpath}_hs.npy", img1_stereo_coords)
    np.save(f"{resoutpath}_map.npy", img2_stereo_coords)

    # Print residual statistics
    # print("Pre-transformation residuals:")
    # print("Mean:", np.mean(residuals_pre), "Median:", np.median(residuals_pre),
    #       "Std:", np.std(residuals_pre), "Max:", np.max(residuals_pre))
    # print("Post-transformation residuals:")
    # print("Mean:", np.mean(residuals_post), "Median:", np.median(residuals_post),
    #       "Std:", np.std(residuals_post), "Max:", np.max(residuals_post))

    return residuals_pre, residuals_post


def apply_transform_get_residuals(img, meas_path, transform_path, match_file_binary_path, output_dir, aspdir):

        df = pd.read_csv(transform_path, header=None, index_col=None)
        df = df[0].str.split('\s+', expand=True)
        pixel_transformation = df.astype('float').values
        print(pixel_transformation)

        # Convert binary match file to ASCII format using parse_match_file.py
        meas = xr.open_dataarray(meas_path).squeeze()
        original_affine = meas.rio.transform()
        stereo_affine = affine.Affine(*original_affine[:6])
        # print(meas_path)
        # print(meas.rio.resolution())
        # print(original_affine)
        # print(stereo_affine)

        # Align and calculate residuals
        # try:
        residuals_pre, residuals_post = apply_transformation_to_match_residuals(match_file_binary_path,
                                                                                pixel_transformation,
                                                                                stereo_affine,
                                                                                aspdir)
        # except:
        #     print(f"- Compute matches residuals failed for {img}. Skip.")
        #     return

        # aligned_img = apply_transformation_to_da(meas, pixel_transformation)
        # aligned_img = aligned_img.rio.reproject_match(meas, resampling=Resampling.cubic_spline)
        # aligned_img.rio.to_raster(f"{output_dir}{img}_new.tif")

        if os.path.exists(f"{output_dir}run-align-intensity.tif"):
            os.rename(f"{output_dir}run-align-intensity.tif", f"{output_dir}{img}_align.tif")
        else:
            assert os.path.exists(f"{output_dir}{img}_align.tif"), f"* {output_dir}{img}_align.tif does not exist."

        residuals = [
            rms_robust(residuals_pre,95),
            mad(residuals_pre),
            np.nanpercentile(residuals_pre, 85),
            rms_robust(residuals_post,95),
            mad(residuals_post),
            np.nanpercentile(residuals_post, 85),
            len(residuals_post),
            pixel_transformation[0, -1], # x shift
            pixel_transformation[1, -1], # y shift
            img
        ]
        return residuals

if __name__ == '__main__':

    aspdir = ""

    # Load the GeoTIFF into a DataArray with rioxarray
    pdir = ""
    img = "M1445356198RE"
    da = xr.open_dataarray(f"{pdir}{img}_orig.tif")

    # # Define input 2x2 transformation matrix in pixel space (rotation + translation)
    pixel_transformation = np.array([[1, 0, 0.5904407045568405],
                                     [0, 1, 0.44211295728428013],
                                     [0, 0, 1]])

    da = apply_transformation_to_da(da, pixel_transformation)

    # Save the modified DataArray as a new GeoTIFF
    output_path = f"{pdir}transformed_file.tif"
    da.rio.to_raster(output_path)
    print(f"Transformed GeoTIFF saved with updated coordinates to {output_path}")

    # Define directories
    img1, img2 = "image1", "image2"  # Example image names

    # Convert binary match file to ASCII format using parse_match_file.py
    match_file_binary = f"{pdir}run-{img}_hs__{img}_orig-clean.txt"
    original_affine = da.rio.transform()
    stereo_affine = affine.Affine(*original_affine[:6])

    apply_transformation_to_match_residuals(match_file_binary, pixel_transformation, stereo_affine, aspdir)
