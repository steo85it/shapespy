import os
import shutil

import numpy as np
import xarray as xr
import rioxarray
from matplotlib import pyplot as plt
from numba import njit, prange
from shapely.geometry import box

from asp.functions import bundle_adjust, mapproject


def replace_with_symlink(target_file, source_file, source_is_directory=False):
    """
    Replace a file or symlink with a new symlink pointing to the source file.

    Parameters:
    - target_file (str): Path to the file or symlink to replace.
    - source_file (str): Path to the source file for the new symlink.
    """
    if os.path.exists(target_file):
        if source_is_directory and not os.path.islink(target_file):
            shutil.rmtree(target_file)
        else:
            os.remove(target_file)  # Remove existing file or symlink
    elif os.path.islink(target_file):
        os.remove(target_file)

    if os.path.exists(source_file):
        os.symlink(source_file, target_file, target_is_directory=source_is_directory)  # Create a new symlink
        return target_file
    else:
        print(f"{source_file} does not exist. Skip.")
        return None

def checkpoint(filepath, process_func, *args, **kwargs):
    """
    Check if a file exists. If not, execute the processing function.

    Parameters:
    - filepath: Path to the file to check.
    - process_func: The function to execute if the file does not exist.
    - *args, **kwargs: Arguments and keyword arguments for the process_func.

    Returns:
    - The result of process_func if executed, or None if the file already exists.
    """
    if os.path.exists(filepath):
        print(f"Skipping {filepath}: already exists.")
        return None
    print(f"Processing {filepath}")
    return process_func(*args, **kwargs)

@njit
def cubic_interpolate(p0, p1, p2, p3, t):
    """
    Perform cubic interpolation given four points and a parameter t.
    """
    a = (-p0 + 3 * (p1 - p2) + p3) / 6
    b = (p0 - 2 * p1 + p2) / 2
    c = (p2 - p0) / 2
    d = p1
    return a * t**3 + b * t**2 + c * t + d

@njit(parallel=True)
def resample_cubic_spline(src_data, src_x, src_y, tgt_x, tgt_y):
    """
    Resample the source data onto the target grid using cubic spline interpolation.
    """
    tgt_data = np.full((len(tgt_y), len(tgt_x)), np.nan, dtype=np.float64)

    for i in prange(len(tgt_y)):
        for j in range(len(tgt_x)):
            x = src_x[j]
            y = src_y[i]

            # Compute the four closest integer coordinates
            x0 = int(np.floor(x)) - 1
            x1 = x0 + 1
            x2 = x1 + 1
            x3 = x2 + 1

            y0 = int(np.floor(y)) - 1
            y1 = y0 + 1
            y2 = y1 + 1
            y3 = y2 + 1

            # Ensure coordinates are within bounds
            if (x0 < 0 or x3 >= src_data.shape[1] or
                y0 < 0 or y3 >= src_data.shape[0]):
                continue

            # Interpolate in x direction for each row
            col0 = cubic_interpolate(
                src_data[y0, x0], src_data[y0, x1],
                src_data[y0, x2], src_data[y0, x3], x % 1)
            col1 = cubic_interpolate(
                src_data[y1, x0], src_data[y1, x1],
                src_data[y1, x2], src_data[y1, x3], x % 1)
            col2 = cubic_interpolate(
                src_data[y2, x0], src_data[y2, x1],
                src_data[y2, x2], src_data[y2, x3], x % 1)
            col3 = cubic_interpolate(
                src_data[y3, x0], src_data[y3, x1],
                src_data[y3, x2], src_data[y3, x3], x % 1)

            # Interpolate in y direction
            tgt_data[i, j] = cubic_interpolate(col0, col1, col2, col3, y % 1)

    return tgt_data

def compare_with_rioxarray(measured_in, hillshade_est):
    """
    Compare custom JIT resampling results with rioxarray's cubic spline results.

    Parameters:
    - measured_in: Source xarray DataArray.
    - hillshade_est: Target xarray DataArray.
    """
    # Custom JIT resampling
    custom_resampled = resample_with_jit_cubic(measured_in, hillshade_est)

    # Rioxarray resampling
    riox_resampled = measured_in.rio.reproject_match(hillshade_est, resampling=Resampling.cubic_spline)

    # Compare visually
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(custom_resampled, cmap="gray", origin="upper")
    axes[0].set_title("Custom JIT Resampling")
    axes[1].imshow(riox_resampled, cmap="gray", origin="upper")
    axes[1].set_title("Rioxarray Resampling")
    plt.tight_layout()
    plt.show()

    return custom_resampled, riox_resampled


def resample_with_jit_cubic(src, target):
    """
    Resample source raster using cubic spline interpolation onto the target raster grid.

    Parameters:
    - src: xarray DataArray for the source raster.
    - target: xarray DataArray for the target raster.

    Returns:
    - Resampled xarray DataArray.
    """
    # Extract source and target data
    src_data = src.data
    src_transform = src.rio.transform()
    tgt_transform = target.rio.transform()

    # Create target coordinates
    tgt_x = np.arange(
        target.rio.bounds()[0], target.rio.bounds()[2],
        abs(tgt_transform.a))
    tgt_y = np.arange(
        target.rio.bounds()[3], target.rio.bounds()[1],
        -abs(tgt_transform.e))

    # Map target coordinates to source indices
    src_x = (tgt_x - src_transform.c) / src_transform.a
    src_y = (tgt_y - src_transform.f) / src_transform.e

    # Perform cubic spline interpolation
    tgt_data = resample_cubic_spline(src_data, src_x, src_y, tgt_x, tgt_y)

    # Wrap result as xarray DataArray
    src_out = xr.DataArray(
        tgt_data, dims=("y", "x"), coords={"y": tgt_y, "x": tgt_x},
        attrs=src.attrs)

    return src_out.rio.write_crs(src.rio.crs)


def clip_and_resample_with_jit_cubic(src, target):
    """
    Clip the source and target rasters to their overlapping bounds
    and resample using JIT cubic spline interpolation.

    Parameters:
    - src: xarray DataArray for the source raster.
    - target: xarray DataArray for the target raster.

    Returns:
    - Resampled xarray DataArray.
    """
    # Get bounds of the two datasets
    src_bounds = box(*src.rio.bounds())
    target_bounds = box(*target.rio.bounds())

    # Compute the intersection of the bounds
    intersection = src_bounds.intersection(target_bounds)

    if intersection.is_empty:
        raise ValueError("The datasets do not overlap.")

    # Clip to the intersection
    intersection_bounds = intersection.bounds
    src_clipped = src.rio.clip_box(*intersection_bounds).squeeze()
    target_clipped = target.rio.clip_box(*intersection_bounds).squeeze()

    # Extract source and target data
    src_data = src_clipped.data
    src_transform = src_clipped.rio.transform()
    tgt_transform = target_clipped.rio.transform()

    # Create target coordinates
    tgt_x = np.arange(
        target_clipped.rio.bounds()[0], target_clipped.rio.bounds()[2],
        abs(tgt_transform.a))
    tgt_y = np.arange(
        target_clipped.rio.bounds()[3], target_clipped.rio.bounds()[1],
        -abs(tgt_transform.e))

    # Map target coordinates to source indices
    src_x = (tgt_x - src_transform.c) / src_transform.a
    src_y = (tgt_y - src_transform.f) / src_transform.e

    # Perform cubic spline interpolation
    tgt_data = resample_cubic_spline(src_data, src_x, src_y, tgt_x, tgt_y)

    # Wrap result as xarray DataArray
    src_out = xr.DataArray(
        tgt_data, dims=("y", "x"), coords={"y": tgt_y, "x": tgt_x},
        attrs=src_clipped.attrs)

    return src_out.rio.write_crs(src_clipped.rio.crs), target_clipped


def reassign_normals_with_coords(N_array, reference_grid, Nx_name):
    """
    Reassign geospatial coordinates to a normal component array based on a reference grid.

    Parameters:
      N_array : 2D numpy array
          Surface normal component.
      reference_grid : xarray DataArray
          Reference grid with geospatial coordinates.
      Nx_name : str
          Name to assign to the DataArray.

    Returns:
      xr.DataArray with coordinates and CRS.
    """
    lat = reference_grid["y"]
    lon = reference_grid["x"]
    N_da = xr.DataArray(N_array, coords=[lat, lon], dims=["y", "x"], name=Nx_name)
    try:
        N_da = N_da.rio.write_crs(reference_grid.rio.crs)
    except:
        N_da = N_da.rio.write_crs(reference_grid["crs"])
    return N_da

@njit(parallel=True)
def compute_sun_directions(salt3_padded, sazim3_padded):
    """
    Compute sun direction vectors (s_x, s_y, s_z) from padded sun altitude and azimuth arrays.

    Parameters:
      salt3_padded : 2D array
          Padded array of sun altitudes (in degrees).
      sazim3_padded : 2D array
          Padded array of sun azimuths (in degrees).

    Returns:
      sx, sy, sz : 2D arrays containing the sun direction components.
    """
    print(salt3_padded)
    print(sazim3_padded)

    nrows, ncols = salt3_padded.shape
    sx = np.empty((nrows, ncols))
    sy = np.empty((nrows, ncols))
    sz = np.empty((nrows, ncols))
    for i in prange(nrows):
        for j in range(ncols):
            sthe = (90 - salt3_padded[i, j]) * np.pi / 180  # Zenith angle.
            sphi = sazim3_padded[i, j] * np.pi / 180  # Azimuth.
            sx[i, j] = np.sin(sthe) * np.cos(sphi)
            sy[i, j] = np.sin(sthe) * np.sin(sphi)
            sz[i, j] = np.cos(sthe)
    return sx, sy, sz

def ned_rotation_matrix(phi0, lam0):
    # phi0 and lam0 must be in radians.
    R = np.array([
        [-np.sin(phi0) * np.cos(lam0), -np.sin(phi0) * np.sin(lam0), np.cos(phi0)],
        [-np.sin(lam0), np.cos(lam0), 0],
        [-np.cos(phi0) * np.cos(lam0), -np.cos(phi0) * np.sin(lam0), -np.sin(phi0)]
    ])
    return R