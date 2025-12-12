import gc
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as xr
import pyproj
import xarray as xr
import zarr
from rasterio.enums import Resampling
from tqdm import tqdm
from xrspatial import slope, aspect
from scipy.sparse import csr_matrix, diags, block_diag, load_npz, save_npz, coo_matrix
from tools.io_utils import load_dem_geotiff
from scipy.sparse.linalg import LinearOperator, cg, lsqr

from tools.general_util import compute_sun_directions, reassign_normals_with_coords, ned_rotation_matrix


# =====================================================================
# Synthetic Data and DEM / Normal Extraction Functions
# =====================================================================

def generate_synthetic_normals(nrows, ncols):
    """
    Generate synthetic normal components for a simple slope.

    Parameters:
      nrows: int
          Number of rows.
      ncols: int
          Number of columns.

    Returns:
      Nx, Ny, Nz: 2D arrays representing the x, y, z components of synthetic normals.
    """
    x, y = np.meshgrid(np.linspace(-1, 1, ncols), np.linspace(-1, 1, nrows))
    Nx = -0.5 * x
    Ny = -0.5 * y
    Nz = np.sqrt(1 - Nx ** 2 - Ny ** 2)
    return Nx, Ny, Nz


def extract_normals_from_geotiff(filepath):
    """
    Reads a GeoTIFF file containing elevation data and calculates surface normals.

    This function loads a DEM, computes slope and aspect (converted to radians),
    and then calculates the surface normal components.

    Parameters:
      filepath: str
          Path to the GeoTIFF file.

    Returns:
      Nx, Ny, Nz: Arrays representing the surface normal components.
    """
    dem = load_dem_geotiff(filepath)
    # Compute slope and aspect and convert to radians.
    slope_data = slope(dem) * np.pi / 180.0
    aspect_data = aspect(dem) * np.pi / 180.0
    # Compute normal components.
    Nx = -np.sin(slope_data) * np.sin(aspect_data)
    Ny = -np.sin(slope_data) * np.cos(aspect_data)
    Nz = np.cos(slope_data)
    return Nx, Ny, Nz


def compute_cartesian_normals(dem_meters, pdir, moon_radius=1737400, obs_alt=0, padding=1):
    """
    Compute terrain normals in 3D Cartesian coordinates following the approach:
      1. For each pixel, convert its (col, row) position into geographic (lon,lat)
         coordinates using the DEM’s georeferencing.
      2. Use the DEM elevation (plus an optional observer altitude) to convert each
         geodetic position into a 3D Cartesian coordinate on a sphere (or ellipsoid) for the Moon.
      3. For each pixel, compute the positions at its center and at its four neighbors
         (left, right, top, bottom). Then form two tangent vectors (dx and dy) and compute
         the normal as the negative normalized cross product.

    Parameters:
      dem_meters : xarray.DataArray
          A DEM with elevation values and 1D coordinates 'x' and 'y'. Its CRS is assumed
          to be available via dem.rio.crs.
      crs_lonlat : str
          Target geographic CRS.
      moon_radius : float, optional
          The Moon’s radius in meters. Default is 1,737,400 m.
      obs_alt : float, optional
          Additional altitude to add to the DEM elevations (in meters). Default is 0.

    Returns:
      Nx, Ny, Nz : 2D numpy arrays
          The computed unit-normal components in Cartesian coordinates.
    """

    if padding > 0:
        dem_meters = dem_meters.pad(x=padding, y=padding, mode="edge")
    # else:
    #     dem = dem

    crs_lonlat = f"+proj=lonlat +units=m +a={moon_radius} +b={moon_radius} +no_defs"

    # 1. Extract the DEM’s x and y coordinates (assumed 1D) and build a meshgrid.
    x = dem_meters['x'].values  # e.g., shape (nx,)
    y = dem_meters['y'].values  # e.g., shape (ny,)
    X_proj, Y_proj = np.meshgrid(x, y)  # 2D arrays (ny, nx)

    # 2. Transform projected coordinates to geographic (lon,lat) using pyproj.
    #    Use the DEM’s CRS as the source and crs_lonlat as target.
    transformer = pyproj.Transformer.from_crs(dem_meters.rio.crs, crs_lonlat, always_xy=True)
    lon, lat = transformer.transform(X_proj, Y_proj)  # Both are 2D arrays in degrees

    # 3. Convert lon/lat to radians.
    lon_rad = np.radians(lon)
    lat_rad = np.radians(lat)

    # Retrieve the tile's centroid
    xmin = np.min(x)
    xmax = np.max(x)
    ymin = np.min(y)
    ymax = np.max(y)

    # Compute the centroid in the projected coordinate system.
    centroid_x = (xmin + xmax) / 2
    centroid_y = (ymin + ymax) / 2

    # Use pyproj to transform the centroid to geographic coordinates.
    transformer = pyproj.Transformer.from_crs(dem_meters.rio.crs, crs_lonlat, always_xy=True)
    centroid_lon, centroid_lat = transformer.transform(centroid_x, centroid_y)
    centroid_lon_rad = np.radians(centroid_lon)
    centroid_lat_rad = np.radians(centroid_lat)

    # 4. Get the DEM elevation (assumed in meters) and add any observer altitude.
    h = dem_meters.values #* 1e3  # to km, shape (ny, nx)
    print(h)
    print(moon_radius)
    R_plus_h = moon_radius + h + obs_alt  # effective radius at each pixel

    # 5. Convert the geodetic coordinates to 3D Cartesian positions.
    #    Using standard spherical formulas:
    #      X = (R+h) cos(lat) cos(lon)
    #      Y = (R+h) cos(lat) sin(lon)
    #      Z = (R+h) sin(lat)
    X_cart = R_plus_h * np.cos(lat_rad) * np.cos(lon_rad)
    Y_cart = R_plus_h * np.cos(lat_rad) * np.sin(lon_rad)
    Z_cart = R_plus_h * np.sin(lat_rad)

    # 6. For each pixel, compute the positions of its neighbors.
    #    Here we use np.roll for simplicity; note that this "wraps" boundaries.
    X_left = np.roll(X_cart, shift=1, axis=1)
    X_right = np.roll(X_cart, shift=-1, axis=1)
    Y_left = np.roll(Y_cart, shift=1, axis=1)
    Y_right = np.roll(Y_cart, shift=-1, axis=1)
    Z_left = np.roll(Z_cart, shift=1, axis=1)
    Z_right = np.roll(Z_cart, shift=-1, axis=1)

    X_top = np.roll(X_cart, shift=-1, axis=0)
    X_bottom = np.roll(X_cart, shift=1, axis=0)
    Y_top = np.roll(Y_cart, shift=-1, axis=0)
    Y_bottom = np.roll(Y_cart, shift=1, axis=0)
    Z_top = np.roll(Z_cart, shift=-1, axis=0)
    Z_bottom = np.roll(Z_cart, shift=1, axis=0)

    # 7. Form two tangent vectors.
    #     dx: difference between right and left positions.
    dx = np.stack([X_right - X_left, Y_right - Y_left, Z_right - Z_left], axis=0)  # shape (3, ny, nx)
    #     dy: difference between bottom and top positions.
    dy = np.stack([X_bottom - X_top, Y_bottom - Y_top, Z_bottom - Z_top], axis=0)  # shape (3, ny, nx)

    # 8. Compute the cross product (for each pixel) of dx and dy.
    #    We need to compute this per pixel; it is easiest to move the 3-vector to the last dimension.
    dx_T = np.moveaxis(dx, 0, -1)  # now shape (ny, nx, 3)
    dy_T = np.moveaxis(dy, 0, -1)  # shape (ny, nx, 3)
    cross_prod = np.cross(dx_T, dy_T)  # shape (ny, nx, 3)

    # 9. Normalize the cross product to obtain unit normals.
    norm = np.linalg.norm(cross_prod, axis=2, keepdims=True)
    # Avoid division by zero:
    norm = np.where(norm == 0, 1, norm)
    normals = cross_prod / norm

    # Now ensure that the normals point outward from the planet's center (assumed at (0,0,0)).
    # For each pixel, compute the dot product between the normal and the position vector.
    # If the dot product is negative, flip the normal.
    # Compute the dot product for every pixel:
    # Expand the radial positions to shape (ny, nx, 3) by stacking.
    positions = np.stack([X_cart, Y_cart, Z_cart], axis=-1)
    dot_product = np.sum(normals * positions, axis=2)  # shape (ny, nx)
    # Create a mask for where the dot product is negative.
    flip_mask = dot_product < 0
    # Flip the normals where needed.
    normals[flip_mask] *= -1

    # 10. Extract the components.
    Nx = normals[..., 0].ravel()
    Ny = normals[..., 1].ravel()
    Nz = normals[..., 2].ravel()

    # For example, if your central point is lat0 = 39.92 deg, lon0 = 24.75 deg:
    R_ned = ned_rotation_matrix(centroid_lat_rad, centroid_lon_rad)

    shape = dem_meters.shape
    n_global = np.vstack([Nx, Ny, Nz])
    n_ned = R_ned @ n_global  # Matrix multiplication.
    n_ned = n_ned.T
    Nx = n_ned[:, 0].reshape(shape)
    Ny = n_ned[:, 1].reshape(shape)
    Nz = n_ned[:, 2].reshape(shape)

    # Remove padding.
    Nx = Nx[padding:-padding, padding:-padding]
    Ny = Ny[padding:-padding, padding:-padding]
    Nz = Nz[padding:-padding, padding:-padding]

    # Save the computed normals.
    Nx_prior_path = f"{pdir}Nx_prior.npy"
    Ny_prior_path = f"{pdir}Ny_prior.npy"
    Nz_prior_path = f"{pdir}Nz_prior.npy"
    np.save(Nx_prior_path, Nx)
    np.save(Ny_prior_path, Ny)
    np.save(Nz_prior_path, Nz)
    dem_meters = dem_meters[padding:-padding, padding:-padding]
    Nx = reassign_normals_with_coords(Nx, dem_meters, "Nx")
    Ny = reassign_normals_with_coords(Ny, dem_meters, "Ny")
    Nz = reassign_normals_with_coords(Nz, dem_meters, "Nz")
    Nx.rio.to_raster(f"{pdir}Nx_prior.tif")
    Ny.rio.to_raster(f"{pdir}Ny_prior.tif")
    Nz.rio.to_raster(f"{pdir}Nz_prior.tif")

    return Nx_prior_path, Ny_prior_path, Nz_prior_path


def calculate_proj_normals(dem, pdir, padding=1):
    """
    Calculate surface normals from a DEM with padding to avoid edge NaNs.

    The function pads the DEM, computes the gradients to estimate slope and aspect,
    and then calculates the normal components. Finally, it saves the computed normals
    to disk.

    Parameters:
      dem: 2D xarray DataArray
          The DEM (elevation values).
      pdir: str
          Directory prefix to save the computed normals.
      padding: int
          Number of pixels to pad.

    Returns:
      Nx_prior_path, Ny_prior_path, Nz_prior_path: Paths to the saved normal arrays.
    """
    if padding > 0:
        dem_padded = dem.pad(x=padding, y=padding, mode="edge")
    else:
        dem_padded = dem

    cellsize_x = dem.rio.resolution()[0]
    cellsize_y = dem.rio.resolution()[1]

    # Compute gradients; note the order of cell sizes.
    grad_x, grad_y = np.gradient(dem_padded.data, cellsize_y, cellsize_x)
    slope_data = np.arctan(np.sqrt(grad_x ** 2 + grad_y ** 2)) * (180 / np.pi)  # in degrees
    aspect_data = (np.arctan2(grad_x, grad_y) * (180 / np.pi)) % 360

    # Convert slope and aspect to radians.
    slope_data = slope_data * np.pi / 180.0
    aspect_data = aspect_data * np.pi / 180.0

    # Compute normal components.
    Nx_padded = -np.sin(slope_data) * np.sin(aspect_data)
    Ny_padded = -np.sin(slope_data) * np.cos(aspect_data)
    Nz_padded = np.cos(slope_data)

    # Remove padding.
    Nx = Nx_padded[padding:-padding, padding:-padding]
    Ny = Ny_padded[padding:-padding, padding:-padding]
    Nz = Nz_padded[padding:-padding, padding:-padding]

    # Save the computed normals.
    Nx_prior_path = f"{pdir}Nx_prior.npy"
    Ny_prior_path = f"{pdir}Ny_prior.npy"
    Nz_prior_path = f"{pdir}Nz_prior.npy"
    np.save(Nx_prior_path, Nx)
    np.save(Ny_prior_path, Ny)
    np.save(Nz_prior_path, Nz)
    # dem = dem[padding:-padding, padding:-padding]
    # Nx = reassign_normals_with_coords(Nx, dem, "Nx")
    # Ny = reassign_normals_with_coords(Ny, dem, "Ny")
    # Nz = reassign_normals_with_coords(Nz, dem, "Nz")
    # Nx.rio.to_raster(f"{pdir}Nx_prior.tif")
    # Ny.rio.to_raster(f"{pdir}Ny_prior.tif")
    # Nz.rio.to_raster(f"{pdir}Nz_prior.tif")

    return Nx_prior_path, Ny_prior_path, Nz_prior_path


def plot_normals_and_uncertainties(Nx, Ny, Nz, Nx_uncertainty=None, Ny_uncertainty=None, Nz_uncertainty=None,
                                   secondary_label=None):
    """
    Plot the surface normals and, if provided, their uncertainties.

    Parameters:
      Nx, Ny, Nz: 2D arrays
          Surface normal components.
      Nx_uncertainty, Ny_uncertainty, Nz_uncertainty: 2D arrays or None
          Uncertainty maps for each component.
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharex=True, sharey=True)
    cmap = plt.cm.viridis

    if secondary_label is None:
        secondary_label = "Other values / Uncertainties"

    # Plot normal components (first row).
    for i, (comp, title) in enumerate(zip([Nx, Ny, Nz], ['Nx', 'Ny', 'Nz'])):
        robust_min, robust_max = np.nanpercentile(comp, [2, 98])
        im = axes[0, i].imshow(comp, cmap=cmap, vmin=robust_min, vmax=robust_max)
        axes[0, i].set_title(f"{title} (median: {np.nanmedian(comp):.2f}, std: {np.nanstd(comp):.3f})")
        fig.colorbar(im, ax=axes[0, i], orientation='horizontal', fraction=0.05, pad=0.1, label="Normal Values")

    # Plot uncertainties (or replot normals) in the second row.
    if Nx_uncertainty is not None:
        for i, (unc, title) in enumerate(zip([Nx_uncertainty, Ny_uncertainty, Nz_uncertainty],
                                             ['Nx Uncertainty', 'Ny Uncertainty', 'Nz Uncertainty'])):
            robust_min, robust_max = np.nanpercentile(comp, [2, 98])
            im = axes[1, i].imshow(unc, cmap=cmap, vmin=robust_min, vmax=robust_max)
            axes[1, i].set_title(title)
            fig.colorbar(im, ax=axes[1, i], orientation='horizontal', fraction=0.05, pad=0.1,
                         label=secondary_label)
    else:
        for i, (comp, title) in enumerate(zip([Nx, Ny, Nz], ['Nx', 'Ny', 'Nz'])):
            robust_min, robust_max = np.nanpercentile(comp, [2, 98])
            im = axes[1, i].imshow(comp, cmap=cmap, vmin=robust_min, vmax=robust_max)
            axes[1, i].set_title(f"{title} (range: {robust_min:.2f} to {robust_max:.2f})")
            fig.colorbar(im, ax=axes[1, i], orientation='horizontal', fraction=0.05, pad=0.1, label="Normal Values")

    fig.suptitle("Estimated Surface Normals and Uncertainties", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


# =====================================================================
# LSQR System Construction Functions
# ====================================

def build_sparse_lsqr_system_single_image(
        dr3_padded, sx, sy, sz, Nz, lambda_prior, Nx_prior, Ny_prior,
        # sun_azimuth=None, sun_elevation=None,
        photometric_model=None, photometric_model_deriv=None, **model_kwargs):
    """
    Build the LSQR system components (contributions to matrix A and vector b)
    for a single image based on a generic photometric model.

    The standard (simple Lambertian) model assumes:
        I = s_x * N_x + s_y * N_y + s_z * N_z,
    which, under the unit normal constraint (N_z = sqrt(1 - N_x^2 - N_y^2)) and assuming
    a fixed N_z, is linearized as:
        s_x * N_x + s_y * N_y = I_obs - s_z * N_z.
    This yields:
      A_xx = s_x^2 + lambda_prior,  A_yy = s_y^2 + lambda_prior,
      A_xy = s_x * s_y,
      C_x  = s_x * (I_obs - s_z * N_z) + lambda_prior * (prior for N_x),
      C_y  = s_y * (I_obs - s_z * N_z) + lambda_prior * (prior for N_y).

    For a different photometric model,
      I = F(N_x, N_y, N_z; s, ...),
    we assume a linearization:
      I_obs ≈ F + (∂F/∂N_x)*δN_x + (∂F/∂N_y)*δN_y,
    so the residual is r = I_obs - F, and the system is:
      (∂F/∂N_x) δN_x + (∂F/∂N_y) δN_y = r.

    We then set up the LS system by letting:
      C_x = (∂F/∂N_x) r,
      C_y = (∂F/∂N_y) r,
      A_xx = (∂F/∂N_x)^2 + lambda_prior,
      A_yy = (∂F/∂N_y)^2 + lambda_prior,
      A_xy = (∂F/∂N_x)(∂F/∂N_y).

    If photometric_model is None, the function uses the simple Lambertian model.
    Otherwise, photometric_model should be a callable with signature:
         photometric_model(Nx, Ny, Nz, sun_azimuth, sun_elevation, **model_kwargs)
    that returns the modeled brightness.
    Similarly, photometric_model_deriv should be a callable with signature:
         photometric_model_deriv(Nx, Ny, Nz, sun_azimuth, sun_elevation, **model_kwargs)
    that returns a tuple (dF_dNx, dF_dNy) for the partial derivatives with respect to N_x and N_y.

    Parameters:
      dr3_padded : 2D array
          Padded observed brightness (I_obs) for one image (normalized by albedo if needed).
      sx, sy, sz : 2D arrays
          Padded sun direction components.
      Nz : 2D array
          Padded z-component of the surface normal (assumed fixed).
      lambda_prior : float
          Regularization parameter.
      Nx_prior, Ny_prior : 2D arrays or None
          Prior estimates for N_x and N_y.
      photometric_model : callable, optional
          Function to compute the modeled brightness. If None, a simple Lambertian model is used.
      photometric_model_deriv : callable, optional
          Function to compute the partial derivatives (dF/dN_x, dF/dN_y) of the model.
      **model_kwargs :
          Additional parameters passed to the photometric model and its derivative.

    Returns:
      valid_indices : 1D array of int
          Flattened indices for pixels with valid data.
      A_xx, A_yy, A_xy : 1D arrays
          Contributions to the LSQR system matrix.
      Cx, Cy : 1D arrays
          Contributions to the right-hand side vector.
    """
    albedo = 0.05

    # Flatten arrays so that each pixel becomes a single element.
    dr3_k = dr3_padded.ravel()
    sx_k = sx.ravel() * albedo
    sy_k = sy.ravel() * albedo
    sz_k = sz.ravel() * albedo
    Nz_flat = Nz.ravel()

    # Create a mask for valid data.
    valid_mask = (~np.isnan(dr3_k)) & (~np.isnan(sx_k)) & (~np.isnan(sy_k)) & (~np.isnan(sz_k)) & (~np.isnan(Nz_flat))
    dr3_k = dr3_k[valid_mask]
    sx_k = sx_k[valid_mask]
    sy_k = sy_k[valid_mask]
    sz_k = sz_k[valid_mask]
    Nz_flat = Nz_flat[valid_mask]
    valid_indices = np.where(valid_mask)[0]

    # ravel and filter
    Nx_k = Nx_prior.ravel()[valid_mask]
    Ny_k = Ny_prior.ravel()[valid_mask]
    Nz_k = Nz.ravel()[valid_mask]

    # # For example, if your central point is lat0 = 39.92 deg, lon0 = 24.75 deg:
    # R_ned = ned_rotation_matrix(np.radians(39.92), np.radians(24.75))
    # print(sx_k.shape, sy_k.shape, sz_k.shape)
    # s_global = np.vstack([sx_k, sy_k, sz_k])
    # print(s_global.shape)
    # s_ned = R_ned @ s_global
    # print(s_ned.shape)
    # s_ned = s_ned.T
    #
    # n_global = np.vstack([Nx_k, Ny_k, Nz_k])
    # n_ned = R_ned @ n_global  # Matrix multiplication.
    # print(n_ned.shape)
    # n_ned = n_ned.T
    #
    # sx_k = s_ned[:, 0]
    # sy_k = s_ned[:, 1]
    # sz_k = s_ned[:, 2]

    # print(sx_k)
    # print(sy_k)
    # print(sz_k)

    # If no photometric model is provided, use the simple Lambertian linearization.
    if photometric_model is None or photometric_model_deriv is None:
        # Compute residual using the simple model.
        # Predicted intensity is: F = s_z * N_z (since the linear model gives s_x * N_x + s_y * N_y = I_obs - s_z * N_z)
        # residual = dr3_k - sz_k * Nz.ravel()[valid_mask]
        residual = dr3_k - (sx_k * Nx_k + sy_k * Ny_k + sz_k * Nz_k)
        # residual = dr3_k - (s_ned[:, 0] * n_ned[:, 0] +
        #                     s_ned[:, 1] * n_ned[:, 1] +
        #                     s_ned[:, 2] * n_ned[:, 2])
        del (dr3_k, sz_k, Nz)

        fig, axes = plt.subplots(1,1)
        axes.hist(residual, histtype='step', label="L")
        plt.legend()
        plt.show()

        # Compute right-hand side contributions.
        Cx = sx_k * residual
        Cy = sy_k * residual

        # Compute contributions to the LSQR matrix (including regularization).
        A_xx = sx_k ** 2 + lambda_prior
        A_yy = sy_k ** 2 + lambda_prior
        A_xy = sx_k * sy_k  # Off-diagonal contribution.
        del (sx_k, sy_k)
    else:

        if Nx_prior is not None:
            Nx_est = Nx_prior.ravel()[valid_mask]
        else:
            Nx_est = np.zeros_like(sx_k)
        if Ny_prior is not None:
            Ny_est = Ny_prior.ravel()[valid_mask]
        else:
            Ny_est = np.zeros_like(sy_k)

        # # Evaluate the photometric model at the current estimates.
        F_model = photometric_model(Nx_prior, Ny_prior, Nz, sx, sy, sz, **model_kwargs)
        # # Compute the residual.
        residual = dr3_k - F_model.ravel()[valid_mask]
        # Compute the partial derivatives with respect to N_x and N_y.
        dF_dNx, dF_dNy = photometric_model_deriv(Nx_prior, Ny_prior, Nz, sx, sy, sz, **model_kwargs)

        # Build the right-hand side.
        dF_dNx = dF_dNx.ravel()[valid_mask]
        dF_dNy = dF_dNy.ravel()[valid_mask]

        # dF_dNx = sx_k
        # dF_dNy = sy_k
        # Build the LS matrix components.
        Cx = dF_dNx * residual
        Cy = dF_dNy * residual
        # Build the LS matrix components.
        A_xx = dF_dNx ** 2 + lambda_prior
        A_yy = dF_dNy ** 2 + lambda_prior
        A_xy = dF_dNx * dF_dNy

    # Incorporate prior constraints if available.
    if lambda_prior > 0:
        if Nx_prior is not None:
            Nx_prior = Nx_prior.ravel()[valid_mask]
        else:
            Nx_prior = 0
        if Ny_prior is not None:
            Ny_prior = Ny_prior.ravel()[valid_mask]
        else:
            Ny_prior = 0
        Cx += lambda_prior * Nx_prior
        Cy += lambda_prior * Ny_prior

    return valid_indices, A_xx, A_yy, A_xy, Cx, Cy

def build_sparse_lsqr_system_single_image_lambertian(
        dr3_padded, sx, sy, sz, Nz, lambda_prior, Nx_prior, Ny_prior
):
    """
    Build the LSQR system components (contributions to matrix A and vector b)
    for a single image based on the following measurement model:

      Measurement Model:
        For each pixel, the observed brightness (dr3) is modeled as:

          dr3 = s_x * N_x + s_y * N_y + s_z * N_z,

        with the unit-normal constraint:

          N_z = sqrt(1 - N_x^2 - N_y^2).

        In an iterative scheme, N_z is assumed fixed (from a prior or previous iteration),
        and the system is linearized as:

          s_x * N_x + s_y * N_y = dr3 - s_z * N_z.

        This yields, for each pixel:

          A_xx = s_x^2 + lambda_prior,    A_yy = s_y^2 + lambda_prior,
          A_xy = s_x * s_y,
          C_x  = s_x * (dr3 - s_z * N_z) + lambda_prior * (prior for N_x),
          C_y  = s_y * (dr3 - s_z * N_z) + lambda_prior * (prior for N_y).

    Parameters:
      dr3_padded : 2D array
          Padded array of observed brightness (normalized by albedo) for one image.
      sx, sy, sz : 2D arrays
          Padded arrays of sun direction components.
      Nz : 2D array
          Padded array of the z-component of the surface normal (assumed fixed).
      lambda_prior : float
          Regularization parameter.
      Nx_prior, Ny_prior : 2D arrays or None
          Prior estimates for N_x and N_y.

    Returns:
      valid_indices : 1D array of int
          Flattened indices for pixels with valid data.
      A_xx, A_yy, A_xy : 1D arrays
          Contributions to the LSQR matrix.
      Cx, Cy : 1D arrays
          Contributions to the right-hand side vector.
    """
    # Flatten arrays so that each pixel is a single element.
    dr3_k = dr3_padded.ravel()
    sx_k = sx.ravel()
    sy_k = sy.ravel()
    sz_k = sz.ravel()
    del(dr3_padded, sx, sy, sz)

    # Create a mask for valid (non-NaN) data.
    valid_mask = ~np.isnan(dr3_k) & ~np.isnan(sx_k) & ~np.isnan(sy_k) & ~np.isnan(sz_k)
    dr3_k = dr3_k[valid_mask]
    sx_k = sx_k[valid_mask]
    sy_k = sy_k[valid_mask]
    sz_k = sz_k[valid_mask]
    valid_indices = np.where(valid_mask)[0]

    # Compute the residual from the linearized model.
    residual = dr3_k - sz_k * Nz.ravel()[valid_mask]
    del(dr3_k, sz_k, Nz)

    # Compute right-hand side contributions.
    Cx = sx_k * residual
    Cy = sy_k * residual

    # Compute contributions to the LSQR matrix (including regularization).
    A_xx = sx_k ** 2 + lambda_prior
    A_yy = sy_k ** 2 + lambda_prior
    A_xy = sx_k * sy_k  # Off-diagonal contribution.
    del(sx_k, sy_k)

    # Incorporate prior constraints if available.
    if lambda_prior > 0:
        if Nx_prior is not None:
            Nx_prior = Nx_prior.ravel()[valid_mask]
        else:
            Nx_prior = 0
        if Ny_prior is not None:
            Ny_prior = Ny_prior.ravel()[valid_mask]
        else:
            Ny_prior = 0
        Cx += lambda_prior * Nx_prior
        Cy += lambda_prior * Ny_prior

    return valid_indices, A_xx, A_yy, A_xy, Cx, Cy


def get_sparse_lsqr_system_from_images(
        alb_path, dr3_paths, sazim3_paths, salt3_paths, padding=1,
        Nx_prior=None, Ny_prior=None, Nz_prior=None, lambda_prior=0,
        **kwargs
):
    """
    Build the global sparse LSQR system for all valid pixels by accumulating contributions from each image.

    This function loads the albedo and image brightness datasets (dr3, sazim3, salt3) from zarr files,
    computes a global valid pixel mask, and then loops over images to accumulate the contributions.

    Parameters:
      alb_path : str
          Path to the albedo dataset (zarr).
      dr3_paths, sazim3_paths, salt3_paths : str
          Paths to the corresponding zarr datasets.
      padding : int
          Padding size to be applied.
      Nx_prior, Ny_prior, Nz_prior : str or None
          Paths to prior normal estimates (can be .npy or .tif).
      lambda_prior : float
          Regularization parameter.

    Returns:
      A_combined : csr_matrix
          The final global symmetric sparse LSQR matrix.
      b_combined : 1D numpy array
          The final global right-hand side vector.
      global_valid_indices : 1D numpy array
          Flattened indices of valid pixels.
    """
    # Determine a base directory from the albedo path.
    pdir = os.path.dirname(alb_path).split('/')[0]
    print(pdir)

    # Load and pad the albedo.
    alb = zarr.open(alb_path, mode='r')
    alb_padded = np.pad(alb[:], ((padding, padding), (padding, padding)), mode="edge")

    # Initialize valid pixel count.
    dr3 = zarr.open(dr3_paths, mode='r')
    valid_image_count = np.zeros_like(alb_padded, dtype=int)
    for idx in tqdm(range(dr3.shape[0]), desc='Mapping valid pixels'):
        dr3_image = np.pad(dr3[idx], ((padding, padding), (padding, padding)), mode="edge")
        valid_image_count += ~np.isnan(dr3_image)
    global_valid_mask = valid_image_count >= 2
    global_valid_indices = np.where(global_valid_mask.ravel())[0]
    assert len(global_valid_indices) > 0, "No valid pixels found."

    num_valid = len(global_valid_indices)
    A_xx_global = np.zeros(num_valid)
    A_yy_global = np.zeros(num_valid)
    A_xy_global = np.zeros(num_valid)
    Cx_global = np.zeros(num_valid)
    Cy_global = np.zeros(num_valid)

    # Load sun angle datasets.
    sazim3 = zarr.open(sazim3_paths, mode='r')
    salt3 = zarr.open(salt3_paths, mode='r')

    # Load prior normals if provided.
    if Nx_prior is not None:
        Nx_ext = os.path.splitext(Nx_prior)[1]
        print(f"Loading prior normals with extension {Nx_ext}")
        if Nx_ext == '.npy':
            Nx_prior = np.load(Nx_prior)
            Ny_prior = np.load(Ny_prior)
            Nz_prior = np.load(Nz_prior)
        elif Nx_ext == '.tif':
            Nx_prior = xr.open_dataarray(Nx_prior).squeeze().values
            Ny_prior = xr.open_dataarray(Ny_prior).squeeze().values
            Nz_prior = xr.open_dataarray(Nz_prior).squeeze().values
        else:
            print(f"Unknown extension {Nx_ext}. Exiting.")
            exit()
        # Pad prior normals.
        Nx_prior = np.pad(Nx_prior, ((padding, padding), (padding, padding)), mode="edge")
        Ny_prior = np.pad(Ny_prior, ((padding, padding), (padding, padding)), mode="edge")
        Nz_prior = np.pad(Nz_prior, ((padding, padding), (padding, padding)), mode="edge")

    # Use Nz from prior if available; otherwise default to ones.
    Nz = np.ones_like(alb_padded) if Nz_prior is None else Nz_prior

    # Loop over images to accumulate contributions.
    for idx in tqdm(range(dr3.shape[0]), desc='Accumulating A and b'):
        if np.all(np.isnan(dr3[idx, :, :])):
            continue
        # Pad and normalize the current image.
        dr3_padded = np.pad(dr3[idx, :, :], ((padding, padding), (padding, padding)), mode="edge") / alb_padded
        sazim3_padded = np.pad(sazim3[idx, :, :], ((padding, padding), (padding, padding)), mode="edge")
        salt3_padded = np.pad(salt3[idx, :, :], ((padding, padding), (padding, padding)), mode="edge")

        # Compute sun directions.
        sx, sy, sz = compute_sun_directions(salt3_padded, sazim3_padded)
        del (salt3_padded, sazim3_padded)

        # Build the LSQR contributions for this image.
        local_indices, A_xx, A_yy, A_xy, Cx, Cy = build_sparse_lsqr_system_single_image(
            dr3_padded, sx, sy, sz, Nz, lambda_prior, Nx_prior, Ny_prior,
            # photometric_model=photometric_model_lunar_lambertian,
            # photometric_model_deriv=photometric_model_lunar_lambertian_deriv,
            # sun_elevation=salt3_padded, sun_azimuth=sazim3_padded
        )
        del (dr3_padded, sx, sy, sz)

        # Filter local contributions to only globally valid pixels.
        global_filter = np.isin(local_indices, global_valid_indices)
        local_indices_filtered = local_indices[global_filter]
        A_xx_filtered = A_xx[global_filter]
        A_yy_filtered = A_yy[global_filter]
        A_xy_filtered = A_xy[global_filter]
        Cx_filtered = Cx[global_filter]
        Cy_filtered = Cy[global_filter]
        del(A_xx, A_yy, A_xy, Cx, Cy)

        # Map local indices to global indices.
        global_mapping = np.searchsorted(global_valid_indices, local_indices_filtered)

        # Accumulate.
        A_xx_global[global_mapping] += A_xx_filtered
        A_yy_global[global_mapping] += A_yy_filtered
        A_xy_global[global_mapping] += A_xy_filtered
        Cx_global[global_mapping] += Cx_filtered
        Cy_global[global_mapping] += Cy_filtered

        del(A_xx_filtered, A_yy_filtered, A_xy_filtered, Cx_filtered, Cy_filtered,
            local_indices_filtered, global_mapping)
        gc.collect()

    # save global valid indices
    np.save(f"{pdir}global_valid_indices.npy", global_valid_indices)

    # Create diagonal sparse matrices.
    A_xx_sparse = diags(A_xx_global, offsets=0, shape=(num_valid, num_valid), format="csr")
    A_yy_sparse = diags(A_yy_global, offsets=0, shape=(num_valid, num_valid), format="csr")
    save_npz(f"{pdir}A_xx_sparse.npz", A_xx_sparse)
    save_npz(f"{pdir}A_yy_sparse.npz", A_yy_sparse)
    del(A_xx_global, A_yy_global)

    # Create off-diagonal matrix.
    row_indices = np.arange(num_valid)
    col_indices = np.arange(num_valid) + num_valid
    A_xy_sparse = csr_matrix((A_xy_global, (row_indices, col_indices)),
                             shape=(2 * num_valid, 2 * num_valid))
    # Symmetrize by adding the transpose.
    A_xy_sparse = A_xy_sparse + A_xy_sparse.transpose()
    save_npz(f"{pdir}A_xy_sparse.npz", A_xy_sparse)
    del(A_xy_global)

    # Combine b contributions.
    b_combined = np.concatenate([Cx_global, Cy_global])
    np.save(f"{pdir}b_combined.npy", b_combined)
    del(Cx_global, Cy_global)
    gc.collect()

    print(f"A_xx_sparse: {A_xx_sparse.shape}, nnz={A_xx_sparse.nnz}")
    print(f"A_yy_sparse: {A_yy_sparse.shape}, nnz={A_yy_sparse.nnz}")
    print(f"A_xy_sparse_sym: {A_xy_sparse.shape}, nnz={A_xy_sparse.nnz}")

    # Form the final global LSQR matrix.
    A_combined = block_diag([A_xx_sparse, A_yy_sparse], format="csr")
    A_combined += A_xy_sparse
    print(f"A_combined: {A_combined.shape}, nnz={A_combined.nnz}")
    print(f"b_combined: {b_combined.shape}")

    return A_combined, b_combined, global_valid_indices


def save_contributions_to_disk(output_dir, image_id, contributions):
    """
    Save per-image LSQR contributions to disk in compressed format.

    Parameters:
      output_dir : str
          Directory to save the file.
      image_id : str or int
          Unique identifier for the image.
      contributions : dict
          Dictionary containing keys:
          valid_indices, A_diag_x, A_diag_y, A_off_diag, b_x, b_y.
    """
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, f"{image_id}_contributions.npz")
    np.savez_compressed(
        file_path,
        valid_indices=contributions.get("valid_indices"),
        A_diag_x=contributions.get("A_diag_x"),
        A_diag_y=contributions.get("A_diag_y"),
        A_off_diag=contributions.get("A_off_diag"),
        b_x=contributions.get("b_x"),
        b_y=contributions.get("b_y")
    )


def load_contributions(output_dir, image_ids):
    """
    Load saved per-image contributions and accumulate them.

    Parameters:
      output_dir : str
          Directory where contributions are stored.
      image_ids : list
          List of image identifiers.

    Returns:
      accumulated : dict
          Dictionary with keys: valid_indices, A_diag_x, A_diag_y, A_off_diag, b_x, b_y.
    """
    accumulated = {
        "valid_indices": [],
        "A_diag_x": [],
        "A_diag_y": [],
        "A_off_diag": [],
        "b_x": [],
        "b_y": [],
    }
    for image_id in tqdm(image_ids, desc="Loading image contributions"):
        file_path = os.path.join(output_dir, f"{image_id}_contributions.npz")
        try:
            with np.load(file_path) as data:
                if not all(
                        key in data for key in ["valid_indices", "A_diag_x", "A_diag_y", "A_off_diag", "b_x", "b_y"]):
                    continue
                accumulated["valid_indices"].extend(data["valid_indices"])
                accumulated["A_diag_x"].extend(data["A_diag_x"])
                accumulated["A_diag_y"].extend(data["A_diag_y"])
                accumulated["A_off_diag"].extend(data["A_off_diag"])
                accumulated["b_x"].extend(data["b_x"])
                accumulated["b_y"].extend(data["b_y"])
        except Exception as e:
            print(f"Error loading file {file_path}: {e}")
            continue
    return accumulated


def compute_image_contribution_to_A_b(dr3, sazim3, salt3, valid_pixels, padding=1,
                                      Nz_prior=None, output_dir=None, image_id=None):
    """
    Compute the contributions from a single image to the LSQR system.

    The measurement model is:
      dr3 = s_x * N_x + s_y * N_y + s_z * N_z  =>  s_x * N_x + s_y * N_y = dr3 - s_z * N_z.

    Parameters:
      dr3, sazim3, salt3 : 2D arrays
          Image brightness and sun angles.
      valid_pixels : 1D array
          Indices of valid pixels in the flattened grid.
      padding : int
          Padding size.
      Nz_prior : 2D array or None
          Prior for N_z; if None, defaults to ones.
      output_dir : str or None
          Directory to save the contributions.
      image_id : str or None
          Unique image identifier.

    Returns:
      None. The contributions are saved to disk.
    """
    # Pad the arrays.
    dr3 = np.pad(dr3, ((padding, padding), (padding, padding)), mode="edge")
    dr3 = dr3.ravel()[valid_pixels]
    valid_data_mask = ~np.isnan(dr3)
    if np.count_nonzero(valid_data_mask) == 0:
        print(f"# Found 0 valid elements in dr3 for {image_id}. Skipping.")
        file_path = os.path.join(output_dir, f"{image_id}_contributions.npz")
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        np.savez(file_path)
        return None
    sazim3 = np.pad(sazim3, ((padding, padding), (padding, padding)), mode="edge")
    salt3 = np.pad(salt3, ((padding, padding), (padding, padding)), mode="edge")

    # Compute sun directions.
    sx, sy, sz = compute_sun_directions(salt3, sazim3)
    del (salt3, sazim3)

    # Extract valid pixels.
    sx = sx.ravel()[valid_pixels]
    sy = sy.ravel()[valid_pixels]
    sz = sz.ravel()[valid_pixels]
    valid_data_mask = ~np.isnan(dr3) & ~np.isnan(sx) & ~np.isnan(sy) & ~np.isnan(sz)
    if np.count_nonzero(valid_data_mask) == 0:
        print(f"# Found 0 valid elements for {image_id}. Skipping.")
        file_path = os.path.join(output_dir, f"{image_id}_contributions.npz")
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        np.savez(file_path)
        return None
    dr3 = dr3[valid_data_mask]
    sx = sx[valid_data_mask]
    sy = sy[valid_data_mask]
    sz = sz[valid_data_mask]
    if Nz_prior is not None:
        Nz = np.pad(Nz_prior, ((padding, padding), (padding, padding)), mode="edge")
        Nz = Nz.ravel()[valid_pixels][valid_data_mask]
    else:
        Nz = np.ones(len(valid_pixels[valid_data_mask]))

    # Compute residuals.
    residual = dr3 - sz * Nz
    # Compute contributions (using the same positive sign as in the global system).
    valid_indices = valid_pixels[valid_data_mask]
    A_diag_x = sx ** 2
    A_diag_y = sy ** 2
    A_off_diag = sx * sy
    b_x = sx * residual
    b_y = sy * residual

    contributions = {
        "valid_indices": valid_indices,
        "A_diag_x": A_diag_x,
        "A_diag_y": A_diag_y,
        "A_off_diag": A_off_diag,
        "b_x": b_x,
        "b_y": b_y
    }

    if output_dir is not None and image_id is not None:
        save_contributions_to_disk(output_dir, image_id, contributions)
    else:
        print(f"# Skipping saving contributions because output_dir ({output_dir}) or image_id ({image_id}) is None.")
    return None


def transform_contributions(accumulated, num_valid_pixels, valid_pixels):
    """
    Transform accumulated per-image contributions into sparse matrices and dense vectors.

    Parameters:
      accumulated : dict
          Dictionary with keys: valid_indices, A_diag_x, A_diag_y, A_off_diag, b_x, b_y.
      num_valid_pixels : int
          Number of global valid pixels.
      valid_pixels : 1D array
          Sorted array of global valid pixel indices.

    Returns:
      A_combined : csr_matrix
          Combined sparse matrix.
      b_x_sparse, b_y_sparse : 1D numpy arrays
          Dense vectors for the b contributions.
    """
    global_indices = np.array(accumulated['valid_indices'])
    valid_pixels = np.unique(valid_pixels)

    idx = np.searchsorted(valid_pixels, global_indices)
    valid_mask = (idx < len(valid_pixels)) & (valid_pixels[idx] == global_indices)
    mapped_indices = np.full(global_indices.shape, -1, dtype=np.int32)
    mapped_indices[valid_mask] = np.arange(len(valid_pixels))[idx[valid_mask]]
    valid_mapped_indices = mapped_indices[mapped_indices != -1]
    if len(valid_mapped_indices) == 0:
        print("No valid mapped indices found. Returning None.")
        return None, None, None

    A_diag_x_sparse = coo_matrix(
        (accumulated['A_diag_x'], (valid_mapped_indices, valid_mapped_indices)),
        shape=(num_valid_pixels * 2, num_valid_pixels * 2)
    ).tocsr()
    accumulated['A_diag_x'] = None
    A_diag_y_sparse = coo_matrix(
        (accumulated['A_diag_y'], (num_valid_pixels + valid_mapped_indices, num_valid_pixels + valid_mapped_indices)),
        shape=(num_valid_pixels * 2, num_valid_pixels * 2)
    ).tocsr()
    accumulated['A_diag_y'] = None
    A_off_diag_sparse = coo_matrix(
        (accumulated['A_off_diag'], (valid_mapped_indices, num_valid_pixels + valid_mapped_indices)),
        shape=(num_valid_pixels * 2, num_valid_pixels * 2)
    ).tocsr()
    accumulated['A_off_diag'] = None
    A_combined = A_diag_x_sparse + A_diag_y_sparse + A_off_diag_sparse

    b_x_sparse = coo_matrix(
        (accumulated['b_x'], (valid_mapped_indices, np.zeros_like(valid_mapped_indices))),
        shape=(num_valid_pixels, 1)
    ).toarray().flatten()
    b_y_sparse = coo_matrix(
        (accumulated['b_y'], (valid_mapped_indices, np.zeros_like(valid_mapped_indices))),
        shape=(num_valid_pixels, 1)
    ).toarray().flatten()
    return A_combined, b_x_sparse, b_y_sparse


def exclude_contributions(A, b, A_combined, b_x_sparse, b_y_sparse, num_valid_pixels):
    """
    Remove a single image's contributions from the global LSQR system.

    Parameters:
      A : csr_matrix
          Global LSQR matrix.
      b : 1D numpy array
          Global right-hand side vector.
      A_combined : csr_matrix
          Sparse matrix of the image's contributions.
      b_x_sparse, b_y_sparse : 1D arrays
          Dense vectors for the image's b contributions.
      num_valid_pixels : int
          Number of valid pixels.

    Returns:
      Updated A and b with the image's contributions subtracted.
    """
    A -= A_combined
    b[:num_valid_pixels] -= b_x_sparse
    b[num_valid_pixels:] -= b_y_sparse
    return A, b


def add_contributions(A, b, A_combined, b_x_sparse, b_y_sparse, num_valid_pixels):
    """
    Add a single image's contributions back to the global LSQR system.

    Parameters:
      A : csr_matrix
          Global LSQR matrix.
      b : 1D numpy array
          Global right-hand side vector.
      A_combined : csr_matrix
          Sparse matrix of the image's contributions.
      b_x_sparse, b_y_sparse : 1D arrays
          Dense vectors for the image's b contributions.
      num_valid_pixels : int
          Number of valid pixels.

    Returns:
      Updated A and b with the image's contributions added.
    """
    A += A_combined
    b[:num_valid_pixels] += b_x_sparse
    b[num_valid_pixels:] += b_y_sparse
    return A, b


# =====================================================================
# Normal Solving and Visualization Functions
# =====================================================================

def solve_normals_with_checkpoint(
        A_path, b_path, valid_pixels, reference_grid, dr3_shape, Nx_priori, Ny_priori,
        padding=1, output_dir="checkpoints/", pdir=None,
):
    """
    Solve for surface normals using the LSQR system and save checkpoint files.

    If checkpoint files exist, the function loads them; otherwise, it solves for the normals,
    reassigns geospatial coordinates, reprojects to match the reference grid, and saves the results.

    Parameters:
      A_path : str
          Path to the sparse LSQR matrix file.
      b_path : str
          Path to the right-hand side vector file.
      valid_pixels : 1D array
          Global valid pixel indices.
      reference_grid : xarray DataArray
          Reference grid (e.g. a DEM) with geospatial coordinates.
      dr3_shape : tuple
          Shape of the dr3 array (nrows, ncols, [nimg]).
      padding : int
          Padding size used.
      output_dir : str
          Directory for saving checkpoint outputs.
      pdir : str or None
          Directory prefix for prior files.

    Returns:
      Paths to the saved Nx, Ny, Nz files and uncertainty arrays (if computed).
    """
    Nx_file = os.path.join(output_dir, "Nx.tif")
    Ny_file = os.path.join(output_dir, "Ny.tif")
    Nz_file = os.path.join(output_dir, "Nz.tif")
    Nx_unc_file = os.path.join(output_dir, "Nx_unc.npy")
    Ny_unc_file = os.path.join(output_dir, "Ny_unc.npy")
    Nz_unc_file = os.path.join(output_dir, "Nz_unc.npy")

    if all(os.path.exists(f) for f in [Nx_file, Ny_file, Nz_file]):
        print("- Loading precomputed normals and uncertainties.")
        Nx_unc = None
        Ny_unc = None
        Nz_unc = None
    else:
        print("- Solving for normals and uncertainties.")
        A = load_npz(A_path)
        b = np.load(b_path)
        Nx, Ny, Nz, Nx_unc, Ny_unc, Nz_unc = solve_and_visualize_normals(A, b, valid_pixels, dr3_shape=dr3_shape,
                                                                         pdir=pdir, Nx_priori_path=Nx_priori,
                                                                         Ny_priori_path=Ny_priori, padding=padding,
                                                                         show=False)
        Nx = reassign_normals_with_coords(Nx, reference_grid, Nx_name='Nx')
        Ny = reassign_normals_with_coords(Ny, reference_grid, Nx_name='Ny')
        Nz = reassign_normals_with_coords(Nz, reference_grid, Nx_name='Nz')
        Nx = Nx.rio.reproject_match(reference_grid, resampling=Resampling.cubic_spline)
        Ny = Ny.rio.reproject_match(reference_grid, resampling=Resampling.cubic_spline)
        Nz = Nz.rio.reproject_match(reference_grid, resampling=Resampling.cubic_spline)
        os.makedirs(output_dir, exist_ok=True)
        Nx.rio.to_raster(Nx_file)
        Ny.rio.to_raster(Ny_file)
        Nz.rio.to_raster(Nz_file)
        if Nx_unc is not None:
            np.save(Nx_unc_file, Nx_unc)
            np.save(Ny_unc_file, Ny_unc)
            np.save(Nz_unc_file, Nz_unc)
        # exit()

    return Nx_file, Ny_file, Nz_file, Nx_unc, Ny_unc, Nz_unc


def solve_and_visualize_normals(A, b, valid_pixels, dr3_shape, pdir, Nx_priori_path, Ny_priori_path, padding=1,
                                show=False):
    """
    Solve the LSQR system for surface normals and optionally visualize the results.

    This function uses a diagonal preconditioner and a conjugate gradient solver to obtain
    N_x and N_y for the valid pixels. N_z is then computed to enforce unit length.

    Parameters:
      A : csr_matrix
          The global LSQR matrix.
      b : 1D numpy array
          The global right-hand side vector.
      valid_pixels : 1D array
          Indices of valid pixels.
      dr3_shape : tuple
          Shape of the dr3 array (nrows, ncols, [nimg]).
      pdir : str
          Directory prefix for prior normals.
      padding : int
          Padding size.
      show : bool
          If True, plots the computed normals.

    Returns:
      Nx, Ny, Nz : 2D arrays of surface normal components.
      Nx_uncertainty, Ny_uncertainty, Nz_uncertainty : 2D arrays or None.
    """
    try:
        nrows, ncols, _ = dr3_shape
    except:
        nrows, ncols = dr3_shape
    nrows_padded = nrows + 2 * padding
    ncols_padded = ncols + 2 * padding
    num_valid_pixels = len(valid_pixels)

    # Load prior normals.
    try:
        Nx_priori_path = xr.open_dataarray(Nx_priori_path).squeeze().values
        Ny_priori_path = xr.open_dataarray(Ny_priori_path).squeeze().values
    except:
        Nx_priori_path = np.load(Nx_priori_path)
        Ny_priori_path = np.load(Ny_priori_path)

    Nx_priori_padded = np.pad(Nx_priori_path, ((padding, padding), (padding, padding)), mode="edge")
    Ny_priori_padded = np.pad(Ny_priori_path, ((padding, padding), (padding, padding)), mode="edge")

    initial_guess = np.concatenate([Nx_priori_padded.ravel()[valid_pixels],
                                    Ny_priori_padded.ravel()[valid_pixels]])
    # del (Nx_priori_path, Nx_priori_padded, Ny_priori_path, Ny_priori_padded)

    start = time.time()
    M_inv = diags(1.0 / A.diagonal(), format="csr")
    preconditioner = LinearOperator(A.shape, matvec=M_inv.dot)
    precond_time = round(time.time() - start, 2)
    print(f"Preconditioner creation time: {precond_time}s")

    def convergence_callback(xk):
        residual = np.linalg.norm(b - A @ xk)
        print(residual)

    start = time.time()
    x_cg, info_cg = cg(A, b, x0=initial_guess, M=preconditioner, tol=1e-5, callback=convergence_callback)
    cg_time = round(time.time() - start, 2)
    print(f"CG time: {cg_time}s | Solution shape: {x_cg.shape} | Convergence info: {info_cg}")

    # Map solution back to the full padded grid.
    # Nx = np.full((nrows_padded * ncols_padded), np.nan)
    # Ny = np.full((nrows_padded * ncols_padded), np.nan)
    Nx = Nx_priori_padded.ravel()
    Ny = Ny_priori_padded.ravel()
    Nx[valid_pixels] += x_cg[:num_valid_pixels]
    Ny[valid_pixels] += x_cg[num_valid_pixels:]
    Nx = Nx.reshape((nrows_padded, ncols_padded))
    Ny = Ny.reshape((nrows_padded, ncols_padded))

    # Compute N_z to enforce unit normal condition.
    Nz = np.sqrt(np.clip(1 - Nx ** 2 - Ny ** 2, 0, 1))

    if True or show:
        plot_normals_and_uncertainties(Nx, Ny, Nz)

    # (Optional) Compute uncertainties here if needed.
    Nx_uncertainty = None
    Ny_uncertainty = None
    Nz_uncertainty = None

    # Remove padding.
    Nx = Nx[padding:-padding, padding:-padding]
    Ny = Ny[padding:-padding, padding:-padding]
    Nz = Nz[padding:-padding, padding:-padding]

    return Nx, Ny, Nz, Nx_uncertainty, Ny_uncertainty, Nz_uncertainty



# =====================================================================
# Additional Normal Estimation Functions (Legacy / Alternative)
# =====================================================================

def normals_from_images_old(alb, dr3, sazim3, salt3, max_iter=100, tol=1e-4, padding=1):
    """
    Compute surface normals using an iterative LS system constructed from image brightness.

    This legacy method iteratively accumulates contributions from multiple images and updates
    the normals until convergence.

    Parameters:
      alb : 2D array
          Mean albedo.
      dr3 : 3D array (nrows, ncols, nimg)
          Pixel brightness values.
      sazim3, salt3 : 3D arrays
          Sun azimuth and altitude.
      max_iter : int
          Maximum number of iterations.
      tol : float
          Convergence tolerance.
      padding : int
          Padding size.

    Returns:
      Nx, Ny, Nz : 2D arrays of surface normals.
    """
    dr3_padded = np.pad(dr3 / alb[:, :, np.newaxis], ((padding, padding), (padding, padding), (0, 0)), mode="edge")
    sazim3_padded = np.pad(sazim3, ((padding, padding), (padding, padding), (0, 0)), mode="edge")
    salt3_padded = np.pad(salt3, ((padding, padding), (padding, padding), (0, 0)), mode="edge")
    alb_padded = np.pad(alb, ((padding, padding), (padding, padding)), mode="edge")

    nrows_padded, ncols_padded, nimg = dr3_padded.shape
    num_pixels = nrows_padded * ncols_padded

    sthe = (90 - salt3_padded) * np.pi / 180
    sphi = sazim3_padded * np.pi / 180
    sx = np.sin(sthe) * np.cos(sphi)
    sy = np.sin(sthe) * np.sin(sphi)
    sz = np.cos(sthe)

    valid_mask = np.count_nonzero(~np.isnan(dr3_padded), axis=2) >= 2
    valid_pixels = np.where(valid_mask.ravel())[0]
    num_valid_pixels = len(valid_pixels)

    Nz = np.ones((nrows_padded, ncols_padded))
    for i in tqdm(range(max_iter)):
        Nz_old = Nz.copy()
        Cx_data = np.zeros(num_valid_pixels)
        Cy_data = np.zeros(num_valid_pixels)
        A_data_xx = np.zeros(num_valid_pixels)
        A_data_yy = np.zeros(num_valid_pixels)
        A_data_xy = np.zeros(num_valid_pixels)

        for k in range(nimg):
            dr3_k = dr3_padded[:, :, k].ravel()[valid_pixels]
            sx_k = sx[:, :, k].ravel()[valid_pixels]
            sy_k = sy[:, :, k].ravel()[valid_pixels]
            sz_k = sz[:, :, k].ravel()[valid_pixels]
            valid_data_mask = ~np.isnan(dr3_k) & ~np.isnan(sx_k) & ~np.isnan(sy_k) & ~np.isnan(sz_k)
            if np.sum(valid_data_mask) < 2:
                continue
            dr3_k = dr3_k[valid_data_mask]
            sx_k = sx_k[valid_data_mask]
            sy_k = sy_k[valid_data_mask]
            sz_k = sz_k[valid_data_mask]
            residual = dr3_k - sz_k * Nz.ravel()[valid_pixels][valid_data_mask]
            Cx_data[valid_data_mask] += sx_k * residual
            Cy_data[valid_data_mask] += sy_k * residual
            A_data_xx[valid_data_mask] += sx_k ** 2
            A_data_yy[valid_data_mask] += sy_k ** 2
            A_data_xy[valid_data_mask] += sx_k * sy_k

        A_xx = diags(A_data_xx)
        A_yy = diags(A_data_yy)
        A_xy = diags(A_data_xy)
        A = block_diag((A_xx, A_yy), format="csc")
        b = np.concatenate([Cx_data, Cy_data])
        solution = lsqr(A, b, atol=tol, btol=tol, show=True)[0]
        Nx_valid = solution[:num_valid_pixels]
        Ny_valid = solution[num_valid_pixels:]
        Nx = np.full(num_pixels, np.nan)
        Ny = np.full(num_pixels, np.nan)
        Nx[valid_pixels] = Nx_valid
        Ny[valid_pixels] = Ny_valid
        Nx = Nx.reshape((nrows_padded, ncols_padded))
        Ny = Ny.reshape((nrows_padded, ncols_padded))
        Nz = np.sqrt(np.clip(1 - Nx ** 2 - Ny ** 2, 0, 1))
        fig, axes = plt.subplots(1, 3)
        axes[0].imshow(Nx)
        axes[1].imshow(Ny)
        axes[2].imshow(Nz)
        plt.show()
        rms_diff = np.sqrt(np.nanmean((Nz - Nz_old) ** 2))
        print(f"Iteration {i + 1}: RMS difference in Nz = {rms_diff:.4f}")
        if rms_diff < tol:
            break
    Nx = Nx[padding:-padding, padding:-padding]
    Ny = Ny[padding:-padding, padding:-padding]
    Nz = Nz[padding:-padding, padding:-padding]
    return Nx, Ny, Nz


def normals_from_2_images(alb, dr3, sazim3, salt3, max_iter=100, tol=1e-4, padding=1):
    """
    Compute surface normals from two images using a simple iterative method.

    Parameters:
      alb : 2D array
          Mean albedo.
      dr3 : 3D array (nrows, ncols, nimg)
          Pixel brightness values.
      sazim3, salt3 : 3D arrays
          Sun azimuth and altitude.
      max_iter : int
          Maximum number of iterations.
      tol : float
          Convergence tolerance.
      padding : int
          Padding size.

    Returns:
      Nx, Ny, Nz : 2D arrays of surface normals.
      h : 2D array
          Hillshade image computed from the normals.
    """
    dr3_padded = np.pad(dr3 / alb[:, :, np.newaxis], ((padding, padding), (padding, padding), (0, 0)), mode="edge")
    sazim3_padded = np.pad(sazim3, ((padding, padding), (padding, padding), (0, 0)), mode="edge")
    salt3_padded = np.pad(salt3, ((padding, padding), (padding, padding), (0, 0)), mode="edge")
    alb_padded = np.pad(alb, ((padding, padding), (padding, padding)), mode="edge")

    fig, axes = plt.subplots(1, 2, sharey=True)
    cmap = plt.cm.Greys
    im1 = axes[0].imshow(dr3_padded[:, :, 0], cmap=cmap)
    im2 = axes[1].imshow(dr3_padded[:, :, 1], cmap=cmap)
    fig.colorbar(im1, ax=axes, orientation='horizontal', fraction=0.05, pad=0.1)
    fig.suptitle("Input hillshades", fontsize=16)
    for ax in axes:
        ax.set_title("")
    plt.show()

    nrows_padded, ncols_padded, nimg = dr3_padded.shape
    sthe = (90 - salt3_padded) * np.pi / 180
    sphi = sazim3_padded * np.pi / 180
    sx = np.sin(sthe) * np.cos(sphi)
    sy = np.sin(sthe) * np.sin(sphi)
    sz = np.cos(sthe)

    Nz = np.ones((nrows_padded, ncols_padded))
    for i in tqdm(range(max_iter)):
        Nz_old = Nz.copy()
        Nx = (dr3_padded[:, :, 0]
              - sy[:, :, 0] * dr3_padded[:, :, 1] / sy[:, :, 1]
              + sy[:, :, 0] * sz[:, :, 1] * Nz / sy[:, :, 1]
              - sz[:, :, 0] * Nz) / (sx[:, :, 0] - sy[:, :, 0] * sx[:, :, 1] / sy[:, :, 1])
        Ny = (dr3_padded[:, :, 1] - sx[:, :, 1] * Nx - sz[:, :, 1] * Nz) / sy[:, :, 1]
        Nz = np.sqrt(np.clip(1 - Nx ** 2 - Ny ** 2, 0, 1))
        fig, axes = plt.subplots(1, 3, sharey=True)
        cmap = plt.cm.viridis
        im1 = axes[0].imshow(Nx, cmap=cmap)
        im2 = axes[1].imshow(Ny, cmap=cmap)
        im3 = axes[2].imshow(Nz, cmap=cmap)
        fig.colorbar(im3, ax=axes, orientation='horizontal', fraction=0.05, pad=0.1)
        fig.suptitle("Estimated Surface Normals (simple method)", fontsize=16)
        for ax in axes:
            ax.set_title("")
        plt.show()
        exit()
        rms_diff = np.sqrt(np.nanmean((Nz - Nz_old) ** 2))
        print(f"Iteration {i + 1}: RMS difference in Nz = {rms_diff:.4f}")
        if rms_diff < tol:
            print(f"Converged after {i + 1} iterations with RMS difference = {rms_diff:.4f}")
            break
        elif np.isnan(rms_diff):
            print("* RMS is NaN. Exiting.")
            exit()
    h_padded = (sx[:, :, 0] * Nx + sy[:, :, 0] * Ny + sz[:, :, 0] * Nz) * alb_padded
    Nx = Nx[padding:-padding, padding:-padding]
    Ny = Ny[padding:-padding, padding:-padding]
    Nz = Nz[padding:-padding, padding:-padding]
    h = h_padded[padding:-padding, padding:-padding]
    return Nx, Ny, Nz, h
