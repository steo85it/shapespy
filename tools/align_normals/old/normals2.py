import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from tqdm import tqdm
from xrspatial import slope, aspect
from scipy.sparse import csc_matrix, diags, block_diag, vstack, coo_matrix
from scipy.sparse.linalg import lsqr

from sfs.processing.sfs_pipeline_tools import rms_robust
from tools.io_utils import load_dem_geotiff
from tools.normals import plot_normals_and_uncertainties


# from line_profiler_pycharm import profile

def normals_from_images_normalized(alb, dr3, sazim3, salt3, max_iter=100, tol=1e-4, padding=1,
                        Nx_prior=None, Ny_prior=None, Nz_prior=None, lambda_prior=0):
    """
    Calculate surface normals (Nx, Ny, Nz) and hillshade (h) from image brightness, albedo, and sun angles
    using sparse matrices for efficiency, with optional regularization to keep normals close to a priori values.

    Parameters:
    - alb: Mean albedo (scalar or array of shape (nrows, ncols))
    - dr3: Pixel brightness (3D array of shape (nrows, ncols, nimg))
    - sazim3: Sun azimuth (3D array of shape (nrows, ncols, nimg))
    - salt3: Sun altitude (3D array of shape (nrows, ncols, nimg))
    - max_iter: Maximum number of iterations for normal refinement
    - tol: Convergence tolerance
    - padding: Number of pixels to pad around the input arrays
    - Nx_prior, Ny_prior, Nz_prior: Initial a priori normals (optional)
    - lambda_prior: Regularization weight for a priori normals

    Returns:
    - Nx, Ny, Nz: Surface normal components with original dimensions
    """

    # Pad arrays
    dr3_padded = np.pad(dr3 / alb[:, :, np.newaxis], ((padding, padding), (padding, padding), (0, 0)), mode="edge")
    sazim3_padded = np.pad(sazim3, ((padding, padding), (padding, padding), (0, 0)), mode="edge")
    salt3_padded = np.pad(salt3, ((padding, padding), (padding, padding), (0, 0)), mode="edge")
    alb_padded = np.pad(alb, ((padding, padding), (padding, padding)), mode="edge")

    nrows_padded, ncols_padded, nimg = dr3_padded.shape
    num_pixels = nrows_padded * ncols_padded

    # Convert sun angles to direction vectors
    sthe = (90 - salt3_padded) * np.pi / 180
    sphi = sazim3_padded * np.pi / 180
    sx = np.sin(sthe) * np.cos(sphi)
    sy = np.sin(sthe) * np.sin(sphi)
    sz = np.cos(sthe)

    if Nx_prior is not None:
        Nx_prior = np.pad(Nx_prior, ((padding, padding), (padding, padding)), mode="edge")
        Nx_prior = np.where(np.isnan(Nx_prior), 0, Nx_prior)  # Replace NaNs with 0
    else:
        Nx_prior = np.zeros((nrows_padded, ncols_padded))  # Default to 0

    if Ny_prior is not None:
        Ny_prior = np.pad(Ny_prior, ((padding, padding), (padding, padding)), mode="edge")
        Ny_prior = np.where(np.isnan(Ny_prior), 0, Ny_prior)  # Replace NaNs with 0
    else:
        Ny_prior = np.zeros((nrows_padded, ncols_padded))  # Default to 0

    if Nz_prior is not None:
        Nz = np.pad(Nz_prior, ((padding, padding), (padding, padding)), mode="edge")
        Nz = np.where(np.isnan(Nz), 1, Nz)  # Replace NaNs with 1
    else:
        Nz = np.ones((nrows_padded, ncols_padded))  # Default to 1

    # plot a priori
    plot_normals_and_uncertainties(Nx_prior, Ny_prior, Nz)

    # Valid pixel mask
    valid_mask = np.count_nonzero(~np.isnan(dr3_padded), axis=2) >= 2

    valid_pixels = np.where(valid_mask.ravel())[0]
    num_valid_pixels = len(valid_pixels)

    for i in tqdm(range(max_iter)):
        Nz_old = Nz.copy()

        # Initialize sparse accumulators
        Cx_data, Cy_data = np.zeros(num_valid_pixels), np.zeros(num_valid_pixels)
        A_data_xx, A_data_yy, A_data_xy = np.zeros(num_valid_pixels), np.zeros(num_valid_pixels), np.zeros(
            num_valid_pixels)

        # Loop over images to accumulate system components
        for k in range(nimg):
            dr3_k = dr3_padded[:, :, k].ravel()[valid_pixels]
            sx_k, sy_k, sz_k = sx[:, :, k].ravel()[valid_pixels], sy[:, :, k].ravel()[valid_pixels], \
            sz[:, :, k].ravel()[valid_pixels]

            # Skip pixels with NaN values in any required data
            valid_data_mask = ~np.isnan(dr3_k) & ~np.isnan(sx_k) & ~np.isnan(sy_k) & ~np.isnan(sz_k)

            # Filter valid data for the current image
            dr3_k, sx_k, sy_k, sz_k = dr3_k[valid_data_mask], sx_k[valid_data_mask], sy_k[valid_data_mask], sz_k[
                valid_data_mask]

            # Accumulate Cx, Cy, and matrix components based on current Nz
            residual = dr3_k - sz_k * Nz.ravel()[valid_pixels][valid_data_mask]
            Cx_data[valid_data_mask] += sx_k * residual
            Cy_data[valid_data_mask] += sy_k * residual
            A_data_xx[valid_data_mask] += sx_k ** 2
            A_data_yy[valid_data_mask] += sy_k ** 2
            A_data_xy[valid_data_mask] += sx_k * sy_k

        # Regularization term for Nx and Ny if prior normals are given (only at valid/covered pixels)
        if lambda_prior > 0:
            A_data_xx += lambda_prior
            A_data_yy += lambda_prior
            Cx_data += lambda_prior * (Nx_prior.ravel()[valid_pixels] if Nx_prior is not None else 0)
            Cy_data += lambda_prior * (Ny_prior.ravel()[valid_pixels] if Ny_prior is not None else 0)

        # Construct sparse matrix A and RHS vector b
        A_xx, A_yy, A_xy = diags(A_data_xx), diags(A_data_yy), diags(A_data_xy)
        A = block_diag((A_xx, A_yy), format="csc")
        b = np.concatenate([Cx_data, Cy_data])

        # Solve for Nx and Ny
        solution = lsqr(A, b, atol=tol, btol=tol, show=True)[0]
        Nx_valid = solution[:num_valid_pixels]
        Ny_valid = solution[num_valid_pixels:]

        # Initialize Nx and Ny arrays with NaNs for the entire padded grid and assign solved values to valid pixels
        Nx, Ny = np.full(num_pixels, np.nan), np.full(num_pixels, np.nan)
        Nx[valid_pixels] = Nx_valid
        Ny[valid_pixels] = Ny_valid
        Nx = Nx.reshape((nrows_padded, ncols_padded))
        Ny = Ny.reshape((nrows_padded, ncols_padded))

        # Update Nz to maintain unit length
        Nz = np.sqrt(np.clip(1 - Nx ** 2 - Ny ** 2, 0, 1))

        plot_normals_and_uncertainties(Nx, Ny, Nz)

        # Convergence check
        rms_diff = np.sqrt(np.nanmean((Nz - Nz_old) ** 2))
        print(f"Iteration {i + 1}: RMS difference in Nz = {rms_diff:.4f}")
        if rms_diff < tol:
            break

    # Assuming Nx, Ny, Nz have been computed
    Nx_uncertainty, Ny_uncertainty, Nz_uncertainty = compute_normals_uncertainties(
        Nx, Ny, Nz, A, num_valid_pixels, valid_pixels, nrows_padded, ncols_padded
    )

    plot_normals_and_uncertainties(Nx, Ny, Nz, Nx_uncertainty, Ny_uncertainty, Nz_uncertainty)

    # Remove padding to return results in original dimensions
    Nx = Nx[padding:-padding, padding:-padding]
    Ny = Ny[padding:-padding, padding:-padding]
    Nz = Nz[padding:-padding, padding:-padding]
    Nx_uncertainty = Nx_uncertainty[padding:-padding, padding:-padding]
    Ny_uncertainty = Ny_uncertainty[padding:-padding, padding:-padding]
    Nz_uncertainty = Nz_uncertainty[padding:-padding, padding:-padding]

    return Nx, Ny, Nz, Nx_uncertainty, Ny_uncertainty, Nz_uncertainty


def normals_from_images(
    alb, dr3, sazim3, salt3, max_iter=100, tol=1e-4, padding=1,
    Nx_prior=None, Ny_prior=None, Nz_prior=None,
    lambda_prior=0, lambda_norm=1e-3
):
    """
    Calculate surface normals (Nx, Ny, Nz) with LSQR, incorporating normalization and prior constraints.

    Parameters:
    - alb: Albedo (scalar or array of shape (nrows, ncols)).
    - dr3: Pixel brightness (3D array of shape (nrows, ncols, nimg)).
    - sazim3: Sun azimuth (3D array of shape (nrows, ncols, nimg)).
    - salt3: Sun altitude (3D array of shape (nrows, ncols, nimg)).
    - max_iter: Maximum number of iterations for refinement.
    - tol: Convergence tolerance for the LSQR solver.
    - padding: Number of pixels to pad around the input arrays.
    - Nx_prior, Ny_prior, Nz_prior: Initial priors for surface normals.
    - lambda_prior: Regularization weight for prior constraints.
    - lambda_norm: Regularization weight for the normalization constraint.

    Returns:
    - Nx, Ny, Nz: Surface normal components with original dimensions.
    """

    # Pad arrays
    dr3_padded = np.pad(dr3 / alb[:, :, np.newaxis], ((padding, padding), (padding, padding), (0, 0)), mode="edge")
    sazim3_padded = np.pad(sazim3, ((padding, padding), (padding, padding), (0, 0)), mode="edge")
    salt3_padded = np.pad(salt3, ((padding, padding), (padding, padding), (0, 0)), mode="edge")

    nrows_padded, ncols_padded, nimg = dr3_padded.shape
    num_pixels = nrows_padded * ncols_padded

    # Compute sun direction vectors
    print("norm from imgs", salt3_padded.shape, sazim3_padded.shape)
    sthe = (90 - salt3_padded) * np.pi / 180
    sphi = sazim3_padded * np.pi / 180
    sx = np.sin(sthe) * np.cos(sphi)
    sy = np.sin(sthe) * np.sin(sphi)
    sz = np.cos(sthe)

    # Valid pixel mask
    valid_mask = np.count_nonzero(~np.isnan(dr3_padded), axis=2) >= 2
    valid_pixels = np.where(valid_mask.ravel())[0]
    num_valid_pixels = len(valid_pixels)

    # Initialize normals with a priori values if provided, else default values
    Nz_prior = np.pad(Nz_prior, ((padding, padding), (padding, padding)), mode="edge") \
        if Nz_prior is not None else np.ones((nrows_padded, ncols_padded))
    Nx_prior = np.pad(Nx_prior, ((padding, padding), (padding, padding)), mode="edge") \
        if Nx_prior is not None else np.zeros((nrows_padded, ncols_padded))
    Ny_prior = np.pad(Ny_prior, ((padding, padding), (padding, padding)), mode="edge") \
        if Ny_prior is not None else np.zeros((nrows_padded, ncols_padded))

    Nx = Nx_prior.ravel()
    Ny = Ny_prior.ravel()
    Nz = Nz_prior.ravel()

    for iteration in range(max_iter):
        Nz_old = Nz.copy()

        # Build sparse LSQR system for observations
        A_obs, b_obs = build_sparse_lsqr_system_3d(dr3_padded, sx, sy, sz, valid_pixels, nimg, Nz, num_valid_pixels)

        # Add prior constraints
        print(lambda_norm, lambda_prior)
        if lambda_prior > 0:
            # Reduce priors to valid pixels
            Nx_prior_valid = Nx_prior.ravel()[valid_pixels]
            Ny_prior_valid = Ny_prior.ravel()[valid_pixels]
            Nz_prior_valid = Nz_prior.ravel()[valid_pixels]

            # Build the prior matrix
            A_prior = np.sqrt(lambda_prior) * block_diag(
                [
                    diags([1.0], [0], shape=(num_valid_pixels, num_valid_pixels), format="csc"),
                    diags([1.0], [0], shape=(num_valid_pixels, num_valid_pixels), format="csc"),
                    diags([1.0], [0], shape=(num_valid_pixels, num_valid_pixels), format="csc"),
                ],
                format="csc",
            )

            # Build the prior RHS vector
            b_prior = np.sqrt(lambda_prior) * np.concatenate([Nx_prior_valid, Ny_prior_valid, Nz_prior_valid])

            # Append to the LSQR system
            A_obs = vstack([A_obs, A_prior], format="csc")
            b_obs = np.concatenate([b_obs, b_prior])

        # Add normalization constraints
        if lambda_norm > 0:

            # Create individual diagonal components directly with scaling
            Nx_diag = diags([2 * np.sqrt(lambda_norm) * Nx.ravel()[valid_pixels]], [0],
                            shape=(num_valid_pixels, num_valid_pixels), format="csc")
            Ny_diag = diags([2 * np.sqrt(lambda_norm) * Ny.ravel()[valid_pixels]], [0],
                            shape=(num_valid_pixels, num_valid_pixels), format="csc")
            Nz_diag = diags([2 * np.sqrt(lambda_norm) * Nz.ravel()[valid_pixels]], [0],
                            shape=(num_valid_pixels, num_valid_pixels), format="csc")

            # Combine diagonals into a block diagonal matrix
            A_norm = block_diag([Nx_diag, Ny_diag, Nz_diag], format="csc")

            # Construct the normalization right-hand side vector
            b_norm_component = 1 - (Nx.ravel()[valid_pixels] ** 2 +
                                    Ny.ravel()[valid_pixels] ** 2 +
                                    Nz.ravel()[valid_pixels] ** 2)
            b_norm = np.sqrt(lambda_norm) * np.concatenate([b_norm_component] * 3)  # Repeat for Nx, Ny, Nz

            # Append normalization constraint to the LSQR system
            A_obs = vstack([A_obs, A_norm], format="csc")
            b_obs = np.concatenate([b_obs, b_norm])

        # Solve LSQR system
        print(f"A_obs shape: {A_obs.shape}, b_obs shape: {b_obs.shape}")
        solution = lsqr(A_obs, b_obs, atol=tol, btol=tol, show=True)[0]

        # Extract solutions for Nx, Ny, Nz
        Nx_valid = solution[:num_valid_pixels]
        Ny_valid = solution[num_valid_pixels:2 * num_valid_pixels]
        Nz_valid = solution[2 * num_valid_pixels:]

        # Initialize Nx and Ny arrays with NaNs for the entire padded grid and assign solved values to valid pixels
        Nx, Ny, Nz = np.full(num_pixels, np.nan), np.full(num_pixels, np.nan), np.full(num_pixels, np.nan)

        # Update arrays
        Nx[valid_pixels] = Nx_valid
        Ny[valid_pixels] = Ny_valid
        Nz[valid_pixels] = Nz_valid

        print(np.max(Nx_valid), np.min(Nx_valid), np.median(Nx_valid))
        print(np.max(Ny_valid), np.min(Ny_valid), np.median(Ny_valid))
        print(np.max(Nz_valid), np.min(Nz_valid), np.median(Nz_valid))
        print(rms_robust(1 - (Nx_valid ** 2 + Ny_valid ** 2 + Nz_valid ** 2), 95))

        Nx = Nx.reshape((nrows_padded, ncols_padded))
        Ny = Ny.reshape((nrows_padded, ncols_padded))
        Nz = Nz.reshape((nrows_padded, ncols_padded))

        plot_normals_and_uncertainties(Nx, Ny, Nz)

        # Convergence check
        Nz_old = Nz_old.reshape((nrows_padded, ncols_padded))
        rms_diff = np.sqrt(np.nanmean((Nz - Nz_old) ** 2))
        print(f"Iteration {iteration + 1}: RMS difference in Nz = {rms_diff:.4f}")
        if rms_diff < tol:
            break

    # Assuming Nx, Ny, Nz have been computed
    Nx_uncertainty, Ny_uncertainty, Nz_uncertainty = compute_normals_uncertainties(
        Nx, Ny, Nz, A_obs, num_valid_pixels, valid_pixels, nrows_padded, ncols_padded
    )

    plot_normals_and_uncertainties(Nx, Ny, Nz,
                                   Nx_uncertainty, Ny_uncertainty, Nz_uncertainty)

    # Remove padding to return results in original dimensions
    Nx = Nx[padding:-padding, padding:-padding]
    Ny = Ny[padding:-padding, padding:-padding]
    Nz = Nz[padding:-padding, padding:-padding]

    Nx_uncertainty = Nx_uncertainty[padding:-padding, padding:-padding]
    Ny_uncertainty = Ny_uncertainty[padding:-padding, padding:-padding]
    Nz_uncertainty = Nz_uncertainty[padding:-padding, padding:-padding]

    # Return the solution
    return Nx, Ny, Nz