import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

from tools.photometry.helpers import simulate_hillshade
from tools.plot_utils import plot_comparisons
from tools.sun_angles import calculate_sun_angles

from scipy.ndimage import shift as ndi_shift
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from skimage.registration import phase_cross_correlation

def translation_invariant_ssim(img_true, img_est,
                               upsample_factor=10,
                               data_range=None,
                               ssim_kwargs=None):
    """
    Estimate subpixel shift via phase cross‐correlation, align img_est
    to img_true, and return the SSIM (on the overlapping region) plus shift.
    """
    A = np.array(img_true, float)
    B = np.array(img_est,  float)

    # mask & fill invalid
    valid = np.isfinite(A) & np.isfinite(B)
    A0 = np.where(valid, A, 0.0)
    B0 = np.where(valid, B, 0.0)

    shift_est, error, diffphase = phase_cross_correlation(
        A0, B0,
        upsample_factor=upsample_factor
    )

    # align B back to A
    B_aligned = ndi_shift(B, shift=shift_est, order=0,
                          mode='constant', cval=np.nan)

    # recompute overlapping mask
    valid2 = np.isfinite(A) & np.isfinite(B_aligned)
    if not np.any(valid2):
        return np.nan, shift_est

    A_ssim = np.where(valid2, A, 0.0)
    B_ssim = np.where(valid2, B_aligned, 0.0)

    if data_range is None:
        data_range = np.nanmax(A_ssim) - np.nanmin(A_ssim)

    ssim_kwargs = ssim_kwargs or {}
    best_ssim = ssim(A_ssim, B_ssim, data_range=data_range, **ssim_kwargs)

    return best_ssim, shift_est

def calculate_metrics(hillshade_true, hillshade_est, name=''):
    """
    Compute RMSE, PSNR, R² and translation‐invariant SSIM (plus shift)
    between true and estimated hillshades, all on the best-aligned overlap.
    """
    # 1) grab raw numpy arrays
    A = (hillshade_true.values
         if hasattr(hillshade_true, 'values')
         else np.array(hillshade_true, float))
    B = (hillshade_est.values
         if hasattr(hillshade_est, 'values')
         else np.array(hillshade_est, float))

    # 2) find best shift & SSIM
    data_range = np.nanmax(A) - np.nanmin(A)
    ssim_ti, shift = translation_invariant_ssim(
        A, B,
        upsample_factor=10,
        data_range=data_range,
        ssim_kwargs={'win_size': 11}
    )

    # 3) align the estimate
    B_aligned = ndi_shift(B, shift=shift, order=0,
                          mode='constant', cval=np.nan)

    # 4) mask to overlapping finite region
    mask = np.isfinite(A) & np.isfinite(B_aligned)
    A_v, B_v = A[mask], B_aligned[mask]

    # 5) RMSE
    rmse = np.sqrt(np.mean((A_v - B_v)**2)) if A_v.size else np.nan

    # 6) PSNR
    pr = psnr(A_v, B_v, data_range=data_range) if A_v.size else np.nan

    # 7) R² via Pearson²
    if A_v.size:
        r2 = np.corrcoef(A_v, B_v)[0,1]**2
    else:
        r2 = np.nan

    return {
        'NAME':       name,
        'RMSE':        rmse,
        'PSNR':        pr,
        'R²':          r2,
        'SSIM':        ssim_ti,
        'SSIM_shift':  shift
    }


def plot_metrics_over_variables(variable_values, metrics_list, variable_name):
    """
    Plot metrics as a function of a chosen variable.

    Parameters:
    - variable_values: List of variable values tested (e.g., sun angles, number of images).
    - metrics_list: List of dictionaries of metrics for each variable value.
    - variable_name: Name of the variable (e.g., 'Sun Angle Difference', 'Number of Images').
    """
    # Extract metrics for plotting
    rmse_values = [metrics['RMSE'] for metrics in metrics_list]
    ssim_values = [metrics['SSIM'] for metrics in metrics_list]
    psnr_values = [metrics['PSNR'] for metrics in metrics_list]
    r2_values = [metrics['R²'] for metrics in metrics_list]

    print(metrics_list)
    print(rmse_values)
    print(ssim_values)
    print(psnr_values)
    print(r2_values)

    # Plot each metric as a function of the variable
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f"Metrics as Function of {variable_name}")

    axes[0, 0].plot(variable_values, psnr_values, marker='o', linestyle='-')
    axes[0, 0].set_title(" (PSNR)")
    axes[0, 0].set_xlabel(variable_name)
    axes[0, 0].set_ylabel("PSNR")

    axes[0, 1].plot(variable_values, rmse_values, marker='o', linestyle='-')
    axes[0, 1].set_title("Root Mean Squared Error (RMSE)")
    axes[0, 1].set_xlabel(variable_name)
    axes[0, 1].set_ylabel("RMSE")

    axes[1, 0].plot(variable_values, ssim_values, marker='o', linestyle='-')
    axes[1, 0].set_title("Structural Similarity Index (SSIM)")
    axes[1, 0].set_xlabel(variable_name)
    axes[1, 0].set_ylabel("SSIM")

    axes[1, 1].plot(variable_values, r2_values, marker='o', linestyle='-')
    axes[1, 1].set_title("Correlation Coefficient (R²)")
    axes[1, 1].set_xlabel(variable_name)
    axes[1, 1].set_ylabel("R²")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


def evaluate_normals(Nx_true, Ny_true, Nz_true, Nx_est, Ny_est, Nz_est, validation_images, selection_df, pdir):
    """
    Evaluate the estimated normals by comparing hillshades based on the estimated normals
    against hillshades generated from real images in the validation set.

    Parameters:
    - Nx_true, Ny_true, Nz_true: Ground truth normals.
    - Nx_est, Ny_est, Nz_est: Estimated normals.
    - validation_images: List of image IDs to validate against.
    - selection_df: DataFrame with Sun angle information for the images.
    - pdir: Path to the directory containing the projected images.
    """
    metrics_over_images = []

    for image_id in validation_images:
        # Get Sun angles for the current image
        image_info = selection_df[selection_df['img_name'] == image_id]
        if image_info.empty:
            print(f"No Sun angle info for {image_id}. Skipping...")
            continue

        sun_elevation, sun_azimuth = calculate_sun_angles(image_info.iloc[0])

        # Load actual hillshade for comparison (real image hillshade in this case)
        image_path = os.path.join(pdir, 'prj', 'ba_iter0', f"{image_id}_map.tif")
        if not os.path.exists(image_path):
            print(f"Image {image_id}_map.tif not found. Skipping...")
            continue

        dem = xr.open_dataarray(f"{pdir}ldem_0.tif").squeeze()

        # Open and reproject hillshade_true to align with the DEM grid
        hillshade_true = xr.open_dataarray(image_path).squeeze()
        hillshade_true = hillshade_true.rio.reproject_match(dem).squeeze().values

        # Generate hillshade based on the estimated normals
        hillshade_est = simulate_hillshade(Nx_est, Ny_est, Nz_est, sun_azimuth, sun_elevation)

        # Calculate metrics comparing the estimated and real image hillshades
        metrics = calculate_metrics(hillshade_true, hillshade_est)
        metrics_over_images.append(metrics)

        # Plot comparisons for visual inspection
        plot_comparisons(
            Nx_true, Ny_true, Nz_true,
            Nx_est, Ny_est, Nz_est,
            hillshade_true, hillshade_est,
            title=f"Normal Comparison for Validation Image {image_id}"
        )

    print("Evaluation metrics over all validation images:", metrics_over_images)
    return metrics_over_images
