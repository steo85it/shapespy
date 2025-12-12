import matplotlib.pyplot as plt
import numpy as np


def plot_comparisons(Nx_true, Ny_true, Nz_true, Nx_est, Ny_est, Nz_est, hillshade_true, hillshade_est,
                     title="Comparison"):
    """
    Plot true and estimated normals, hillshades, and their differences.

    Parameters:
    - Nx_true, Ny_true, Nz_true: True normal components (2D arrays).
    - Nx_est, Ny_est, Nz_est: Estimated normal components (2D arrays).
    - hillshade_true: True hillshade (2D array).
    - hillshade_est: Estimated hillshade (2D array).
    - title: Title for the plot figure.
    """
    # Calculate differences
    # !! coords need normalization in N_true
    Nx_diff = Nx_true - Nx_est
    Ny_diff = Ny_true - Ny_est
    Nz_diff = Nz_true - Nz_est

    hillshade_true = np.where(hillshade_true > 0., hillshade_true, np.nan)
    robust_min = np.nanpercentile(hillshade_true, 2)
    robust_max = np.nanpercentile(hillshade_true, 98)
    hillshade_true = np.where((hillshade_true >= robust_min) &
                                (hillshade_true <= robust_max),
                                hillshade_true, np.nan)
    print(np.nanmin(hillshade_true), np.nanmax(hillshade_true), np.nanmedian(hillshade_true))
    print(np.nanmin(hillshade_est), np.nanmax(hillshade_est), np.nanmedian(hillshade_true))
    percent_diff_hillshade = 100 * np.divide((hillshade_true - hillshade_est), hillshade_true,
                                             where=hillshade_true > 0)

    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    fig.suptitle(title, fontsize=16)

    # Row 1: Nx, Ny, Nz
    axes[0, 0].imshow(Nx_true, cmap="viridis", origin="lower")
    axes[0, 0].set_title("True Nx", fontsize=16)
    axes[0, 1].imshow(Ny_true, cmap="viridis", origin="lower")
    axes[0, 1].set_title("True Ny", fontsize=16)
    axes[0, 2].imshow(Nz_true, cmap="viridis", origin="lower")
    axes[0, 2].set_title("True Nz", fontsize=16)

    # Row 2: Estimated Nx, Ny, Nz
    axes[1, 0].imshow(Nx_est, cmap="viridis", origin="lower")
    axes[1, 0].set_title("Estimated Nx", fontsize=16)
    axes[1, 1].imshow(Ny_est, cmap="viridis", origin="lower")
    axes[1, 1].set_title("Estimated Ny", fontsize=16)
    axes[1, 2].imshow(Nz_est, cmap="viridis", origin="lower")
    axes[1, 2].set_title("Estimated Nz", fontsize=16)

    # Row 3: Differences
    robust_min = np.nanpercentile(Nx_diff, 10)
    robust_max = np.nanpercentile(Nx_diff, 90)
    robust_limit = max(abs(robust_min), abs(robust_max))
    diff_im = axes[2, 0].imshow(Nx_diff, cmap="coolwarm", origin="lower",
                                vmin=-robust_limit, vmax=robust_limit)
    axes[2, 0].set_title("Difference Nx", fontsize=16)
    plt.colorbar(diff_im, ax=axes[2, 0], fraction=0.046, pad=0.04)

    robust_min = np.nanpercentile(Ny_diff, 10)
    robust_max = np.nanpercentile(Ny_diff, 90)
    robust_limit = max(abs(robust_min), abs(robust_max))
    diff_im = axes[2, 1].imshow(Ny_diff, cmap="coolwarm", origin="lower",
                                vmin=-robust_limit, vmax=robust_limit)
    axes[2, 1].set_title("Difference Ny", fontsize=16)
    plt.colorbar(diff_im, ax=axes[2, 1], fraction=0.046, pad=0.04)

    robust_min = np.nanpercentile(Nz_diff, 10)
    robust_max = np.nanpercentile(Nz_diff, 90)
    robust_limit = max(abs(robust_min), abs(robust_max))
    diff_im = axes[2, 2].imshow(Nz_diff, cmap="coolwarm", origin="lower",
                                vmin=-robust_limit, vmax=robust_limit)
    axes[2, 2].set_title("Difference Nz", fontsize=16)
    plt.colorbar(diff_im, ax=axes[2, 2], fraction=0.046, pad=0.04)

    # Hillshade Comparison
    actual_brightness = hillshade_true
    brightness_ratio = np.nanmean(actual_brightness/hillshade_est)
    print("bri_ratio", brightness_ratio)
    normalized_hillshade = hillshade_est * brightness_ratio  # Apply offset normalization

    fig, hill_axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Hillshade Comparison", fontsize=16)

    hill_axes[0].imshow(hillshade_true, cmap="gray", origin="lower")
    hill_axes[0].set_title("True Hillshade", fontsize=16)
    hill_axes[1].imshow(normalized_hillshade, cmap="gray", origin="lower")
    hill_axes[1].set_title("Estimated Hillshade (normalized)", fontsize=16)
    # Calculate the robust min and max (e.g., 2nd and 98th percentiles) for percent_diff_hillshade
    robust_min = np.nanpercentile(percent_diff_hillshade, 10)
    robust_max = np.nanpercentile(percent_diff_hillshade, 90)
    # Find the larger absolute value to center around 0
    robust_limit = max(100., max(abs(robust_min), abs(robust_max)))
    # Display with symmetric vmin/vmax around 0
    diff_hill = hill_axes[2].imshow(percent_diff_hillshade, cmap="coolwarm", origin="lower",
                                    vmin=-robust_limit, vmax=robust_limit)
    hill_axes[2].set_title(title + " (%)", fontsize=16)
    plt.colorbar(diff_hill, ax=hill_axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.show()
