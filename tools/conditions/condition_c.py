import numpy as np
from tools.photometry.helpers import simulate_hillshade
from tools.normals import normals_from_images
from tools.evaluation import calculate_metrics, plot_metrics_over_variables
from tools.plot_utils import plot_comparisons

def test_condition_c(Nx_true, Ny_true, Nz_true, alb):
    """
    Test condition C by varying the number of images used to derive normals.

    Parameters:
    - Nx_true, Ny_true, Nz_true: True surface normals.
    - alb: Mean albedo (2D array of shape (nrows, ncols)).
    """
    multi_image_angles = [(20, 30), (60, 40), (100, 50), (140, 35), (180, 60)]
    test_azimuth, test_altitude = 90, 45
    metrics_over_images = []

    # Generate a reference hillshade from true normals
    hillshade_true = simulate_hillshade(Nx_true, Ny_true, Nz_true, test_azimuth, test_altitude)

    for num_images in range(2, len(multi_image_angles) + 1):
        print(f"Testing with {num_images} images...")

        # Prepare azimuth, altitude, and brightness (dr3) arrays based on num_images
        nrows, ncols = Nx_true.shape
        sazim3_subset = np.zeros((nrows, ncols, num_images))
        salt3_subset = np.zeros((nrows, ncols, num_images))
        dr3_subset = np.zeros((nrows, ncols, num_images))

        for i, (az, alt) in enumerate(multi_image_angles[:num_images]):
            sazim3_subset[:, :, i] = az
            salt3_subset[:, :, i] = alt
            # Simulate brightness for each sun angle as input for normal estimation
            dr3_subset[:, :, i] = simulate_hillshade(Nx_true, Ny_true, Nz_true, az, alt)

        # Estimate normals using the simulated brightness and modified sun angles
        Nx_est, Ny_est, Nz_est, _ = normals_from_images(alb, dr3_subset, sazim3_subset, salt3_subset)

        # Generate hillshade from the estimated normals
        hillshade_est = simulate_hillshade(Nx_est, Ny_est, Nz_est, test_azimuth, test_altitude)

        # Calculate and store metrics comparing the estimated and true hillshades
        metrics = calculate_metrics(hillshade_true, hillshade_est)
        metrics_over_images.append(metrics)

        # Plot comparisons for the current number of images
        plot_comparisons(
            Nx_true, Ny_true, Nz_true,
            Nx_est, Ny_est, Nz_est,
            hillshade_true, hillshade_est,
            title=f"Condition C: Comparison with {num_images} Images"
        )

    # Plot metrics as a function of the number of images
    plot_metrics_over_variables(list(range(2, len(multi_image_angles) + 1)), metrics_over_images, "Number of Images")
