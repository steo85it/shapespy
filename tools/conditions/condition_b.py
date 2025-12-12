import numpy as np
from tools.photometry.helpers import simulate_hillshade
from tools.normals import normals_from_images
from tools.evaluation import calculate_metrics, plot_metrics_over_variables
from tools.plot_utils import plot_comparisons

def test_condition_b(Nx_true, Ny_true, Nz_true, alb):
    """
    Test condition B by varying distributions of sun azimuth and elevation angles.

    Parameters:
    - Nx_true, Ny_true, Nz_true: True surface normals.
    - alb: Mean albedo (2D array of shape (nrows, ncols)).
    """
    distributions = [
        [(20, 30), (60, 40)],
        [(0, 20), (180, 60)],
        [(45, 45), (135, 45)],
        [(45, 5), (135, 5)],
        [(0, 5), (10, 5)],
    ]
    test_azimuth, test_altitude = 90, 45
    metrics_over_distributions = []

    for dist in distributions:
        print(f"Testing with angle distribution: {dist}")

        # Prepare brightness (dr3) array based on the current azimuth/elevation distribution
        nrows, ncols = Nx_true.shape
        num_images = len(dist)
        dr3_dist = np.zeros((nrows, ncols, num_images))
        sazim_dist = np.zeros((nrows, ncols, num_images))
        salt_dist = np.zeros((nrows, ncols, num_images))

        # Populate dr3, sazim, and salt for each azimuth/elevation pair in the distribution
        for i, (az, alt) in enumerate(dist):
            sazim_dist[:, :, i] = az
            salt_dist[:, :, i] = alt
            # Simulate brightness for each sun angle as input for normal estimation
            dr3_dist[:, :, i] = simulate_hillshade(Nx_true, Ny_true, Nz_true, az, alt)

        # Estimate normals using the brightness and sun angles defined in dr3_dist
        Nx_est, Ny_est, Nz_est, _ = normals_from_images(alb, dr3_dist, sazim_dist, salt_dist)

        # Generate hillshades from estimated normals
        hillshade_true = simulate_hillshade(Nx_true, Ny_true, Nz_true, test_azimuth, test_altitude)
        hillshade_est = simulate_hillshade(Nx_est, Ny_est, Nz_est, test_azimuth, test_altitude)

        # Calculate metrics comparing the hillshades
        metrics = calculate_metrics(hillshade_true, hillshade_est)
        metrics_over_distributions.append(metrics)

        # Plot comparisons for the current angle distribution
        plot_comparisons(
            Nx_true, Ny_true, Nz_true,
            Nx_est, Ny_est, Nz_est,
            hillshade_true, hillshade_est,
            title=f"Condition B: Angle Distribution {dist}"
        )

    # Plot the overall metrics as a function of the angle distribution
    plot_metrics_over_variables([str(d) for d in distributions], metrics_over_distributions, "Angle Distribution")
