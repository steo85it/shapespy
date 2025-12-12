import numpy as np
from tools.photometry.helpers import simulate_hillshade
from tools.normals import normals_from_images
from tools.evaluation import calculate_metrics, plot_metrics_over_variables
from tools.plot_utils import plot_comparisons

def test_condition_a(Nx_true, Ny_true, Nz_true, alb): #, sazim3, salt3):
    """
    Test condition A by varying sun angle closeness between original and target angles.

    Parameters:
    - Nx_true, Ny_true, Nz_true: True surface normals.
    - alb: Mean albedo (2D array of shape (nrows, ncols)).
    - sazim3: Sun azimuth (3D array of shape (nrows, ncols, nimg)).
    - salt3: Sun altitude (3D array of shape (nrows, ncols, nimg)).
    """
    sun_angle_diffs = np.arange(1, 15, 2)
    base_azimuth, base_altitude = 45, 5
    metrics_over_sun_angles = []

    # Generate the reference hillshade from the true normals
    hillshade_true = simulate_hillshade(Nx_true, Ny_true, Nz_true, base_azimuth, base_altitude)

    for diff in sun_angle_diffs:
        print(f"Testing with azimuth difference of {diff} degrees")

        # Create a new azimuth angle by adjusting the base azimuth
        adjusted_azimuth = base_azimuth + diff

        # Prepare a brightness (dr3) array with two images: one for base azimuth, one for adjusted azimuth
        nrows, ncols = Nx_true.shape
        dr3_adjusted = np.zeros((nrows, ncols, 2))
        sazim3_adjusted = np.zeros((nrows, ncols, 2))
        salt3_adjusted = np.zeros((nrows, ncols, 2))

        # Populate sazim3 and salt3 for the two images: base and adjusted
        sazim3_adjusted[:, :, 0] = base_azimuth
        salt3_adjusted[:, :, 0] = base_altitude
        dr3_adjusted[:, :, 0] = simulate_hillshade(Nx_true, Ny_true, Nz_true, base_azimuth, base_altitude)

        sazim3_adjusted[:, :, 1] = adjusted_azimuth
        salt3_adjusted[:, :, 1] = base_altitude
        dr3_adjusted[:, :, 1] = simulate_hillshade(Nx_true, Ny_true, Nz_true, adjusted_azimuth, base_altitude)

        # Estimate normals using the two adjusted images
        Nx_est, Ny_est, Nz_est, _ = normals_from_images(alb, dr3_adjusted, sazim3_adjusted, salt3_adjusted)

        # Generate hillshade from the estimated normals
        hillshade_est = simulate_hillshade(Nx_est, Ny_est, Nz_est, base_azimuth, base_altitude)

        # Calculate and store metrics comparing the estimated and true hillshades
        metrics = calculate_metrics(hillshade_true, hillshade_est)
        metrics_over_sun_angles.append(metrics)

        # Plot comparisons for the current azimuth difference
        plot_comparisons(
            Nx_true, Ny_true, Nz_true,
            Nx_est, Ny_est, Nz_est,
            hillshade_true, hillshade_est,
            title=f"Condition A: Sun Angle Difference {diff} degrees"
        )

    # Plot the overall metrics as a function of sun angle differences
    plot_metrics_over_variables(sun_angle_diffs, metrics_over_sun_angles, "Sun Angle Difference")
