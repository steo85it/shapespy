import xarray as xr
import numpy as np

from tools.io_utils import load_dem_geotiff
from tools.normals import normals_from_images, compute_cartesian_normals
from tools.photometry.helpers import simulate_hillshade
from tools.evaluation import calculate_metrics, plot_metrics_over_variables
from test_conditions import run_all_conditions

def test_hillshade_accuracy_varying_sun_angles(Nx_true, Ny_true, Nz_true, Nx_est, Ny_est, Nz_est):
    # Define varying sun angle differences to test
    sun_angle_diffs = [0, 15, 30, 45, 60, 90, 150]  # Sun angle differences
    metrics_over_sun_angles = []

    for diff in sun_angle_diffs:
        # Generate hillshades for true and estimated normals with varying sun angles
        hillshade_true = simulate_hillshade(Nx_true, Ny_true, Nz_true, 45, 5)  # Fixed sun angle for truth
        hillshade_est = simulate_hillshade(Nx_est, Ny_est, Nz_est, 45 + diff, 5)  # Varying sun azimuth for est.

        # Calculate and store metrics
        metrics = calculate_metrics(hillshade_true, hillshade_est)
        metrics_over_sun_angles.append(metrics)

    # Plot metrics as a function of sun angle difference
    plot_metrics_over_variables(sun_angle_diffs, metrics_over_sun_angles, "Sun Angle Difference")

if __name__ == '__main__':

    # Read DEM and compute normals
    pdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Moon/CH3v2/proc/tile_0/"
    filepath = f"{pdir}ldem_0_orig.tif"
    slopepath = f"{pdir}ldem_0_slp.tif"

    crs = xr.open_dataarray(filepath).rio.crs

    dem = load_dem_geotiff(filepath)
    Nx_true, Ny_true, Nz_true = compute_cartesian_normals(dem)
    nrows, ncols = Nz_true.shape

    # Prepare inputs for the normals_from_images function
    alb = np.ones((nrows, ncols))  # Assume constant albedo

    run_all_conditions(Nx_true, Ny_true, Nz_true, alb) #, dr3, sazim3, salt3)