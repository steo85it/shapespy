import noise
from matplotlib import pyplot as plt
import xarray as xr
import numpy as np
from scipy.ndimage import distance_transform_edt as distance_transform
from xrspatial import slope

def generate_perlin_noise_map(nx: int, ny: int, scale: float = 100, seed: int = 0) -> np.ndarray:
    """
    Generate a 2D Perlin noise map.

    Parameters:
        nx (int): Number of points along the x-axis.
        ny (int): Number of points along the y-axis.
        scale (float): Scale factor for noise generation.
        seed (int): Seed value for noise generation.

    Returns:
        np.ndarray: 2D array of Perlin noise values.
    """
    return np.array([[noise.pnoise2(i / scale, j / scale, octaves=5, base=seed) for j in range(ny)] for i in range(nx)])

def merge_maps(large_map: xr.DataArray, small_map: xr.DataArray, smooth_radius: int,
               weight_function: callable, weights_exponent: float = 2.0,
               use_centerline_weights: bool = False) -> xr.DataArray:
    """
    Merge two DEM maps with a smooth transition between them using a weight function.

    Parameters:
        large_map (xr.DataArray): The larger DEM map.
        small_map (xr.DataArray): The smaller DEM map to be merged within the larger one.
        smooth_radius (int): The radius of the smooth transition area.
        weight_function (callable): Function to calculate weights for blending.
        weights_exponent (float): Exponent used in the weight function.
        use_centerline_weights (bool): Flag to use centerline method for weights.

    Returns:
        xr.DataArray: The merged DEM map.
    """
    # Create a mask for the small map area
    small_map_mask = small_map.notnull()

    # Compute the distance transform
    distances_inside_small = distance_transform(small_map_mask)

    # Calculate weights based on the selected method
    if use_centerline_weights:
        # Centerline weights are calculated based on the maximum distance inside the small map
        max_distance = np.max(distances_inside_small)
        weights = 1 - (distances_inside_small / max_distance) ** weights_exponent
    else:
        # Standard weights decrease from 1 to 0 with distance
        weights = weight_function(distances_inside_small, smooth_radius, weights_exponent)

    # Apply weights
    transition_mask = small_map_mask & (distances_inside_small <= smooth_radius)
    merged_map = xr.where(transition_mask, weights * small_map + (1 - weights) * large_map, large_map)

    return merged_map

def weight_function(distances: np.ndarray, smooth_radius: int, exponent: float) -> np.ndarray:
    """
    Calculate blending weights for merging DEMs.

    Parameters:
        distances (np.ndarray): Distances from the center or edge within the smaller map.
        smooth_radius (int): Smooth radius for the transition zone.
        exponent (float): Exponent to use for calculating the weights.

    Returns:
        np.ndarray: Weights for blending the DEMs.
    """
    weights = np.clip(1 - (distances / smooth_radius) ** exponent, 0, 1)
    weights[distances > smooth_radius] = 1  # Ensure full weight inside the small map
    return weights

# Example usage encapsulated as a main function for testing
def main(large_dem, small_dem):
    """

    Parameters
    ----------
    large_dem: dem_path, str, set to None for random example
    small_dem: dem_path, str, set to None for random example
    """
    smooth_radius = 10  # Define the radius of the smooth transition area
    weights_exponent = 2.0  # Default exponent value
    use_centerline_weights = False  # Default method for weight calculation

    if (large_dem == None).all():
        # Generate larger DEM
        nx_large, ny_large = 200, 200
        large_dem = xr.DataArray(generate_perlin_noise_map(nx_large, ny_large, scale=50, seed=1),
                                 dims=["x", "y"],
                                 coords={"x": np.linspace(0, 100, nx_large), "y": np.linspace(0, 100, ny_large)})

    if (small_dem == None).all():
        # Generate smaller DEM, fully within the larger one
        nx_small, ny_small = 100, 100
        small_dem = xr.DataArray(generate_perlin_noise_map(nx_small, ny_small, scale=50, seed=2),
                                 dims=["x", "y"],
                                 coords={"x": np.linspace(25, 75, nx_small), "y": np.linspace(25, 75, ny_small)})

    # Align smaller DEM onto the grid of larger DEM by interpolation
    small_dem_aligned = small_dem.interp_like(large_dem, method='linear')

    # Perform the merge with standard weights
    merged_dem_standard = merge_maps(large_dem, small_dem_aligned, smooth_radius, weight_function,
                                     weights_exponent=weights_exponent, use_centerline_weights=False)

    # Perform the merge with centerline weights
    merged_dem_centerline = merge_maps(large_dem, small_dem_aligned, smooth_radius, weight_function,
                                       weights_exponent=weights_exponent, use_centerline_weights=True)

    # Compute slopes for the merged DEMs
    slope_standard = slope(merged_dem_standard)
    slope_centerline = slope(merged_dem_centerline)

    # Plot the results
    fig, axes = plt.subplots(3, 3, figsize=(15, 15), sharex=True, sharey=True)

    # Plot original DEMs
    large_dem.plot(robust=True, ax=axes[0, 0], cmap='viridis')
    axes[0, 0].set_title('Large DEM')
    small_dem.plot(robust=True, ax=axes[0, 1], cmap='viridis')
    axes[0, 1].set_title('Small DEM')
    (large_dem - small_dem_aligned).plot(robust=True, ax=axes[0, 2], cmap='viridis')
    axes[0, 2].set_title('Large DEM - Small DEM')

    # Plot merged DEMs
    merged_dem_standard.plot(robust=True, ax=axes[1, 0], cmap='viridis')
    axes[1, 0].set_title('Merged DEM (Standard Weights)')
    merged_dem_centerline.plot(robust=True, ax=axes[1, 1], cmap='viridis')
    axes[1, 1].set_title('Merged DEM (Centerline Weights)')
    (merged_dem_standard - merged_dem_centerline).plot(robust=True, ax=axes[1, 2], cmap='viridis')
    axes[1, 2].set_title('Standard - Centerline')

    # Plot slope maps
    slope_standard.plot(robust=True, ax=axes[2, 0], cmap='pink')
    axes[2, 0].set_title('Slope Map (Standard Weights)')
    slope_centerline.plot(robust=True, ax=axes[2, 1], cmap='pink')
    axes[2, 1].set_title('Slope Map (Centerline Weights)')
    (slope_standard - slope_centerline).plot(robust=True, ax=axes[2, 2], cmap='pink')
    axes[2, 2].set_title('Standard - Centerline (slopes)')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    pdir = "/home/sberton2/Lavoro/projects/Lunar_SP/IM1/proc/tile_5/"
    # set paths to computed/simulated and measured/real images
    small_dem_path = f"{pdir}products/IM05_GLDELEV_001.tif"
    large_dem_path = f"{pdir}cropped_ldem_5.tif"

    large_dem = xr.open_dataarray(large_dem_path).coarsen(x=2, boundary='trim').mean().coarsen(y=2, boundary='trim').mean()
    small_dem = xr.open_dataarray(small_dem_path).coarsen(x=2, boundary='trim').mean().coarsen(y=2, boundary='trim').mean()

    main(large_dem=large_dem.isel(band=0), small_dem=small_dem.isel(band=0))
