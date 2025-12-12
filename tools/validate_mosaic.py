import numpy as np
import xarray as xr
import rioxarray  # Required for GeoTIFF handling with xarray
from scipy.ndimage import uniform_filter
from skimage import filters
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# Load two mosaics as aligned georeferenced DataArrays
def load_mosaic(file_path):
    da = rioxarray.open_rasterio(file_path, masked=True)
    return da

# Compute the Difference Map, filling NaNs with zero
def compute_difference_map(mosaic1, mosaic2):
    difference_map = np.abs(mosaic1 - mosaic2)
    difference_map = np.where(np.isnan(difference_map), 0, difference_map)  # Replace NaNs with 0 in the difference map
    return difference_map

# Apply Edge Detection on the Difference Map, ignoring NaNs
def compute_edge_map(difference_map):
    edge_map = filters.sobel(difference_map)
    return np.where(np.isnan(difference_map), np.nan, edge_map)  # Restore NaNs in the edge map

# Downsample the Difference Map by a factor, preserving NaNs
def downsample_image(image, factor=2):
    downsampled = image[::factor, ::factor]
    return downsampled

# Compute Local Variance with NaN handling and uniform_filter
def compute_local_variance_fast(difference_map, window_size=5):
    # Replace NaNs with the mean of non-NaN values to avoid affecting variance computation
    mean_value = np.nanmean(difference_map)
    filled_map = np.where(np.isnan(difference_map), mean_value, difference_map)

    # Approximate local variance using the difference of mean squared and squared mean
    local_mean = uniform_filter(filled_map, size=window_size)
    local_mean_sq = uniform_filter(filled_map**2, size=window_size)
    variance_map = local_mean_sq - local_mean**2

    # Mask out regions where original data was NaN
    return np.where(np.isnan(difference_map), np.nan, variance_map)


def plot_results(difference_map, edge_map, variance_map):
    # Create a normalization object that will map the data to the colormap range
    norm_diff = mcolors.Normalize(vmin=np.min(difference_map), vmax=np.percentile(difference_map, 99))
    norm_edge = mcolors.Normalize(vmin=np.min(edge_map), vmax=np.percentile(edge_map, 99))
    norm_variance = mcolors.Normalize(vmin=np.min(variance_map), vmax=np.percentile(variance_map, 99))

    # Plot the difference map, edge map, and variance map
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))

    # Difference Map
    im_diff = axs[0].imshow(difference_map, cmap='hot', interpolation='nearest', norm=norm_diff)
    axs[0].set_title("Difference Map")
    axs[0].axis('off')
    fig.colorbar(im_diff, ax=axs[0], fraction=0.046, pad=0.04)

    # Edge Map
    im_edge = axs[1].imshow(edge_map, cmap='hot', interpolation='nearest', norm=norm_edge)
    axs[1].set_title("Edge Map")
    axs[1].axis('off')
    fig.colorbar(im_edge, ax=axs[1], fraction=0.046, pad=0.04)

    # Local Variance Map
    im_variance = axs[2].imshow(variance_map, cmap='hot', interpolation='nearest', norm=norm_variance)
    axs[2].set_title("Local Variance Map")
    axs[2].axis('off')
    fig.colorbar(im_variance, ax=axs[2], fraction=0.046, pad=0.04)

    plt.show()


# Example usage
pdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Moon/CH3v2/proc/tile_0/"
file_path1 = f'{pdir}max_lit_meas.tif'
file_path2 = f'{pdir}max_lit_comp.tif'

mosaic1 = load_mosaic(file_path1)
mosaic2 = load_mosaic(file_path2)

# Reproject second mosaic to match the first if needed (if footprints differ)
mosaic2 = mosaic2.rio.reproject_match(mosaic1)

# Convert DataArrays to numpy for processing
mosaic1_data = mosaic1.data[0]
mosaic2_data = mosaic2.data[0]

# Compute difference, edge, and variance maps with NaN handling
difference_map = compute_difference_map(mosaic1_data, mosaic2_data)
difference_map_downsampled = downsample_image(difference_map, factor=2)  # Adjust downsampling factor if needed

# Compute edge and local variance maps
print("- Difference map computed.")
edge_map = compute_edge_map(difference_map_downsampled)
print("- Edge map computed.")
variance_map = compute_local_variance_fast(difference_map_downsampled)
print("- Variance map computed.")

# Display results
plot_results(difference_map, edge_map, variance_map)

# Metrics, ignoring NaNs
mean_edge_strength = np.nanmean(edge_map)
mean_variance = np.nanmean(variance_map)
print(f"Mean Edge Strength: {mean_edge_strength:.4f}")
print(f"Mean Local Variance: {mean_variance:.4f}")