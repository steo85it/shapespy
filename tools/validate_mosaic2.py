import numpy as np
import xarray as xr
import glob
from scipy.ndimage import uniform_filter
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


# Load individual images and align to the reference grid
def load_and_align_images(folder_path, reference_grid_path, image_names=[]):
    reference_grid = xr.open_dataarray(reference_grid_path, masked=True)

    if len(image_names) > 0:
        file_paths = sorted([folder_path + f"/{img}_map.tif" for img in image_names])
    else:
        file_paths = sorted(glob.glob(folder_path + "/*_map.tif"))
    image_stack = []

    for file in file_paths:
        da = xr.open_dataarray(file, masked=True).squeeze()
        da = da.rio.reproject_match(reference_grid)
        image_stack.append(da)

    image_stack = xr.concat(image_stack, dim="stack")
    return image_stack


# Downsample Image for faster processing
def downsample_image(image, factor=2):
    return image[::factor, ::factor]


# Compute Global Variance Image to highlight alignment inconsistencies
def compute_variance_image(image_stack):
    image_stack_np = image_stack.data
    mean_value = np.nanmean(image_stack_np)
    filled_stack = np.where(np.isnan(image_stack_np), mean_value, image_stack_np)
    variance_image = np.var(filled_stack, axis=0)
    return variance_image


# Compute Local Variance as an approximation for misalignment (optional)
def compute_local_variance(image_stack, window_size=5):
    variance_layers = []
    for image in image_stack:
        image_2d = image.squeeze().astype(np.float32)
        image_2d = np.nan_to_num(image_2d, nan=0)
        image_downsampled = downsample_image(image_2d, factor=2)
        local_mean = uniform_filter(image_downsampled, size=window_size)
        local_mean_sq = uniform_filter(image_downsampled ** 2, size=window_size)
        variance_layer = local_mean_sq - local_mean ** 2
        variance_layers.append(variance_layer)
    variance_image = np.mean(variance_layers, axis=0)
    return variance_image, variance_layers


# Compute Contribution Maps for Each Image in High-Variance Regions
def compute_contribution_maps(image_stack, variance_image, threshold=0.25):
    contributions = []
    overall_median = np.nanmedian(image_stack.data, axis=0)
    high_variance_mask = variance_image > (threshold * np.max(variance_image))

    # Convert the mask to match image_stack dimensions
    high_variance_mask = np.broadcast_to(high_variance_mask, image_stack[0].shape)

    for idx, image in enumerate(image_stack):
        deviation_from_median = np.abs(image - overall_median)
        contribution_map = deviation_from_median.where(high_variance_mask, 0)
        contributions.append(contribution_map)

    return contributions


# Plot variance and contribution maps
def plot_results(variance_image, contribution_maps):
    norm_variance = Normalize(vmin=np.min(variance_image), vmax=np.percentile(variance_image, 99))

    fig, axs = plt.subplots(1, len(contribution_maps) + 1, figsize=(5 * (len(contribution_maps) + 1), 5))
    axs[0].imshow(variance_image, cmap='hot', norm=norm_variance)
    axs[0].set_title("Global Variance Image")
    axs[0].axis('off')

    for i, contribution_map in enumerate(contribution_maps):
        im = axs[i + 1].imshow(contribution_map, cmap='hot')
        axs[i + 1].set_title(f"Contribution Map - Image {i}")
        axs[i + 1].axis('off')
        fig.colorbar(im, ax=axs[i + 1], fraction=0.046, pad=0.04)

    plt.show()


# Example usage
pdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Moon/CH3v2/proc/tile_0/"
folder_path = f'{pdir}prj/ba_iter0/'
reference_grid_path = f'{pdir}ldem_0.tif'
image_names = ["M1312876876RE", "M1371614436LE", "M1371614436RE", "M1443011203LE", "M1443011203RE"]

# Load and align images
image_stack = load_and_align_images(folder_path, reference_grid_path, image_names)
print("- Done loading images.")

# Compute global variance image
variance_image = compute_variance_image(image_stack)

# Compute contribution maps for each image
contribution_maps = compute_contribution_maps(image_stack, variance_image)

# Display variance and contribution maps
plot_results(variance_image, contribution_maps)

# Metric for alignment evaluation
mean_variance = np.nanmean(variance_image)
print(f"Mean Global Variance: {mean_variance:.4f}")
