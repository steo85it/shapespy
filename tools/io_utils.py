import numpy as np
import xarray as xr
import rioxarray
from affine import Affine

from tools.general_util import replace_with_symlink


def load_dem_geotiff(filepath, coarsen=1):
    """
    Load DEM data from a GeoTIFF file, optionally coarsen it, and update metadata accordingly.

    Parameters:
    - filepath: Path to the GeoTIFF file.
    - coarsen: Factor by which to coarsen the DEM resolution (default is 1, no coarsening).

    Returns:
    - dem_da: xarray.DataArray with updated resolution, transform, and metadata.
    """
    # Load DEM data
    dem_da = xr.open_dataarray(filepath, masked=True).squeeze()
    print(dem_da.shape)

    # Extract original transform and CRS
    original_transform = dem_da.rio.transform()
    crs = dem_da.rio.crs

    # Coarsen the DEM if needed
    if coarsen > 1:
        dem_da = dem_da.coarsen(x=coarsen, boundary="trim").mean().coarsen(y=coarsen, boundary="trim").mean()

        # Calculate new resolution and transform
        new_transform = Affine(original_transform.a * coarsen, original_transform.b, original_transform.c,
                               original_transform.d, original_transform.e * coarsen, original_transform.f)

        # Update metadata using rioxarray's methods
        dem_da.rio.write_transform(new_transform, inplace=True)

    # Ensure CRS consistency
    dem_da.rio.write_crs(crs, inplace=True)

    # Crop to valid bounding box (if needed)
    x_min, x_max = dem_da["x"].min().item(), dem_da["x"].max().item()
    y_min, y_max = dem_da["y"].min().item(), dem_da["y"].max().item()

    dem_da = dem_da.sel(x=slice(x_min, x_max), y=slice(y_max, y_min))

    return dem_da


def save_normals_to_file(Nx, Ny, Nz, crs, output_path):
    """
    Save the normal components Nx, Ny, and Nz to a specified multi-band output file.

    Parameters:
    - Nx, Ny, Nz: 2D arrays representing the x, y, and z components of surface normals.
    - output_path: Path to save the multi-band output file, e.g., "output_normals.tif".
    """
    # Create a dataset from the normal components
    ds = xr.Dataset({
        "Nx": (["y", "x"], Nx),
        "Ny": (["y", "x"], Ny),
        "Nz": (["y", "x"], Nz)
    })

    # Set the CRS (coordinate reference system) if known; otherwise, set it later
    # Assuming an example CRS of WGS84, you may set your own CRS here
    ds["Nx"].rio.write_crs(crs, inplace=True)
    ds["Ny"].rio.write_crs(crs, inplace=True)
    ds["Nz"].rio.write_crs(crs, inplace=True)

    # Combine the variables into a multi-band dataset and save as GeoTIFF
    ds = ds.to_stacked_array("band", sample_dims=["y", "x"], name="normals")
    ds.transpose('band', 'y', 'x').rio.to_raster(output_path)
    print(f"- Normals written to {output_path}.")

def load_image_as_array(image_path):
    """
    Loads a GeoTIFF image as a NumPy array.
    Handles NaNs and returns the image data only.
    """
    image = xr.open_dataarray(image_path)
    return image.data

def calculate_normalization_factor(actual_brightness, simulated_brightness):
    """
    Calculates a brightness normalization factor to align the simulated hillshade with the actual image.
    It removes extreme values and calculates the median brightness ratio.
    """
    # Replace values less than or equal to zero with NaN to avoid skewing the normalization
    actual_brightness = np.where(actual_brightness > 0, actual_brightness, np.nan)
    simulated_brightness = np.where(simulated_brightness > 0, simulated_brightness, np.nan)

    # Apply robust limits to both actual and simulated brightness values
    robust_min_act = np.nanpercentile(actual_brightness, 2)
    robust_max_act = np.nanpercentile(actual_brightness, 98)
    clean_actual = np.where((actual_brightness >= robust_min_act) & (actual_brightness <= robust_max_act),
                            actual_brightness, np.nan)

    robust_min_sim = np.nanpercentile(simulated_brightness, 2)
    robust_max_sim = np.nanpercentile(simulated_brightness, 98)
    clean_simulated = np.where((simulated_brightness >= robust_min_sim) & (simulated_brightness <= robust_max_sim),
                               simulated_brightness, np.nan)

    # Calculate the median brightness ratio
    brightness_ratio = np.nanmedian(clean_actual / clean_simulated)
    return clean_actual, clean_simulated, brightness_ratio

def fill_nan_update_links(Nx_path, Ny_path, Nz_path, Nx_fill_path, Ny_fill_path, Nz_fill_path, Nx_path_new, Ny_path_new, Nz_path_new):
    # Update Nx_prior, Ny_prior, Nz_prior if the solution improves
    # read and fill NaNs

    print("- Updating priori normals from latest Nx, Ny, Nz.")

    Nx_ = xr.open_dataarray(Nx_path).squeeze().values
    Ny_ = xr.open_dataarray(Ny_path).squeeze().values
    Nz_ = xr.open_dataarray(Nz_path).squeeze().values

    Nx_old = np.load(Nx_fill_path)
    Ny_old = np.load(Ny_fill_path)
    Nz_old = np.load(Nz_fill_path)

    # Fill nan
    Nx_ = np.where(~np.isnan(Nx_), Nx_, Nx_old)
    Ny_ = np.where(~np.isnan(Ny_), Ny_, Ny_old)
    Nz_ = np.where(~np.isnan(Nz_), Nz_, Nz_old)

    Nx_path = Nx_path.split('.tif')[0] + ".npy"
    np.save(Nx_path, Nx_)
    Ny_path = Ny_path.split('.tif')[0] + ".npy"
    np.save(Ny_path, Ny_)
    Nz_path = Nx_path.split('.tif')[0] + ".npy"
    np.save(Nz_path, Nz_)

    replace_with_symlink(Nx_path_new, Nx_path)
    replace_with_symlink(Ny_path_new, Ny_path)
    replace_with_symlink(Nz_path_new, Nz_path)

    return Nx_path_new, Ny_path_new, Nz_path_new