import xarray as xr
from matplotlib import pyplot as plt
from rasterio._io import Resampling


def crop_to_smaller(large_dem_path: str, small_dem_path: str, factor: int) -> xr.DataArray:
    """
    Crop the larger DEM to be a specified factor of the size of the smaller DEM,
    centered on the smaller DEM. Both DEMs are not fully loaded into memory.

    Parameters:
        large_dem_path (str): The file path to the larger DEM.
        small_dem_path (str): The file path to the smaller DEM.
        factor (int): The factor by which the size of the smaller DEM is multiplied to get the crop size.

    Returns:
        xr.DataArray: The lazily-loaded cropped larger DEM.
    """
    # Open both DEMs lazily
    small_dem = xr.open_dataarray(small_dem_path, chunks={"x": 1024, "y": 1024})
    large_dem = xr.open_dataarray(large_dem_path, chunks={"x": 1024, "y": 1024})

    print(small_dem)
    print(large_dem)

    # Calculate the center of the small_dem
    center_x, center_y = small_dem.x.mean().item(), small_dem.y.mean().item()

    # Calculate the new size for the large_dem based on the small_dem's size
    new_x_size = small_dem.sizes['x'] * factor
    new_y_size = small_dem.sizes['y'] * factor

    # Calculate the half size for the cropping area
    half_x_size = new_x_size // 2
    half_y_size = new_y_size // 2

    # Calculate the bounds for the cropping area, clipping to the large_dem bounds
    x_min = max(center_x - half_x_size, large_dem.x.min().item())
    x_max = min(center_x + half_x_size, large_dem.x.max().item())
    y_min = max(center_y - half_y_size, large_dem.y.min().item())
    y_max = min(center_y + half_y_size, large_dem.y.max().item())

    print(x_min, x_max, y_min, y_max)

    # Crop the large_dem using .sel() with slice
    cropped_large_dem = large_dem.sel(x=slice(x_min, x_max), y=slice(y_max, y_min))
    print(cropped_large_dem)

    return cropped_large_dem

# Example usage:
# cropped_large_dem = crop_to_smaller('large_dem.tif', 'small_dem.tif', 10)

pdir = "/home/sberton2/Lavoro/projects/Lunar_SP/IM1/proc/tile_5/"
# set paths to computed/simulated and measured/real images
small_dem_path = f"{pdir}products/IM05_GLDELEV_001.tif"
large_dem_path = "/home/sberton2/Scaricati/LDEM_80S_20MPP_ADJ.TIF"

cropped_large_dem = crop_to_smaller(large_dem_path, small_dem_path, 4)

# save to file
cropped_large_dem.rio.to_raster(f"{pdir}cropped_ldem_5.tif")

small_dem = xr.open_dataarray(small_dem_path).rio.reproject_match(cropped_large_dem, Resampling=Resampling.cubic_spline)
# Plot merged DEMs
(small_dem-cropped_large_dem).plot(robust=True, cmap='viridis')
plt.show()