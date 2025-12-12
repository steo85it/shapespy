import os
import xarray as xr
import geopandas as gpd
import rioxarray
from shapely.geometry import mapping
from tqdm import tqdm
import glob

# Load the shapefile using geopandas
shapefile_path = 'S103/root/clip_S10.shp'
shapes = gpd.read_file(shapefile_path)

# Ensure the shapefile is in the same CRS as the GeoTIFF
# If it's not, you should convert it, e.g. shapes.to_crs(epsg=4326)

products_path = glob.glob('S103/proc/tile_0/sel_0/products/S100_GLD*_001.tif')+glob.glob('S103/proc/tile_0/sel_0/products/S100_GLD*_45.tif')
cropped_basedir = 'S103/proc/tile_0/sel_0/products_cropped/'
os.makedirs(cropped_basedir, exist_ok=True)

for geotiff_path in tqdm(products_path):

    filnam = geotiff_path.split('/')[-1].split('.tif')[0]
    # Load the GeoTIFF using rioxarray which links xarray to rasterio
    #geotiff_path = 'S103/proc/tile_0/products/S100_GLDELEV_001.tif'
    #xds = rioxarray.open_rasterio(geotiff_path)
    xds = xr.load_dataarray(geotiff_path)

    # Clip the xarray DataArray by the geometry using rioxarray's clip method
    # This uses the bounds of the geometry to clip the GeoTIFF
    try:
        clipped = xds.rio.clip(shapes.geometry.apply(mapping), shapes.crs)
        crs = clipped.rio.crs
    except:
        xds.rio.write_crs(crs, inplace=True)
        clipped = xds.rio.clip(shapes.geometry.apply(mapping), shapes.crs)
    
    # Save the clipped dataset to a new GeoTIFF
    clipped.rio.to_raster(f"{cropped_basedir}{filnam.split('S100_')[0]}S103_{filnam.split('S100_')[-1]}.tif")
    print(f"- {filnam} cropped and saved to {cropped_basedir}.")
