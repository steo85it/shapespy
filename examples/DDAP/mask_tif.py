import glob
import sys
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import colorcet as cc

# diviner_max.plot(robust=True, cmap=cc.cm.coolwarm)
# plt.show()
# exit()
from tqdm import tqdm

# cwd = "/home/sberton2/Scaricati/np_ring/"
cwd = "out/r60sY_a02g0005c/"

try:
    tiles = sys.argv[1]
    tiles = [int(t) for t in tiles.split(',')]
except:
    tiles = ['-1']

for tile in tiles:

    # raster_path = f"{cwd}align/t{tile}-DEM-1e-4_150_to.tif"
    raster_path = f"{cwd}Tmax_l0_it1.tif"
    psr_mask_path = "aux/LPSR_85S_060M_201608.tif"
    # psr_mask_path = "aux/mpsr_69N250M.tif"
    # out = f"{cwd}t{tile}-DEM-1e-4_150_alto_masked.tif"
    out = f"{cwd}Tmax_l0_it1_masked.tif"

    print(f"- processing tile_{tile}")

    raster_ds = xr.open_dataset(raster_path)
    raster_ds = raster_ds.rename({'band_data': 'z'})
    print(f"crs:{raster_ds.rio.crs}")

    print("- modeled dataset has been loaded")

    # crs_moon_SP_stereo = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=km +a=1737.4e0 +b=1737.4e0 +no_defs'  # km, else for meters a*1000, b*1000
    # raster_ds = raster_ds.rio.write_crs(crs_moon_SP_stereo)

    # # apply PSR mask
    mask = xr.open_dataset(psr_mask_path, engine="rasterio")
    # # copy mask crs (if more reliable - not in this case, different R)
    # raster_ds = raster_ds.rio.write_crs(mask.rio.crs)

    mask_matched = mask.rio.reproject_match(raster_ds)
    print(f"crs mask:{mask_matched.rio.crs}")
    mask_matched.band_data.plot(robust=True, cmap=cc.cm.coolwarm)
    plt.show()
    print("- mask loaded")

    raster_ds = raster_ds.z.where(mask_matched != 20000)
    raster_ds = raster_ds.rename({'band_data': 'z'})
    # raster_ds = raster_ds.where(mask_matched.band_data != 1)
    print("- mask applied")

    raster_ds.z.rio.to_raster(out)
    print("- masked raster wrote to Gtiff")

    check_ds = xr.open_dataset(out)
    check_ds = check_ds.rename({'band_data': 'z'})
    check_ds.z.plot(robust=True, cmap=cc.cm.coolwarm)
    plt.savefig(f"{out.split('.')[0]}.png")
    plt.show()
    print(f"- masked raster wrote to {out.split('.')[0]}.png")

    plt.close()