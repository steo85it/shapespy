import glob
import os.path
import sys
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import colorcet as cc
import rioxarray as rxr

body = "Mercury"
var = 'z (m)' #
method = 'diff' #'falsecolor' #
debug = False

def run(tile):

    if body == "Mercury":
        cwd = "/home/sberton2/Lavoro/projects/NP/220515/"
        # cwd = "/home/sberton2/Scaricati/np_ring/"

        # tile = 254
        # raster1_path = f"{cwd}mla_tiles/mla_t{tile}-DEM.tif" # MLA/tile_{tile}/DEMfile1.tif"
        raster1_path = f"{cwd}MLA/tile_{tile}/DEMfile1.tif"

        # raster2_path = f"{cwd}align/t{tile}-DEM-1e-4_150_to.tif"
        raster2_path = f"{cwd}align_transrot/t{tile}-DEM-aligned.tif"
        # raster2_path = f"{cwd}MLA/tile_{tile}/DEMfile1.tif"

        # raster2_path = f"{cwd}SFS/tile_{tile}/sfs_250/run-DEM-nodata-final.tif"
        # raster2_path = "/home/sberton2/Scaricati/np_ring/sfs_tiles/sfs_t13-DEM.tif"
        # raster1_path = "/home/sberton2/Scaricati/np_ring/DDAP_new/tile_13/sfs_250/run-DEM-final.tif" # "out/r60s_p0/Tmax_l0_it19.tif"
        # raster2_path = "/home/sberton2/Scaricati/np_ring/DDAP_new/tile_13_hires/sfs_150/run-DEM-final.tif" # "out/r60s_a09/Tmax_l0_it2.tif"
        psr_mask_path = "aux/mpsr_69N250M.tif"
        psr_index = 1

        path_diff = f"{cwd}diff/orig/"
        if not os.path.exists(path_diff):
            os.makedirs(path_diff)

        print(f"- processing tile_{tile}")

    elif body == "Moon":
        test = "r60sY_a02g0005c"
        cwd = "/home/sberton2/Lavoro/code/plapp-flux/examples/directflux/"
        raster1_path = f"out/{test}/Tmax_l0_it14.tif"
        # raster1_path = f"out/r60sY_p0/temp_max.tif"
        # raster2_path = f"out/r60sY_p0/diviner_temp_max.tif"
        raster2_path = f"out/r60sY_a02g0005b/Tmax_l0_it1.tif"
        psr_mask_path = "aux/LPSR_85S_060M_201608.tif"
        psr_index = 20000
        out = f"{cwd}out/{test}/const_vs_Tdep_a02g0005.png"  # "out/r60s_a09/Tmax_diff_vs_p0.png"

    raster1_ds = rxr.open_rasterio(raster1_path)
    raster2_ds = rxr.open_rasterio(raster2_path)
    print("- modeled dataset has been loaded")

    # # crs_moon_SP_stereo = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=km +a=1737.4e0 +b=1737.4e0 +no_defs'  # km, else for meters a*1000, b*1000
    # diviner_ds = diviner_ds.rio.write_crs(temp_max.rio.crs)
    # diviner_ds = diviner_ds.rio.clip_box(-80, -80, 80, 80)

    raster2_ds = raster2_ds.rio.reproject_match(raster1_ds)
    print("- both xarrays have been matched to same resolution and grid")

    if method == 'falsecolor':
        print("- Computing a composite RGB=[1,2,2] falsecolor blended image (grey=same, magenta/green=differences)")
        out = f"{path_diff}falsecol_t{tile}.png"  # "out/r60s_a09/Tmax_diff_vs_p0.png"

        raster1_ds["band"] = raster1_ds["band"]*0 + 1
        raster2_ds["band"] = raster2_ds["band"]*0 + 2

        raster3_ds = raster2_ds.copy() #*0
        raster3_ds["band"] = raster3_ds["band"]*0 + 3
        raster_comb = xr.concat([raster1_ds, raster3_ds, raster2_ds], dim='band')

        if debug:
            raster_comb.sel(band=1).plot.imshow(robust=True, cmap='Reds')
            plt.show()
            plt.close()
            raster_comb.sel(band=2).plot.imshow(robust=True, cmap='Greens')
            plt.show()
            plt.close()
            raster_comb.sel(band=3).plot.imshow(robust=True, cmap='Blues')
            plt.show()
            plt.close()

        raster_comb.plot.imshow(robust=True)
        plt.savefig(out)
        plt.show()
        plt.close()

    elif method == 'diff':
        print("- Computing differences between images (after alignment/interpolation)")
        out = f"{path_diff}diff_t{tile}.png"  # "out/r60s_a09/Tmax_diff_vs_p0.png"

        # not needed with rioxarray
        # raster1_ds = raster1_ds.rename({'band_data': var})
        # raster2_ds = raster2_ds.rename({'band_data': var})

        # mask nodata regions with default _FillValue
        raster1_ds = raster1_ds.where(raster1_ds.values != raster1_ds._FillValue)
        raster2_ds = raster2_ds.where(raster2_ds.values != raster2_ds._FillValue)

        diff = raster2_ds - raster1_ds
        print("- differences computed")

        # # apply PSR mask
        mask = xr.open_dataset(psr_mask_path, engine="rasterio")
        # print(mask.rio.crs)
        # exit()
        if body == "Mercury":
            mask = mask.rio.reproject_match(diff)
            if debug:
                mask.band_data.plot(robust=True, cmap="Greys")
                plt.show()

        # diff = diff.where(mask_matched != 20000)
        diff = diff.where(mask.band_data != psr_index)
        # print("- applied masked to differences")
        # diff = diff['band']
        diff.plot(robust=True, cmap=cc.cm.coolwarm) #, robust=True)

        diff = diff.data.squeeze().ravel()
        diff = diff[~(np.isnan(diff))]

        rms = np.linalg.norm(diff) / np.sqrt(len(diff))
        print(f"diff mean/std/rms:{diff.mean()}, {diff.std()}, {rms}")

        plt.title(f"{out.split('/')[-1]} - rms,avg(m):({int(rms)},{int(diff.mean())})")
        plt.savefig(out)

        plt.show()
        plt.close()

if __name__ == '__main__':
    tile_nums = sys.argv[1]
    tile_nums = [int(t) for t in tile_nums.split(',')]

    for tile in tile_nums:
        run(tile)