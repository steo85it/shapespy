import glob
import sys

import pandas as pd
import os
import numpy as np
import xarray as xr
import rioxarray
from matplotlib import pyplot as plt

from asp.functions import gdal_translate
from tools.align_normals.iterative_alignment_workflow import iterative_alignment_workflow
from tools.general_util import clip_and_resample_with_jit_cubic

if __name__ == '__main__':

    tileid = 8
    tdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/LDAP/craters25/"
    # imgdir = "/home/emazaric/nobackup/SHADOWCAM/nac/mosaicsp/_cuts/_CR/"
    # imgdir = "/explore/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_6/prj/ba_iter0/"
    imgdir = "/explore/nobackup/people/tmckenna/sfs_helper/examples/HLS/A3BA/proc/tile_0/prj/ba/" #sel_0/prj/ba_align/"
    # base_dem_path = os.path.join(tdir, 'aux', f"ldem_80s_final_adj_20mpp_surf.tif")
    # selection_df_path = os.path.join(tdir, 'aux', f"site_{tileid}.csv")
    selection_df_path = os.path.join("/explore/nobackup/people/tmckenna/sfs_helper/examples/HLS/A3BA/proc/tile_0",
                                     "rough_selection_0.csv")
    base_dem_path = os.path.join(tdir, 'aux', f"ldem_87s_final_adj_5mpp_surf.tif")
    # base_dem_path = "/home/emazaric/nobackup/SFS/CR24/cr24-sfs-dem.tif"
    targetmpp = 1

    # reference_box_path = glob.glob(os.path.join("/home/emazaric/nobackup/SHADOWCAM/nac/mosaicsp/_cuts/_CR/",
    #                                             f"average_mosaic*.tif"))[0]
    reference_box_path = os.path.join(tdir, f"site_{tileid}", "A3BA_000_crop.tif")

    # input_imgs = glob.glob(os.path.join(imgdir, '_crop1', f"*_crop1.tif"))
    # input_imgs = glob.glob(os.path.join(imgdir, "NAC_POLE_SOUTH_CM_*_P892S2250*_CR.tif"))
    # input_imgs = sorted(input_imgs, key = lambda x : int(x.split('CM_')[-1].split('_P892S')[0]))
    # input_imgs = glob.glob(os.path.join(imgdir, "*_map.tif"))

    # input_imgs = [input_imgs[x] for x in [0, 5, 11, 15, 20, 24, 30]] # np.arange(11, 24)]
    # img_sollon = {os.path.basename(x).split('.tif')[0]:[x.split("NAC_POLE_SOUTH_CM_")[-1].split('_P892S')[0]]
    #        for x in input_imgs}
    # df_img_sollon = pd.DataFrame.from_dict(img_sollon).T.astype('float').reset_index()
    # df_img_sollon.columns = ["img_name", "sslon"]

    selection_df = pd.read_csv(selection_df_path) #, sep='\s+')
    print(selection_df.columns)
    # input_imgs = [x.strip() for x in selection_df.img_name.values]
    input_imgs = ["M140876512RE", "M139098568LE", "M141426110LE", "M162247983LE",
                  "M146134701RE", "M142084336RE", "M131418183LE"]
    # Pixel and value for site_7/prj/test_5mpp/M146134701RE_map.tif: 1262 444 0.0131895
    # Pixel and value for site_7/prj/test_5mpp/M142084336RE_map.tif: 816 1209 0.0016216
    # Pixel and value for site_7/prj/test_5mpp/M131418183LE_map.tif: 926 1204 0.0204663

    print(len(input_imgs))

    tdir = os.path.join(tdir, f"site_{tileid}")
    os.makedirs(tdir, exist_ok=True)

    # prepare cropped and interpolated DEM
    prioridem_path = os.path.join(tdir, f"ldem_{tileid}.tif")
    if not os.path.exists(prioridem_path):
        # crop LDEM and images to box
        dem = xr.open_dataarray(base_dem_path, mask_and_scale=False).squeeze()
        # # only for 87 5mpp dem
        dem.coords['x'] = dem.coords['x'].values * 1e3
        dem.coords['y'] = dem.coords['y'].values * 1e3
        dem *= 1e3
        # only ASP OA dem
        # dem.coords['x'] = dem.coords['x'] - 1.
        # dem.coords['y'] = dem.coords['y'] + 4.

        reference_box = xr.open_dataarray(reference_box_path).squeeze()
        bbox = reference_box.rio.bounds()

        dem = dem.rio.clip_box(
                                minx=bbox[0],
                                miny=bbox[1],
                                maxx=bbox[2],
                                maxy=bbox[3],
                            )
        dem.rio.set_attrs({'scale_factor': 1}, inplace=True)
        dem_crop_path = os.path.join(tdir, f"ldem_{tileid}_clipped.tif")


        dem.rio.to_raster(dem_crop_path)
        gdal_translate(tdir, filin=dem_crop_path,
                       filout=prioridem_path,
                       tr=f"{targetmpp} {targetmpp}", r='cubicspline')
        dem = xr.open_dataarray(prioridem_path).squeeze()
        print(dem.rio.transform())
        print(dem)
        # dem.plot(robust=True)
        # plt.show()
        print("- dem clipped and resampled")
    else:
        dem = xr.open_dataarray(prioridem_path).squeeze()
        print("- clipped and resampled dem read")

    # crop and resample images
    for img in input_imgs:

        # img_path = os.path.join(tdir, 'prj', f'{img}.2m.16bit.tif')
        # img_path = os.path.join(imgdir, f'{img}.tif')
        img_path = os.path.join(imgdir, f'{img}_map.tif')
        img_clipped_path = os.path.join(tdir, 'prj', 'test_5mpp', f'{img}_map.tif')
        os.makedirs(os.path.dirname(img_clipped_path), exist_ok=True)
        if not os.path.exists(img_path):
            print(f"{img} does not exist. Skip.")
            continue

        if not os.path.exists(img_clipped_path):
            img_full = xr.open_dataarray(img_path).squeeze()
            # print("img_full crs", img_full.rio.crs)
            try:
                img_clipped, _ = clip_and_resample_with_jit_cubic(img_full, target=dem)
            except:
                print(f"image {img} does not overlap. skip.")
                continue

            # img_clipped.data = xr.where(img_clipped > 25, img_clipped.data, np.nan)
            # img_clipped.data = xr.where(img_clipped > 0.00001, img_clipped.data, np.nan)
            img_clipped.data = np.clip(img_clipped.data, a_min=0, a_max=None)
            # img_clipped.plot(robust=True)
            # plt.title(img_clipped_path.split('/')[-1].split('.tif')[0])
            # plt.show()
            if not np.nanmax(img_clipped.data) > 0.:
                print(f"- Exclude {img_clipped_path}:max_value=nan")
                continue

            print(f"- processing {img_clipped_path}...max_value:", np.nanmax(img_clipped.data))
            print("img_clipped crs", img_clipped.rio.crs)
            # img_clipped /= 255.
            img_clipped.rio.to_raster(img_clipped_path)

    input_imgs = [x for x in input_imgs if os.path.exists(
        os.path.join(tdir, 'prj', 'test_5mpp', f'{x}_map.tif'))]
    extraction_images = np.unique([x for x in input_imgs if x not in ['nan', np.nan]])
    extraction_images = extraction_images[:]
    extraction_images = ["M140876512RE", "M139098568LE", "M141426110LE", "M162247983LE",
                  "M146134701RE", "M142084336RE", "M131418183LE"]
    nimg = len(extraction_images)
    print(f"{nimg} images to process.")
    if nimg == 0:
        print("- No images to procees. Stop.")
        exit()

    iterative_alignment_workflow(tdir, extraction_images, selection_df, prioridem_path,
                                 coarsen=1, batch_size=10, percentage=5,
                                 iter_start=0, iter_stop=1, lambda_prior=1e-3)
