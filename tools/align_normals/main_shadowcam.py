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

    tileid = 1
    tdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/LDAP/shadowcam25/"
    base_dem_path = os.path.join(tdir, 'aux', f"ldem_80s_final_adj_20mpp_surf.tif")
    # base_dem_path = os.path.join(tdir, 'aux', f"SHADOWCAM_AMUNDSEN_N_WALL1.tif")
    targetmpp = 2
    bbox_dict = {'0':[197500,198500,-3500,-2500],
                 '1':[x*1e3 for x in [77,80,9,12]],
                 '2':[144343,149698,-15005,-8149]}
    bbox = bbox_dict[f"{tileid}"]

    selection_df_path = os.path.join(tdir, 'aux', f"site_{tileid}.csv")
    selection_df = pd.read_csv(selection_df_path, sep='\s+')
    input_imgs = [x.strip() for x in selection_df.img_name.values]
    print(input_imgs)

    tdir = os.path.join(tdir, f"site_{tileid}")

    # prepare cropped and interpolated DEM
    prioridem_path = os.path.join(tdir,f"ldem_0.tif")
    if not os.path.exists(prioridem_path):
        # crop LDEM and images to box
        dem = xr.open_dataarray(base_dem_path, mask_and_scale=False).squeeze()
        dem = dem.rio.clip_box(
                                minx=bbox[0],
                                miny=bbox[2],
                                maxx=bbox[1],
                                maxy=bbox[3],
                            )
        dem *= 1e3
        dem.rio.set_attrs({'scale_factor': 1}, inplace=True)
        dem_crop_path = f"{tdir}ldem_0_clipped.tif"

        dem.rio.to_raster(dem_crop_path)
        gdal_translate(tdir, filin=dem_crop_path,
                       filout=prioridem_path,
                       tr=f"{targetmpp} {targetmpp}", r='cubicspline')
        dem = xr.open_dataarray(prioridem_path).squeeze()
        print(dem.rio.transform())
        dem.plot(robust=True)
        plt.show()
    else:
        dem = xr.open_dataarray(prioridem_path).squeeze()

    # crop and resample images
    for img in input_imgs:
        if img not in ['M025991924S', 'M037777373S', 'M033061501S', 'M050678400S', 'M030707123S']:
            continue

        img_path = os.path.join(tdir, 'prj', 'orig', f'{img}.2m.16bit.tif')
        # img_path = os.path.join(tdir, 'prj', 'align', f'{img}_map.tif')
        img_clipped_path = os.path.join(tdir, 'prj', 'test_5mpp', f'{img}_map.tif')
        os.makedirs(os.path.dirname(img_clipped_path), exist_ok=True)
        # if not os.path.exists(img_path):
        #     print(f"{img} does not exist. Skip.")
        #     continue

        if not os.path.exists(img_clipped_path):
            img_full = xr.open_dataarray(img_path).squeeze()
            try:
                img_clipped, _ = clip_and_resample_with_jit_cubic(img_full, target=dem)
            except:
                print(f"- {img} does not overlap (or other error). Skip.")
                continue

            img_clipped.plot(robust=True)
            plt.title(img_clipped_path.split('/')[-1].split('.tif')[0])
            plt.show()
            print(img, np.nanmedian(img_clipped.data), np.nanmin(img_clipped.data), np.nanmax(img_clipped.data))

            img_clipped.rio.to_raster(img_clipped_path)

    input_imgs = [x for x in input_imgs if os.path.exists(
        # os.path.join(tdir, 'prj', 'align', f'{x}_map.tif'))]
                os.path.join(tdir, 'prj', 'test_5mpp', f'{x}_map.tif'))]

    extraction_images = np.unique([x for x in input_imgs if x not in ['nan', np.nan]])
    extraction_images = extraction_images[:]
    # extraction_images = ['M025991924S', 'M037777373S', 'M033061501S', 'M050678400S', 'M030707123S']
    nimg = len(extraction_images)
    print(f"{nimg} images to process.")
    if nimg == 0:
        print("- No images to procees. Stop.")
        exit()

    iterative_alignment_workflow(tdir, extraction_images, selection_df, prioridem_path,
                                 coarsen=1, batch_size=10, percentage=5,
                                 iter_start=0, iter_stop=1, lambda_prior=1)
