import glob
import sys

import pandas as pd
import os
import numpy as np
import xarray as xr
import rioxarray
from matplotlib import pyplot as plt
from tqdm import tqdm

from asp.functions import image_align
from tools.align_normals.iterative_alignment_workflow import iterative_alignment_workflow
from tools.general_util import replace_with_symlink
from tools.align_normals.coordinates_operations import apply_transformation_to_da

if __name__ == '__main__':

    tileid = 2
    bdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/LDAP/shadowcam25/"
    base_dem_path = os.path.join(bdir, 'aux', f"ldem_80s_final_adj_20mpp_surf.tif")
    bbox_dict = {'0':[197000,199000,-4000,-2000],
                 '1':[x*1e3 for x in [77-0.5,80+0.5,9-0.5,12+0.5]],
                 '2':[144343,149698,-15005,-8149]}
    bbox = bbox_dict[f"{tileid}"]

    selection_df_path = os.path.join(bdir, 'aux', f"site_{tileid}.csv")
    selection_df = pd.read_csv(selection_df_path, sep='\s+')
    # input_imgs = [x.strip() for x in selection_df.img_name.values]
    input_imgs = ['M033061501S', 'M025991924S', 'M037777373S', 'M050678400S', 'M030707123S']

    ref_images = {'0':'M020032469S', '1':'M043680711S',
                  '2':'M037777373S'}
                  # '2': 'M033061501S'}
    ref_image = ref_images[f"{tileid}"]
    input_imgs = [ref_image] + np.unique([x for x in input_imgs if x != ref_image]).tolist()
    print(f"- We got {len(input_imgs)} images to process.")
    print(input_imgs)

    tdir = os.path.join(bdir, f"site_{tileid}")

    # crop and resample images
    for img in tqdm(input_imgs[:]):

        img_path = os.path.join(tdir, 'prj', 'orig', f'{img}.2m.16bit.tif')
        img_clipped_path = os.path.join(tdir, 'prj', 'clipped', f'{img}_map.tif')
        # img_clipped_path = os.path.join(tdir, f'{img}_map.tif')
        img_aligned_path = os.path.join(tdir, 'prj', 'align', f'{img}_map.tif')
        ref_aligned_path = os.path.join(tdir, 'prj', 'align', f'{ref_image}_map.tif')
        os.makedirs(os.path.dirname(img_clipped_path), exist_ok=True)
        os.makedirs(os.path.dirname(img_aligned_path), exist_ok=True)

        if not os.path.exists(img_clipped_path):

            img_full = xr.open_dataarray(img_path).squeeze()
            print(img_full)

            try:
                img_clipped = img_full.rio.clip_box(
                    minx=bbox[0],
                    miny=bbox[2],
                    maxx=bbox[1],
                    maxy=bbox[3],
                )
            except:
                print(f"- No overlap with {img}. Skip.")
                continue

            img_clipped.plot(robust=True)
            plt.title(img_clipped_path.split('/')[-1].split('.tif')[0])
            plt.show()
            img_clipped.rio.to_raster(img_clipped_path)
        else:
            print(f"{img} already clipped. Skip.")

        if img == ref_image:
            replace_with_symlink(img_aligned_path, img_clipped_path)
            print("This is my ref image.")
            continue

        print(ref_aligned_path, img_clipped_path)
        img0 = xr.open_dataarray(ref_aligned_path).squeeze()
        img1 = xr.open_dataarray(img_clipped_path).squeeze()

        robust_min, robust_max = np.nanpercentile(img0, [2, 98])
        print("img0", robust_min, robust_max)
        img0 = np.clip(img0, robust_min, robust_max)

        robust_min, robust_max = np.nanpercentile(img1, [2, 98])
        print("img1", robust_min, robust_max)
        img1 = np.clip(img1, robust_min, robust_max)

        img0 = img0 / np.nanmax(img0)
        img1 = img1 / np.nanmax(img1)

        fig, axes = plt.subplots(1, 2)
        img0.plot(ax=axes[0])
        img1.plot(ax=axes[1])
        plt.show()

        normalized_path = os.path.join(tdir, 'prj', 'normalized')
        os.makedirs(normalized_path, exist_ok=True)
        ref_aligned_path = os.path.join(normalized_path, f'{ref_image}_map.tif')
        img_clipped_path = os.path.join(normalized_path, f'{img}_map.tif')
        print(ref_aligned_path, img_clipped_path)
        img0.rio.to_raster(ref_aligned_path)
        img1.rio.to_raster(img_clipped_path)

        if not os.path.exists(img_aligned_path):

            img_output_dir = os.path.dirname(img_aligned_path)
            image_align(img_output_dir,
                        images=[ref_aligned_path, img_clipped_path],
                        output_prefix=os.path.join(img_output_dir, f"run-{img}"),
                        inlier_threshold=10,
                        alignment_transform="translation",
                        o=os.path.join(img_output_dir, f"run-{img}-align-intensities.tif"),
                        stdout=os.path.join(img_output_dir, f"log-{img}-ia.txt")
                        )

            # assert os.path.exists(f"run-{img}-transform.txt"), f"Issue with {img} align."
            if not os.path.exists(f"run-{img}-transform.txt"):
                print(f"- No transform for {img}. Skip.")
                continue

            df = pd.read_csv(os.path.join(img_output_dir, f"run-{img}-transform.txt"), header=None, index_col=None)
            df = df[0].str.split('\s+', expand=True)
            pixel_transformation = df.astype('float').values
            print(img)
            print(pixel_transformation)

            not_aligned_img = xr.open_dataarray(img_clipped_path).squeeze()
            aligned_img = apply_transformation_to_da(not_aligned_img, pixel_transformation)
            aligned_img.rio.to_raster(img_aligned_path)
        else:
            print(f"{img} already aligned. Skip.")
            print(img_aligned_path)
