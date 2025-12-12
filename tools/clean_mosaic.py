import pandas as pd
from asp.functions import dem_mosaic, set_asp
from isis.functions import set_isis, calibrate_lrocnac
from sfs.preprocessing.preprocessing import load_project_img, load_calibrate_project_img
from asp.gen_csm import gen_csm_line
import sys
import glob
import os
import logging
from tqdm import tqdm
from p_tqdm import p_umap
from functools import partial
from sfs.config import SfsOpt
logging.basicConfig(level=logging.INFO)

opt = SfsOpt.get_instance()

aspdir = "/explore/nobackup/people/sberton2/.local/opt/StereoPipeline-3.4.0-2024-06-19-x86_64-Linux/"
isisdir = "/home/sberton2/nobackup/.conda/envs/isis72/"
isisdata = "/home/sberton2/nobackup/isis-data/"
set_asp(aspdir)
set_isis(isisdir, isisdata)


def max_lit_mosaic(imgs, dirnam, tr, max=None, output_prefix="", tif_compress="Deflate", bad_images=None):
    """
    Produce a maximum lit mosaic from a list of images, optionally excluding bad images.

    Parameters:
    - imgs: List of image paths to include in the mosaic.
    - dirnam: Directory for the mosaic output.
    - tr: Target resolution for the mosaic.
    - max: Max brightness setting (default is None).
    - output_prefix: Prefix for the output mosaic filename.
    - tif_compress: Compression setting for the TIFF output.
    - bad_images: Optional list of image names to exclude from the mosaic.
    """
    if bad_images:
        # Filter out bad images from `imgs`
        imgs = [img for img in imgs if os.path.basename(img).split('_map.tif')[0] not in bad_images]

    # Proceed with mosaic creation
    dem_mosaic(imgs=imgs,
               dirnam=dirnam,
               tr=tr,
               max=max,
               output_prefix=output_prefix,
               tif_compress=tif_compress)

if __name__ == '__main__':

    # retrieve input
    siteid = sys.argv[1] # 'A3CLS'
    tileid = sys.argv[2] # 6

    # set fundamental dirs
    # rootroot = f"/home/sberton2/nobackup/RING/code/sfs_helper/examples/HLS/{siteid}/"
    rootroot = f"/home/sberton2/nobackup/RING/code/sfs_helper/examples/sfs/Moon/{siteid}/"
    rootdir = f"{rootroot}root/"
    procdir = f"{rootroot}proc/tile_{tileid}/" #sel_0/"
    # bad_from_graph = f"{procdir}graph_0/bad_images_{tileid}.csv"
    bad_from_graph = f"/home/sberton2/nobackup/RING/code/sfs_helper/tools/graph_0/bad_images_{tileid}.csv"
    outfil = f"{procdir}max_lit_clean85p_{tileid}"

    # SfsOpt setup...
    opt.procroot = rootroot+"proc/"
    opt.resample_images = False
    opt.use_csm = True

    targetmpp = 2

    bundle_adjust_prefix = 'ba_iter0'
    filtered_tmp_selection = pd.read_csv(procdir+f'filtered_selection_{siteid}_{tileid}.csv')

    print(f"- We start with {len(filtered_tmp_selection)} images...")

    not_aligned_images_path = glob.glob(f"{procdir}not_aligned_{siteid}_{tileid}.parquet")[0]
    print(not_aligned_images_path)
    bad_images = pd.read_parquet(not_aligned_images_path)

    nacindex = f"{procdir}../../root/CUMINDEX.parquet"

    # only include images that have been bundle_adjusted
    prj_ba_imgs = [x.split('run-')[-1].split('.adjust')[0] for x in
                   glob.glob(f"{procdir}ba/run-*.adjust")]
    print(f"- We removed {len(filtered_tmp_selection) - len(filtered_tmp_selection.loc[filtered_tmp_selection.img_name.isin(prj_ba_imgs)])} images "
          f"previously excluded from bundle_adjusting.")
    filtered_tmp_selection = filtered_tmp_selection.loc[filtered_tmp_selection.img_name.isin(prj_ba_imgs)]
    print(f"- We are left with {len(filtered_tmp_selection)} images...")

    # remove not aligned images (usually overlaps with those identified by previous step)
    filtered_tmp_selection = filtered_tmp_selection.loc[
        ~filtered_tmp_selection.img_name.isin(bad_images['img'])]
    print(f"- We removed {len(bad_images)} not aligned images, we kept {len(filtered_tmp_selection)} selected ones.")

    # bad images from graph
    bad_from_graph = pd.read_csv(bad_from_graph)
    len_pre_bad_from_graph = len(filtered_tmp_selection)
    filtered_tmp_selection = filtered_tmp_selection.loc[
        ~filtered_tmp_selection.img_name.isin(bad_from_graph['image_name'])]
    print(f"- We removed {len_pre_bad_from_graph - len(filtered_tmp_selection)} new bad images from graph, we kept {len(filtered_tmp_selection)} selected ones.")

    quality_images = pd.read_parquet(nacindex)[['PRODUCT_ID', 'DATA_QUALITY_ID']]
    quality_images = quality_images.loc[quality_images.DATA_QUALITY_ID == 0]['PRODUCT_ID'].values
    quality_images = [qi.strip() for qi in quality_images]
    len_pre_quality_filter = len(filtered_tmp_selection)
    filtered_tmp_selection = filtered_tmp_selection.loc[filtered_tmp_selection.img_name.isin(quality_images)]
    print(f"- We removed {len_pre_quality_filter-len(filtered_tmp_selection)} images with quality flag > 0," 
          f" we kept {len(filtered_tmp_selection)} selected ones.")

    # retrieve list of images
    input_imgs = filtered_tmp_selection.img_name.values

    imgs_to_mosaic = [f"{procdir}prj/{bundle_adjust_prefix}/{x}_map.tif"
                      for x in input_imgs if len(glob.glob(f"{procdir}prj/{bundle_adjust_prefix}/{x}_map.tif"))>0]

    # and produce max_lit mosaic
    dem_mosaic(imgs=imgs_to_mosaic,
             dirnam=f"{procdir}",
             tr=targetmpp,
             max=None, output_prefix=f"{outfil}.tif",
             tif_compress='Deflate')
        
    
