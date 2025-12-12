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

#aspdir = "/home/sberton2/nobackup/.local/opt/StereoPipeline-3.3.0-Linux/"
aspdir = "/explore/nobackup/people/sberton2/.local/opt/StereoPipeline-3.4.0-2024-06-19-x86_64-Linux/"
isisdir = "/home/sberton2/nobackup/.conda/envs/isis72/"
isisdata = "/home/sberton2/nobackup/isis-data/"

siteid = sys.argv[1] # 'A3CLS'
tileid = sys.argv[2] # 6
#rootroot = f"/home/tmckenna/nobackup/sfs_helper/examples/HLS/{siteid}/"
rootroot = f"/home/sberton2/nobackup/RING/code/sfs_helper/examples/HLS/{siteid}/"
rootdir = f"{rootroot}root/"
procdir = f"{rootroot}proc/tile_{tileid}/" #sel_0/"
# iteration_dir = procdir #
iteration_dir = f"{procdir}lima_ba_1/iteration_1/"
#
set_asp(aspdir)
set_isis(isisdir, isisdata)

# SfsOpt setup...
opt.procroot = rootroot+"proc/"
opt.resample_images = False
opt.use_csm = True

targetmpp = 5
os.makedirs(f"{iteration_dir}sunbin_{targetmpp}/", exist_ok=True)

bundle_adjust_prefix = 'ba_iter0'
prioridem_path = f"/explore/nobackup/people/sberton2/RING/dems/A3_sites/ldem5mpp_tile_{tileid}.tif"
#filtered_tmp_selection = pd.read_csv(rootdir+f'lnac_A3{tileid}.in')
filtered_tmp_selection = pd.read_csv(procdir+f'final_selection_{tileid}_sel0.csv')
# filtered_tmp_selection = pd.read_csv(procdir+f'filtered_selection_{siteid}_{tileid}.csv')

print(f"- We start with {len(filtered_tmp_selection)} images...")

#procdir = f"/explore/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_{tileid}/"
not_aligned_images_path = glob.glob(f"{procdir}not_aligned_{siteid}_{tileid}.parquet")[0]
print(not_aligned_images_path)
bad_images = pd.read_parquet(not_aligned_images_path)

# print("not aligned images")
# print(bad_images)

nacindex = f"{procdir}../../root/CUMINDEX.parquet"

# only include images that have been bundle_adjusted
#prj_ba_imgs = [x.split('/')[-1].split('_map')[0] for x in
#               glob.glob(f"{procdir}prj/ba_iter0/*_map.tif")]  # does this get affected by imgs_to_remove somehow?
prj_ba_imgs = [x.split('run-')[-1].split('.adjust')[0] for x in
               glob.glob(f"{procdir}{bundle_adjust_prefix}/run-*.adjust")]  # does this get affected by imgs_to_remove somehow?
print(f"- We removed {len(filtered_tmp_selection) - len(filtered_tmp_selection.loc[filtered_tmp_selection.img_name.isin(prj_ba_imgs)])} images "
      f"previously excluded from bundle_adjusting.")
filtered_tmp_selection = filtered_tmp_selection.loc[filtered_tmp_selection.img_name.isin(prj_ba_imgs)]
print(f"- We are left with {len(filtered_tmp_selection)} images...")

# remove list of bad images
#to_remove = pd.read_csv(f"{procdir}bad_images_{tileid}.csv", sep=',').columns
#print(to_remove)
#filtered_tmp_selection = filtered_tmp_selection.loc[~filtered_tmp_selection.img_name.isin(to_remove)]
#print(f"- We removed {len(to_remove)} bad images and we are left with {len(filtered_tmp_selection)} images...")

# remove not aligned images (usually overlaps with those identified by previous step)
filtered_tmp_selection = filtered_tmp_selection.loc[
    ~filtered_tmp_selection.img_name.isin(bad_images['img'])]
print(f"- We removed {len(bad_images)} not aligned images, we kept {len(filtered_tmp_selection)} selected ones.")

quality_images = pd.read_parquet(nacindex)[['PRODUCT_ID', 'DATA_QUALITY_ID']]
quality_images = quality_images.loc[quality_images.DATA_QUALITY_ID == 0]['PRODUCT_ID'].values
quality_images = [qi.strip() for qi in quality_images]
len_pre_quality_filter = len(filtered_tmp_selection)
filtered_tmp_selection = filtered_tmp_selection.loc[filtered_tmp_selection.img_name.isin(quality_images)]
print(f"- We removed {len_pre_quality_filter-len(filtered_tmp_selection)} images with quality flag > 0," 
      f" we kept {len(filtered_tmp_selection)} selected ones.") 

for gp, df in filtered_tmp_selection.groupby('sol_lon'):

    # outfil = f"max_lit_{gp}_{gp+30}_CLR_{tileid}_ba_5mpp"
    outfil = f"max_lit_{gp}_{gp+30}_CLR_{tileid}_norm1_5mpp"
    
    if os.path.exists(f"{outfil}.tif"):
        logging.warning(f"- {gp} already processed. Skip.")
        continue

    input_imgs = df.img_name.values

    # check if all selected images have been pre-processed (glob takes a string, not a list)
    #assert len(glob.glob([f"{procdir}{x}.IMG" for x in input_imgs])) == len(glob.glob(
    #        [f"{procdir}prj/{bundle_adjust_prefix}/{x}_map.tif" for x in input_imgs])) + len(glob.glob(
    #        [f"{procdir}prj/{bundle_adjust_prefix}_unselected/{x}_map.tif" for x in input_imgs])), print(
    #            len(glob.glob([f"{procdir}{x}.IMG" for x in input_imgs])) == len(glob.glob(
    #        [f"{procdir}prj/{bundle_adjust_prefix}/{x}_map.tif" for x in input_imgs])) + len(glob.glob(
    #        [f"{procdir}prj/{bundle_adjust_prefix}_unselected/{x}_map.tif" for x in input_imgs])) )

    #bundle_adjust_prefix = "ba"
    # imgs_to_mosaic = [f"{procdir}prj/{bundle_adjust_prefix}/{x}_map.tif"
    #                   for x in df.img_name.values if len(glob.glob(f"{procdir}prj/{bundle_adjust_prefix}/{x}_map.tif"))>0]

    # use this for original/ba
    # imgs_to_mosaic = [f"{iteration_dir}prj/test_5mpp/{x}_map.tif"
    #                     for x in df.img_name.values if len(glob.glob(f"{iteration_dir}prj/test_5mpp/{x}_map.tif"))>0]
    # use this for new aligned
    imgs_to_mosaic = [glob.glob(f"{iteration_dir}excluded_images/bin_*/{x}/{x}_new.tif")[0]
                        for x in df.img_name.values if len(glob.glob(f"{iteration_dir}excluded_images/bin_*/{x}/{x}_new.tif"))>0]

    #imgs_to_mosaic = [f"{procdir}sel_0/prj/sfsdem/{x}_map.tif"
    #                  for x in df.img_name.values if len(glob.glob(f"{procdir}sel_0/prj/sfsdem/{x}_map.tif"))>0]
    # imgs_to_mosaic.extend([f"{procdir}sel_0/prj/ba_align_unselected/{x}_map.tif"
    #                       for x in df.img_name.values if len(glob.glob(f"{procdir}sel_0/prj/ba_align_unselected/{x}_map.tif"))>0])
    print("azimuth bin / num_imgs", f"{gp}-{gp+30} / ", len(imgs_to_mosaic))
    pd.DataFrame(imgs_to_mosaic).to_csv(iteration_dir+f"sunbin_{targetmpp}/{outfil}.csv")
    #continue

    # print(f"{procdir}sunbin_{targetmpp}/{outfil}.tif")
    # exit()

    # and produce max_lit mosaic
    if True or not os.path.exists(f"{iteration_dir}sunbin_{targetmpp}/{outfil}.tif"):
                          dem_mosaic(imgs=imgs_to_mosaic,
                                     dirnam=f"{iteration_dir}sunbin_{targetmpp}/",
                                     tr=targetmpp,
                                     max=None,
                                     output_prefix=f"{outfil}.tif",
                                     tif_compress='Deflate',
                                     # nodata_threshold=0.001
                                     )

    # and index map
    if True or not os.path.exists(f"{iteration_dir}sunbin_{targetmpp}/{outfil}_indmap.tif"):
                          dem_mosaic(imgs=imgs_to_mosaic,
                                     dirnam=f"{iteration_dir}sunbin_{targetmpp}/",
                                     tr=targetmpp,
                                     max=None, output_prefix=f"{outfil}_indmap.tif",
                                     tif_compress='Deflate',
                                     save_index_map=None,
                                     # nodata_threshold=0.001
                                     )

    # if True and len(imgs_to_mosaic) > 40:
    #     nsubmos = 5
    #     dirnam = f"{iteration_dir}sunbin_{targetmpp}/sub_{gp}_{gp+30}/"
    #     os.makedirs(dirnam, exist_ok=True)
    #     for i in range(nsubmos):
    #
    #         frac_ = int(len(imgs_to_mosaic)/nsubmos)
    #         # and produce max_lit mosaic + save list of images
    #         imgs_to_mosaic_frac = imgs_to_mosaic[i*frac_:(i+1)*frac_]
    #         pd.DataFrame(imgs_to_mosaic_frac).to_csv(dirnam+f"{outfil}_{i}.csv")
    #
    #         if not os.path.exists(f"{dirnam}{outfil}_{i}.tif"):
    #
    #             # and produce max_lit mosaic
    #             dem_mosaic(imgs=imgs_to_mosaic_frac,
    #                        dirnam=dirnam,
    #                        tr=targetmpp,
    #                        max=None, output_prefix=f"{outfil}_{i}.tif",
    #                        tif_compress='Deflate')
        
    
