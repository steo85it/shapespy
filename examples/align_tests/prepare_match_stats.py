import glob
import os
import shutil
import subprocess
from functools import partial
import logging

import pandas as pd
from p_tqdm import p_umap

import numpy as np

from isis.functions import set_isis
from asp import set_asp
from examples.align_tests.align_util import get_disparities

#aspdir = "/home/sberton2/.local/share/StereoPipeline-3.2.1-alpha-2023-01-22-x86_64-Linux/"
aspdir = "/explore/nobackup/people/sberton2/.local/opt/StereoPipeline-3.2.1-alpha-2023-01-24-x86_64-Linux/"
set_asp(aspdir)
isisdir="/home/sberton2/nobackup/.conda/envs/isis72/" 
isisdata="/home/sberton2/nobackup/isis-data/"
set_isis(isisdir, isisdata)

from sfs.config import SfsOpt

#from sfs_pipeline.sfs_pipeline_tools import get_tile_bounds

logging.basicConfig(level=logging.INFO)

#aspdir = SfsOpt.get("aspdir")
#isisdir = SfsOpt.get("isisdir")
#isisdata = SfsOpt.get("isisdata")
local = SfsOpt.get("local")
targetmpp = int(SfsOpt.get("targetmpp"))
ba_reduction_factor = SfsOpt.get("ba_reduction_factor")
debug = SfsOpt.get("debug")
procroot = SfsOpt.get("procroot")
datadir = SfsOpt.get("datadir") 
input_shp = SfsOpt.get("input_shp")
input_tif = SfsOpt.get("input_tif")
prioridem_full = SfsOpt.get("prioridem_full")


def match_fun(match_path, mapdir, outdir):

    print(match_path, mapdir, outdir)

    os.makedirs(outdir, exist_ok=True)

    # print(match_path, f"{match_path.split('.match')[0]}.txt")
    # check nb of matches
    if not os.path.exists(f"{match_path.split('.match')[0]}.txt"):
        subprocess.call(
            [f"{aspdir}bin/parse_match_file.py",
             match_path,
             f"{match_path.split('.match')[0]}.txt"])

    if not os.path.exists(f"{match_path.split('.match')[0]}.txt"):
        print(f"Does not exist: {match_path.split('.match')[0]}.txt. Return.")
        return
        
    # retrieve interesting info from ascii matches file
    with open(f"{match_path.split('.match')[0]}.txt") as input_file:
        head = [next(input_file) for _ in range(1)]
    nb_matches = int(head[0].split(' ')[0])

    if nb_matches < 200:
        print(f"- Just found {nb_matches} matches in {match_path}. Skip.")
        return

    #print(match_path)
    img_pair = ['M1'+x.split('M1')[-1]+'E' for x in match_path.split('run-')[-1].split('E.cal.echo')[:-1]]
    print(f'{img_pair}, {nb_matches}')
    
    # take 2 well aligned images
    img1 = f"{mapdir}{img_pair[0]}_map.tif"
    img2 = f"{mapdir}{img_pair[1]}_map.tif"

    tmpdir = f"{outdir}{img_pair[0]}_{img_pair[1]}/"
    os.makedirs(tmpdir, exist_ok=True)
    
    # ds2 = xr.load_dataset(img2).isel({"band": 0})


    # add dx or dy to one of them
    # ds2.coords['x'] = ds2.coords['x'].values + 0.5
    # ds2.coords['y'] = ds2.coords['y'].values + 0.2

    # save and compare by eye
    # moved_img = f"{procdir}mv/M183030152RE_map.tif"
    # ds2.rio.to_raster(moved_img)

    # check disparities
    if not os.path.exists(img1):
        print(f"{img1} does not exist. Skip.")
        return

    img1_ = f"{tmpdir}{img1.split('/')[-1]}"
    if os.path.islink(img1_):
        os.remove(img1_)
    os.symlink(img1, img1_)

    img2_ = f"{tmpdir}{img2.split('/')[-1]}"
    if os.path.islink(img2_):
        os.remove(img2_)
    os.symlink(img2, img2_)
    # print(img1_, img2_)
    # exit()
    # get disp

    #try:
    if True:
        outpng, xy_residuals = get_disparities(img1_, img2_, f"{tmpdir}")
        #print(outpng)
    #except:
    #    print(f"Issue with {img_pair}. Skip")
    #    return
        
    #clean up
    #[os.remove(x) for x in glob.glob(f"{tmpdir}*.vwip")]
    #[os.remove(x) for x in glob.glob(f"{tmpdir}*debug.png")]
    shutil.rmtree(tmpdir)
    
    # save stats
    residuals = np.linalg.norm(xy_residuals, axis=0)
    resid_dict = {}
    resid_dict[f"{img_pair[0]}_{img_pair[1]}"] = {'img1': img_pair[0], 'img2': img_pair[1],
                                                  'mean': np.mean(residuals), 'median': np.median(residuals), 'std': np.std(residuals),
                                                  'mean_x': np.mean(xy_residuals[0, :]), 'median_x': np.median(xy_residuals[0, :]), 'std_x': np.std(xy_residuals[0, :]),
                                                  'mean_y': np.mean(xy_residuals[1, :]), 'median_y': np.median(xy_residuals[1, :]), 'std_y': np.std(xy_residuals[1, :]),
                                                  'nb_matches': len(residuals), 'nb_ba_matches': nb_matches,
                                                  '%>1.5': len(residuals[np.where(residuals > 1.5)]) / len(residuals) * 100.,
                                                  'resx': xy_residuals[0,:].tolist(), 'resy': xy_residuals[1,:].tolist()}
    print(residuals)
    print(resid_dict[f"{img_pair[0]}_{img_pair[1]}"])
    exit()
    return resid_dict


def prepare_match_stats(tileid, prefix, img_sublist, outdir, procdir=None):

    if procdir == None:
        procdir = f"{procdir}tile_{tileid}/" 
    outdir = f"{procdir}stats/{prefix}"
    os.makedirs(outdir, exist_ok=True)

    # if os.path.isdir(f"{procdir}mv/"):
    #     shutil.rmtree(f"{procdir}mv/")
    # os.mkdir(f"{procdir}mv/")

    # match_path = f"{outdir}run-M190092557RE.cal.echo.ba__M1341071771LE.cal.echo.ba-clean.match"
    # match_files = glob.glob(f"{procdir}ba/run-*-clean.match")[:]
    match_files = glob.glob(f"{procdir}{prefix}run-*cal.echo-clean.match")[:]
    #print(f"{outdir}run-*-clean.match")
    print(len(match_files))
    #exit()
    
    imgs = pd.read_csv(f"{procdir}final_selection_{tileid}.csv").PRODUCT_ID.str.strip().values
    print(len(imgs))

    if img_sublist != None:
        print(f"- Reducing matches to sublist of images {img_sublist}.")
        subl_imgs = pd.read_csv(img_sublist).PRODUCT_ID.str.strip().values
        imgs = [x for x in imgs if x in subl_imgs]
    print(len(imgs))
        
    # only select match files between images contained in list
    match_files_sel = []
    imgs_in_match_file = []
    for match_path in match_files[:50]:
        #print(match_path)
        img_pair = ['M1'+x.split('M1')[-1]+'E' for x in match_path.split('run-')[-1].split('E.cal.echo')[:-1]]
        #print(f'{img_pair}')
        if (img_pair[0] in imgs) & (img_pair[1] in imgs):
            match_files_sel.append(match_path)
            #match_files_sel.append(match_path)
            imgs_in_match_file.extend(img_pair)
        
    match_files = match_files_sel[:]
    #print(match_files)
    #match_files = [x for x in match_files_sel if x in ["/explore/nobackup/people/sberton2/RING/code/sfs_helper/examples/Lunar_SP/DM2/proc/tile_5/ba/run-M141928184LE.cal.echo.ba__M111220875LE.cal.echo.ba-clean.match"]] # test
    print(f"- Total number of match files to process: {len(match_files)}")
    print(f"- Total images in match files: {len(set(imgs_in_match_file))}")

    out = p_umap(partial(match_fun, outdir=f"{procdir}{prefix}", mapdir=f"{procdir}prj/{prefix}"),
                 match_files, total=len(match_files)) #, num_cpus=5)

    resid_dict = {k: v for x in out if x is not None for k, v in x.items()}

    # clean up
    [os.remove(x) for x in glob.glob(f"{procdir}{prefix}*.vwip")]
    [os.remove(x) for x in glob.glob(f"{procdir}{prefix}*debug.png")]

    #print(resid_dict)
    resid_df = pd.DataFrame.from_dict(resid_dict).T
    print(resid_df)
    resid_df.to_csv(f"{outdir}{prefix[:-1]}_match_stats_.csv")
    
if __name__ == '__main__':

    prefix = "ba2/"
    tileid = 0
    
    #procdir = "/home/sberton2/Lavoro/projects/Lunar_SP/DM2/proc_test/tile_4/"
    procdir = f"/explore/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/CH3/proc/tile_{tileid}/"
    outdir = f"{procdir}stats/{prefix}"
    img_sublist = f"{procdir}../tile_0/final_selection_0.csv"

    prepare_match_stats(tileid, prefix, img_sublist, outdir, procdir)
