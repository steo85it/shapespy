import glob
import os.path
import shutil

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import geopandas as gpd
from rasterio._io import Resampling
from tqdm import tqdm
import xarray as xr
from shapely.geometry import box
#import meshio

from functools import partial
from p_tqdm import p_umap

from examples.align_tests.align_util import get_disparities
from utils.download_img import download_img
# executor is the submission interface (logs are dumped in the folder)
from asp import image_align, set_asp, mapproject, bundle_adjust
from isis.functions import calibrate_lrocnac, set_isis, reduce as isis_reduce
from utils.gridding import new_grid
from sfs.processing import rms

local = False
crs_moon_lonlat = "+proj=lonlat +units=m +a=1737.4e3 +b=1737.4e3 +no_defs"
crs_stereo = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=km +a=1737.4e3 +b=1737.4e3 +no_defs'  # km, else for meters a*1000, b*1000
crs_stereo_meters = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=m +a=1737.4e3 +b=1737.4e3 +no_defs'  # km, else for meters a*1000, b*1000

if local:
    pdir = "/home/sberton2/Lavoro/projects/Lunar_SP/DM2/proc_test/tile_4/"
    # lowres_path = glob.glob(f"{pdir}../RDG/lowres_map/*.map.tif")
    lowres_path = glob.glob(f"{pdir}prj/2mpp/*_map.tif")
    # cumindex = pd.read_pickle(f"{pdir}../../../CUMINDEX_LROC.pkl")
    cumindex = pd.read_csv(f"{pdir}CUMINDEX_small.csv") #, index_col=0)
    prioridem_path = f"{pdir}ldem_4.tif"
    datadir = pdir

    isisdir = "/home/sberton2/.local/share/spack/opt/spack/linux-linuxmint20-icelake/gcc-9.3.0/miniconda3-23.1.0-ea3utcgp3ox657difqk4z5hatopjwpmj/envs/isis/"
    isisdata = "/home/sberton2/Scaricati/ISIS3/ISISDATA/"
    aspdir = "/home/sberton2/.local/share/StereoPipeline-3.2.1-alpha-2023-01-22-x86_64-Linux/"
else:
    pdir = "/explore/nobackup/people/sberton2/RING/code/sfs_helper/examples/Lunar_SP/DM2/proc/tile_6/"
    datadir = f'{os.environ["HOME"]}/nobackup/RING/data/LROC/'
    prioridem_path = f"{pdir}ldem_6.tif"
    lowres_path = glob.glob(f"{pdir}../RDG/lowres_map/*.map.tif")
    lowres_imgs = [x.split('/')[-1].split('.map.tif')[0] + 'E' for x in lowres_path]
    cumindex = pd.read_pickle(f'{os.environ["HOME"]}/nobackup/RING/code/sfs_helper/examples/Lunar_SP/RDG/root/CUMINDEX_LROC.pkl')

    aspdir = "/explore/nobackup/people/sberton2/.local/opt/StereoPipeline-3.2.1-alpha-2023-01-24-x86_64-Linux/"
    isisdir = f"{os.environ['HOME']}/nobackup/.conda/envs/isis72/"
    isisdata = f"{os.environ['HOME']}/nobackup/isis-data"

set_asp(aspdir)
set_isis(isisdir, isisdata)

num_threads = 9


def stuff():

    # create useful dirs

    if os.path.exists(f"{pdir}tmp/"):
        shutil.rmtree(f"{pdir}tmp/")
    os.makedirs(f"{pdir}tmp/")

    if os.path.exists(f"{pdir}log_slurm/"):
        shutil.rmtree(f"{pdir}log_slurm/")

    # executor = submitit.AutoExecutor(folder=f"{pdir}log_slurm")
    # # set timeout in min, and partition for running the job
    # executor.update_parameters(  # slurm_account='j1010',
    #     slurm_name="lro_off",
    #     # slurm_partition="aiub",
    #     slurm_cpus_per_task=num_threads,
    #     slurm_nodes=1,
    #     slurm_time=60 * 24,  # minutes
    #     slurm_mem='9G',
    #     slurm_array_parallelism=20)

    # ** Load data
    # -------------
    # select from CUMINDEX all the available lowres images
    lowres_imgs = [x.split('/')[-1].split('_map.tif')[0] for x in lowres_path]

    # strip leading/trailing spaces from image name
    cumindex['PRODUCT_ID'] = cumindex[['PRODUCT_ID']].apply(lambda x: x.str.strip())
    # only select polar images (where we have all longitudes -
    # although also checking limited longitudes towards the equator is interesting)
    # print(len(cumindex))
    # # cumindex = cumindex.loc[cumindex['CENTER_LATITUDE'] < -80]
    # # cumindex = cumindex.loc[cumindex['INCIDENCE_ANGLE'] < 92.]
    # #
    # # cumindex = cumindex.loc[cumindex['PRODUCT_ID'].isin(lowres_imgs)]
    # # cumindex = cumindex.sort_values(by='PRODUCT_ID')
    # print(f"- Processing {len(cumindex)} images.")
    #
    # # just select 2 images to test
    # cumindex = cumindex.loc[cumindex.PRODUCT_ID.isin(lowres_imgs)]
    # # cumindex.to_csv(f"{pdir}../CUMINDEX_small.csv")
    # print(cumindex[['PRODUCT_ID', 'INCIDENCE_ANGLE', 'SUB_SOLAR_AZIMUTH', 'SUB_SOLAR_LONGITUDE']])
    # # exit()
    #
    # # download_img(cumindex.loc[:, 'FILE_SPECIFICATION_NAME'].str.strip().values[:],
    # #              source_url='http://pds.lroc.asu.edu/data/', out=datadir)
    # for img in cumindex.PRODUCT_ID.values:
    #     # if os.path.exists(f"{pdir}{img}.IMG"):
    #     #     os.remove(f"{pdir}{img}.IMG")
    #     # os.symlink(f"{datadir}{img}.IMG", f"{pdir}{img}.IMG")
    #     start = time.time()
    #
    #     # calibrate_lrocnac(img, dirnam=pdir)
    #
    #     # dstripe(from_=f"{img}.cal.echo.cub", to=f"{img}.cal.clean.cub", dirnam=pdir)
    #
    #     # cut roi from cube (doesn't work)
    #     # ds = xr.load_dataset(f"{pdir}mask_bounds.tif")
    #     # minx, miny, maxx, maxy = ds.rio.bounds()
    #     # minlon, minlat, maxlon, maxlat = gpd.GeoSeries(box(minx, miny, maxx, maxy), crs=crs_stereo_meters).to_crs(crs_moon_lonlat).total_bounds
    #     # maptrim(from_=f"{pdir}{img}.cal.echo.cub", to=f"{pdir}{img}.cal.trim.cub", dirnam=pdir,
    #     #         mode='both', minlat=minlat, maxlat=maxlat, minlon=4., maxlon=4.2)
    #
    #     # # get lowres incidence angle map
    #     # isis_reduce(from_=f"{img}.cal.echo.cub", to=f"{img}.cal.red.cub", algorithm="average",
    #     #             dirnam=pdir, sscale=50, lscale=50)
    #     # # mapproject(from_=f"{pdir}{img}.cal.red.cub",
    #     # #                to=f"{pdir}prj/{img}_map.tif",
    #     # #                dem=prioridem_path, dirnam=pdir)
    #     #
    #     # phocube(from_=f'{img}.cal.red.cub', to=f'{img}.cal.pho.cub', dirnam=pdir,
    #     #         phase='no', emission='no', incidence='yes', localincidence='yes',
    #     #         longitude='no', latitude='no', localtime='yes')
    #     #
    #     # os.makedirs(f"{pdir}prj/pho/", exist_ok=True)
    #     #
    #     # cam2map(from_=f"{pdir}{img}.cal.pho.cub",
    #     #         to=f"{pdir}prj/pho/{img}_map",
    #     #         resolution=50, pixres='MPP',
    #     #                # dem=prioridem_path,
    #     #         dirnam=pdir)
    #     # shutil.move(f"{pdir}prj/pho/{img}_map.cub", f"{pdir}prj/pho/{img}_map.tif")
    #     #
    #     # # read projected incidence angle
    #     # ds = xr.load_dataset(f"{pdir}prj/pho/{img}_map.tif")
    #     # print(ds)
    #     # ds.sel({'band': 2}).band_data.plot() # local incidence angle
    #     # plt.show()
    #     #
    #     # ds.sel({'band': 3}).band_data.plot() # local sun angle
    #     # plt.show()
    #     # # print(f'done after {round(time.time() - start, 2)} seconds.')
    #
    # # some plots
    # # cumindex['SUB_SOLAR_LONGITUDE'].hist()
    # # plt.show()

    # TMP just for testing
    cumindex = cumindex.loc[cumindex.PRODUCT_ID.isin(lowres_imgs)]
    print(cumindex.PRODUCT_ID)
    # exit()
    # - choose a reference image among the chosen lot overlapping the area
    sorted_imgs = cumindex.sort_values(by='SUB_SOLAR_LONGITUDE')
    print(sorted_imgs[['PRODUCT_ID', 'INCIDENCE_ANGLE', 'SUB_SOLAR_AZIMUTH', 'SUB_SOLAR_LONGITUDE']])
    imgs = sorted_imgs.PRODUCT_ID.values[:]

    # prepare list of matching pairs
    csvfil = f"{pdir}stats/ba/*match*.csv"
    df_list = []
    for filin in tqdm(glob.glob(csvfil)):
        df_list.append(pd.read_csv(filin, index_col=0))

    df = pd.concat(df_list)
    dfred = df.loc[:, ['img1', 'img2', 'median_x', 'median_y', 'nb_matches', 'nb_ba_matches']]
    print(dfred.index)
    imgs = [x for x in list(set(dfred.img1.tolist()+dfred.img2.tolist())) if x in imgs]
    # print(len(imgs))
    # exit()
    #
    # prev_adj = "ia_7/run"
    # indir = "ia_7" # "2mpp"
    # outdir = "ia_8"
    # ref_img_idx = 0
    # nmatches_rank = 1
    # # - loop over all other images in forward order of subsolar longitude (starting from the reference image long) looking for matches and compute xy-offsets to align
    # # rearrange starting from reference image
    # imgs = np.hstack([imgs[ref_img_idx:], imgs[:ref_img_idx]]).tolist()
    # print(imgs)


def align_as_chain(imgs, indir, outdir, nmatches_rank=0, prev_adj=None, aligned=[]):

    # prepare list of matching pairs
    csvfil = f"{pdir}stats/ba/*match*.csv"
    print(csvfil)
    print(glob.glob(csvfil))
    assert len(glob.glob(csvfil)) > 0
    
    df_list = []
    for filin in tqdm(glob.glob(csvfil)):
        df_list.append(pd.read_csv(filin, index_col=0))

    df = pd.concat(df_list)
    dfred = df.loc[:, ['img1', 'img2', 'median_x', 'median_y', 'nb_matches', 'nb_ba_matches']]
    print(dfred.index)
    imgs = [x for x in list(set(dfred.img1.tolist()+dfred.img2.tolist())) if x in imgs]

    if len(imgs) == 0:
        print("No images to process.")
        return

    os.makedirs(f"{pdir}{outdir}/", exist_ok=True)
    os.makedirs(f"{pdir}prj/{outdir}/", exist_ok=True)

    
    #aligned = []
    problem_imgs = []
    for i in range(len(imgs)):

        # print(dfred.loc[dfred.index.str.contains(imgs[ref_img_idx])])
        print("# Looking for a new pair...")
        print("- Aligned list:", aligned)
        
        not_yet_aligned = [x for x in imgs if x not in aligned]
        print("- Not yet aligned:", not_yet_aligned)
        print(f"* Status: {len(aligned)} aligned / {len(not_yet_aligned)} not yet.")
        
        # select the next reference image among the not aligned ones
        for img_to_align in not_yet_aligned:

            imgA = None
            imgB = None
            
            print(f"Tentative imgs to align: {img_to_align}")

            pairs_df = dfred.loc[dfred.index.str.contains(img_to_align)].sort_values(by='nb_ba_matches', ascending=False)
            # reduce to the available images
            pairs_df = pairs_df.loc[(pairs_df.img1.isin(imgs)) & (pairs_df.img2.isin(imgs))]
            # reduce to pairs where at least one image is in the aligned list (or reference image)
            if len(aligned) > 0:
                pairs_df = pairs_df.loc[(pairs_df.img1.isin(aligned)) | (pairs_df.img2.isin(aligned))]

            # check if we still have pairs left
            if len(pairs_df) == 0:
                print(f"{img_to_align} does not overlap with any aligned images. Cycle to next image.")
                continue
                
            print(pairs_df[['nb_matches', 'nb_ba_matches']].head())

            # are there elements/pairs in the selection?
            assert len(pairs_df) > 0

            # min_matches = min(pairs_df.values[0, -2:])
            min_matches = pairs_df.nb_matches.values[0]
            
            print(f"min_match gen {img_to_align}, {min_matches}")
            if min_matches < 2000:
                # remove ref_img from list
                print(f"Not enough matches for {img_to_align} ({min_matches}). Skip.")
                imgs = [x for x in imgs if x != img_to_align]
                continue

            # take the option with most matches where not both images (but at least one) are already aligned
            if len(aligned) > 0:
                pairs_sel = pairs_df.loc[np.logical_xor(pairs_df.img1.isin(aligned), pairs_df.img2.isin(aligned))]
            else: # except at first iter or if no image has yet been aligned
                pairs_sel = pairs_df.copy()

            # check if reference overlaps with any aligned image
            if len(pairs_sel) == 0:
                print(f"{img_to_align} does not overlap already aligned images. Cycle to next image.")
                continue
            else:
                print(f"Most overlaps with {img_to_align}:\n", pairs_sel[['nb_matches', 'nb_ba_matches', 'median_x', 'median_y']].head())

            # remove pairs which already agree too well. Add supposed image to align to list of well aligned.
            pairs_sel_bad = pairs_sel.loc[(abs(pairs_sel.median_x) > 0.1) | (abs(pairs_sel.median_y) > 0.1)]
            if len(pairs_sel_bad) == 0:
                print(f"{img_to_align} already aligns well with all aligned images. Add to aligned images and cycle.")
                aligned = list(set(aligned + [img_to_align]))

                # copy mapprojected from previous iter
                if os.path.islink(f"{pdir}prj/{outdir}/{img_to_align}_map.tif"):
                    os.remove(f"{pdir}prj/{outdir}/{img_to_align}_map.tif")
                if not os.path.exists(f"{pdir}prj/{outdir}/{img_to_align}_map.tif"): # small hack
                    os.symlink(f"{pdir}prj/{indir}/{img_to_align}_map.tif", f"{pdir}prj/{outdir}/{img_to_align}_map.tif")

                continue
            else:
                pairs_sel = pairs_sel_bad
            
            # try pairing with the n-th match ranked by nmatches
            for ranked in np.arange(nmatches_rank, -1, -1):
                #print(ranked)
                imgA, imgB = pairs_sel.values[min(len(pairs_sel)-1, ranked), :2]
                min_matches_with_aligned = min(pairs_sel.values[min(len(pairs_sel)-1, ranked), -2:-1]) # selecting local matches (no BA)
                # if enough matches, we have our pair, else return to better match
                if min_matches_with_aligned < 2000:
                    print(f"Not enough matches for {img_to_align} at #{ranked} ({min_matches_with_aligned}). Go back.")
                    # just cycle, get back to that later
                    continue
                else:
                    print(f"We got enough matches for {imgA} and {imgB} (#{ranked}) ({min_matches_with_aligned}). "
                          f"Let's use this.")
                    break

            # check if we got enough matches (should be done on full sel list)
            if min_matches_with_aligned <= 100:
                # remove ref_img from list
                print(f"Not enough matches for {img_to_align} ({min_matches_with_aligned}). It is no good reference image.")
                imgs = [x for x in imgs if x != img_to_align]
                continue

            if (imgB is None) or (imgA is None):
                print("- We selected ({imgA}, {imgB}): weird! Add remaining images to 'bad' and return.")
                problem_imgs.append(not_yet_aligned)
                return
            
            # if we got here, we really want to use that image
            break

        # we have a reference image! yuppie!
        print("Reference image, expected matches, imgB, imgA:", img_to_align, min_matches_with_aligned, imgA, imgB)
        assert min_matches_with_aligned > 2000

        # definitely not elegant, but the idea is that we want to use the aligned image as reference
        # when i==0, ref_img should be used as reference
        if imgA == img_to_align:
            imgB_ = imgA
            imgA = imgB
            imgB = imgB_

        # copy mapprojected imgA to ia_f folder (first image only, then aligned images will be there automatically)
        if i == 0 or len(aligned) == 0:
            if os.path.islink(f"{pdir}prj/{outdir}/{imgA}_map.tif"):
                os.remove(f"{pdir}prj/{outdir}/{imgA}_map.tif")
            if not os.path.exists(f"{pdir}prj/{outdir}/{imgA}_map.tif"):
                os.symlink(f"{pdir}prj/{indir}/{imgA}_map.tif", f"{pdir}prj/{outdir}/{imgA}_map.tif")

            # generate fake adjust for ref_img (for subsequent iters, equal to 0 or to adjust from previous iter)
            if prev_adj == None:
                with open(f"{pdir}{outdir}/run-{imgA}.adjust", 'w', encoding='utf-8') as f:
                    f.write(f'0 0 0')
                    f.write(f'1 0 0 0')
            else:
                if False and prev_adj == "ba/run": # when starting from BA
                    if os.path.islink(f"{pdir}{indir}/run-{imgA}.adjust"):
                        os.remove(f"{pdir}{indir}/run-{imgA}.adjust")
                    os.symlink(f"{pdir}{indir}/run-{imgA}.cal.echo.ba.adjust", # when starting from BA (should be standard)
                               f"{pdir}{indir}/run-{imgA}.adjust")

                shutil.copy(f"{pdir}{indir}/run-{imgA}.adjust", # this should work thanks to the link at i=0, and then from IA results
                            f"{pdir}{outdir}/run-{imgA}.adjust")

    #
    #
    #
    # exit()
    #
    # # loop through subsequent pairs in forward order
    # imgs_tmp = imgs
    # for imgA, imgB in itertools.combinations(imgs_tmp, 2):
    #
    #     if imgA != imgs_tmp[0]:
    #         print(f"{imgA} already aligned. Skip.")
    #         continue
        print(f"Currently processing {imgA}_{imgB} (aligning {imgB} to {imgA}).")
    #
    #     if f"{imgA}_{imgB}" in dfred.index:
    #         print(dfred.loc[f"{imgA}_{imgB}"])
    #         if dfred.loc[f"{imgA}_{imgB}"].nb_matches < 100:
    #             print(f"Too few matches between {imgA} and {imgB}. Skip.")
    #             continue
    #     elif f"{imgB}_{imgA}" in dfred.index:
    #         print(dfred.loc[f"{imgB}_{imgA}"])
    #         if dfred.loc[f"{imgB}_{imgA}"].nb_matches < 100:
    #             print(f"Too few matches between {imgB} and {imgA}. Skip.")
    #             continue
    #     else:
    #         print(f"{imgA}_{imgB} not in ba_matches list. Skip.")
    #         continue
    #
    #     # it seems that we found a good option, let's pass to next image
    #     imgs_tmp = imgs[1:]
    #     print(f"New list: {imgs_tmp}")
        os.makedirs(f"{pdir}{outdir}/", exist_ok=True)

        # ########################
        if True: # i > 1:
            print(f"{pdir}prj/{outdir}/{imgA}_map.tif")
            if not os.path.exists(f"{pdir}prj/{outdir}/{imgA}_map.tif") and \
               not os.path.islink(f"{pdir}prj/{outdir}/{imgA}_map.tif"):
                   print(f"Mapprojected reference image {imgA} does not exist. Check.")
                   exit()

            image_align(pdir, images=[f"{pdir}prj/{outdir}/{imgA}_map.tif", f"{pdir}prj/{indir}/{imgB}_map.tif"],
                            output_prefix=f"{pdir}{outdir}/run-{imgA}-{imgB}",
                            inlier_threshold=5000,
                            ecef_transform_type="translation",
                            dem1=prioridem_path, #f"{pdir}../LDEM_60S_120M.tif",
                            dem2=prioridem_path, #f"{pdir}../LDEM_60S_120M.tif",
                            o=f"{pdir}{outdir}/run-{imgA}-{imgB}-align-intensity.tif",
                            stdout=f"{pdir}{outdir}/run-{imgA}-{imgB}.out")

            try:
                # read cartesian shift
                df = pd.read_csv(f"{pdir}{outdir}/run-{imgA}-{imgB}-ecef-transform.txt", header=None, index_col=None)
                df = df[0].str.split('\s+', expand=True)
                df = df.astype('float')
                # if identity, something went wrong
                assert np.max(np.abs(df.values - np.identity(4))) > 1.e-12
                xyz_ecef = df.iloc[:-1, -1].values

                # read image plan shift
                xy = pd.read_csv(f"{pdir}{outdir}/run-{imgA}-{imgB}-transform.txt",
                                 header=None, sep='\s+').iloc[:2, -1].values
                # xy = xy * 1. * targetmpp # units seem to be already meters... weird
                print(xyz_ecef)
                print(xy)
            except:
                print(f"Issue with {imgA}_{imgB}. Quit.")
                break

            if prev_adj != None:
                bundle_adjust([f"{imgB}.cub"], prioridem_path, dirnam=pdir,
                              num_passes=1, apply_initial_transform_only=True,
                              input_adjustments_prefix=prev_adj,
                              output_prefix=f"{outdir}/run",
                              parallel=False, stdout='tst_ba.log',
                              initial_transform=f"{pdir}{outdir}/run-{imgA}-{imgB}-ecef-transform.txt")
            else:
                bundle_adjust([f"{imgB}.cub"], prioridem_path, dirnam=pdir,
                              num_passes=1, apply_initial_transform_only=True,
                              output_prefix=f"{outdir}/run",
                              parallel=False, stdout='tst_ba.log',
                              initial_transform=f"{pdir}{outdir}/run-{imgA}-{imgB}-ecef-transform.txt")


            if not os.path.exists(f"{pdir}{outdir}/run-{imgB}.adjust"):
                print(f"Issue with ba at {imgB}. Skip.")
                print(f"{pdir}{outdir}/run-{imgB}.adjust does not exist.")
                exit() # continue

            print(f"- Mapprojecting {imgB}")
            if not os.path.exists(f"{pdir}prj/{outdir}/{imgB}_map.tif"): # hack
                mapproject(from_=f"{pdir}{imgB}.cub", bundle_adjust_prefix=f"{outdir}/run",
                       to=f"{pdir}prj/{outdir}/{imgB}_map.tif",
                       #nodes_list=f"{pdir}../../../tmp_nodeslist", threads=num_threads, #tr=10,
                       dem=prioridem_path, dirnam=pdir, stdout='tst_prj.log')
            print("Done!")
        ###########################
            # get disp pre-ia
            os.makedirs(f"{pdir}ip_test/", exist_ok=True)
            outpng, (pre_res_x, pre_res_y) = get_disparities(f"{pdir}prj/{indir}/{imgA}_map.tif",
                                                f"{pdir}prj/{indir}/{imgB}_map.tif",
                                                f"{pdir}ip_test/")
            shutil.move(outpng, f"/{os.path.join(*outpng.split('/')[:-1])}/pre_{outpng.split('/')[-1]}")
            # get disp post-ia
            outpng, (post_res_x, post_res_y) = get_disparities(f"{pdir}prj/{outdir}/{imgA}_map.tif",
                                                f"{pdir}prj/{outdir}/{imgB}_map.tif",
                                                f"{pdir}ip_test/")
            shutil.move(outpng, f"/{os.path.join(*outpng.split('/')[:-1])}/post_{outpng.split('/')[-1]}")

            # check if postfit residuals look better or at least close enough to previous ones
            # anyway dangerous if solution isn't converging...
            print("Pre/post IA median of match residuals:\n x:", round(np.median(pre_res_x), 2),
                                                            round(np.median(post_res_x), 2),
                                                          "\n y:", round(np.median(pre_res_y), 2),
                                                            round(np.median(post_res_y), 2))
            print("Pre/post IA rms of match residuals:\n x:", round(rms(pre_res_x), 2),
                                                         round(rms(post_res_x), 2),
                                                      "\n y:", round(rms(pre_res_y), 2),
                                                         round(rms(post_res_y), 2))
            pre_res_2d = np.sqrt(pre_res_x**2+pre_res_y**2)
            post_res_2d = np.sqrt(post_res_x**2+post_res_y**2)
            print("Pre median/rms (2d):", round(np.median(pre_res_2d), 2),"/", round(rms(pre_res_2d), 2))
            print("Post median/rms (2d):", round(np.median(post_res_2d), 2), "/", round(rms(post_res_2d), 2))

            # if post fit residuals are larger than pre, reject result
            if ( (abs(np.median(post_res_x)) - abs(np.median(pre_res_x)) > 0.01) & \
                 (abs(np.median(post_res_y)) - abs(np.median(pre_res_y)) > 0.01) ) | \
                (rms(post_res_2d) - rms(pre_res_2d) > 0.5): # maybe a warning is safer here?
                
                # anyway generate fake ba adjust file for next iter
                if prev_adj == None:
                    with open(f"{pdir}{outdir}/run-{img_to_align}.adjust", 'w', encoding='utf-8') as f:
                        f.write(f'0 0 0')
                        f.write(f'1 0 0 0')
                else:
                    shutil.copy(f"{pdir}{indir}/run-{img_to_align}.adjust",
                                f"{pdir}{outdir}/run-{img_to_align}.adjust")

                    #try:
                    #    shutil.copy(f"{pdir}{indir}/run-{img_to_align}.adjusted_state.json",
                    #            f"{pdir}{outdir}/run-{img_to_align}.adjusted_state.json")
                    #except:
                    #    print(f"- No CSM adjust available for {img_to_align}.")
                        
                # if alignment good enough, keep old values, else add to bad images
                if (abs(np.median(post_res_x)) >= 0.2) & \
                   (abs(np.median(post_res_y)) >= 0.2) & \
                   (rms(post_res_2d) >= 0.5):
                    # remove img_to_align from list of images to be aligned
                    imgs = [x for x in imgs if x != img_to_align]
                    problem_imgs.append(img_to_align)

                    print(f"Failed to align {img_to_align}. Move to 'bad' list and continue.")
                    continue
                else:
                    print(f"Failed to align {img_to_align}. Alignment is good enough, keep old values.")
            else:
                print(f"- Successfully aligned {imgB} to {imgA}!")
                
            print("Plot of residuals saved to:", outpng)

        # add both images to aligned images list
        print(aligned + [imgA, imgB])
        aligned = list(set(aligned + [imgA, imgB]))

        # if we already aligned all images, stop
        print(len(aligned), len(imgs))
        if len(aligned) == len(imgs):
            break

        print(f"# After (maybe) aligning {imgA} and {imgB}, this is the status:\n"
              f"- Aligned: \n {aligned}\n"
              f"- Bad: \n {problem_imgs}\n"
              f"- Yet to align: \n {[x for x in not_yet_aligned if x not in [imgA, imgB]]}\n") 

        
    # - among already aligned images, look for the furthest one (in the subsolar-longitude-ranked list) providing matches with the target image to align (should avoid dead-end series)
    # - compute offsets to align to that image (which is already aligned to the prime - all alignments are only computed on pairs, never on the whole set)
    # - repeat the same, but among all images in reverse order (sort of a modified iteration)
    # - check results of alignment (besides movies/clips, he is making an "avg_lit" mosaic ... not sure what that gives, need to try)

    # once all images are done, archive plots of match stats
    shutil.move(f"/{os.path.join(*outpng.split('/')[:-1])}", f"{pdir}match_stats_{outdir}")
    print("Plot of residuals saved to:", f"{pdir}match_stats_{outdir}")

    print("Done! Summary of results:")
    print("Aligned:", aligned)
    print("Bad images to retry:", list(set(problem_imgs)))
    # clean
    shutil.rmtree(f"{pdir}ip_test")

    return aligned

########################################################################################################
########################################################################################################
def other_stuff():
    # ** Read LOLA offsets
    # --------------------
    # check number of images in each bin
    # uRDRid,Xsun,Ysun,Xterm,Yterm,xd,yd,zd,xn,yn,zn,ad,cd,rd,an,cn,rn
    # where uRDRid is the RDR ID, xd/yd/zd are the stereogr daytime offsets and xn/yn/zn are for night.
    lola_offsets = pd.read_csv(f"{pdir}../../../testMB/ldem_80s_final_adj_20mpp_offsets_uniqueRDRid.txt",
                               sep='\s+', header=None)
    lola_offsets.columns = ['uRDRid', 'Xsun', 'Ysun', 'Xterm', 'Yterm', 'xd', 'yd', 'zd', 'xn', 'yn',
                            'zn', 'ad', 'cd', 'rd', 'an', 'cn', 'rn']
    print(lola_offsets)
    print(lola_offsets.dtypes)

    lola_offsets['norm_xyz_d'] = lola_offsets[['xd', 'yd', 'zd']].apply(np.linalg.norm, axis=1)

    exit()

    # some plots
    # lola_offsets['norm_xyz_n'] = lola_offsets[['xn', 'yn', 'zn']].apply(np.linalg.norm, axis=1)
    # fig, ax = plt.subplots()
    # lola_offsets['norm_xyz_d'].hist(bins=50, ax=ax, color='b')
    # lola_offsets['norm_xyz_n'].hist(bins=50, ax=ax, color='r')
    # plt.show()


    # group-by solar longitude bins
    cumindex['subsol_lon_bin'] = (cumindex['SUB_SOLAR_LONGITUDE'].values / 10).astype(int) * 10

    # some plots
    # cumindex['subsol_lon_bin'].hist()
    # plt.show()

    # submitit all images for calibration and mapprojection
    #### not right now, but test
    print(pdir)

    if not local:
        download_img(cumindex.loc[:, 'FILE_SPECIFICATION_NAME'].str.strip().values[:10],
                 source_url='http://pds.lroc.asu.edu/data/', out=datadir)

        if False: # no slurm, no parallel
            for img in cumindex.PRODUCT_ID.values[:10]:
                if os.path.exists(f"{pdir}{img}.IMG"):
                    os.remove(f"{pdir}{img}.IMG")
                os.symlink(f"{datadir}{img}.IMG", f"{pdir}{img}.IMG")
                calibrate_lrocnac(img, dirnam=pdir)

                isis_reduce(from_=f"{img}.cal.echo.cub", to=f"{img}.cal.echo.red{targetmpp}.cub", algorithm="average",
                                dirnam=pdir, sscale=4, lscale=4)
                if not os.path.exists(f"{pdir}prj/{targetmpp}mpp/{img}_map.tif"):
                    mapproject(from_=f"{pdir}{img}.cal.echo.red{targetmpp}.cub",
                        to=f"{pdir}prj/{targetmpp}mpp/{img}_map.tif",
                            dem=prioridem_path, dirnam=pdir)

                exit()

        def load_calibrate_project_lrocnac(imgnam, dirnam, isisdir=isisdir, isisdata=isisdata):

            set_asp("/explore/nobackup/people/sberton2/.local/opt/StereoPipeline-3.2.1-alpha-2023-01-24-x86_64-Linux/")
            set_isis(isisdir, isisdata)

            if os.path.exists(f"{dirnam}{imgnam}.IMG"):
                os.remove(f"{dirnam}{imgnam}.IMG")
            os.symlink(f"{datadir}{imgnam}.IMG", f"{dirnam}{imgnam}.IMG")

            calibrate_lrocnac(imgnam, dirnam)
            if not os.path.exists(f"{dirnam}{imgnam}.cal.echo.cub"):
                print(f"** Issue with calibrating {imgnam}")
                exit(1)

            isis_reduce(from_=f"{imgnam}.cal.echo.cub", to=f"{imgnam}.cal.echo.red{targetmpp}.cub", algorithm="average",
                                dirnam=f"{dirnam}", sscale=4, lscale=4)

            if not os.path.exists(f"{pdir}prj/{targetmpp}mpp/{imgnam}_map.tif"):
                print(f"- Mapprojecting {imgnam}...")
                mapproject(from_=f"{dirnam}{imgnam}.cal.echo.red{targetmpp}.cub",
                           to=f"{pdir}prj/{targetmpp}mpp/{imgnam}_map.tif",
                           # nodes_list=f"{pdir}../../../tmp_nodeslist", threads=num_threads,
                           dem=prioridem_path, dirnam=f"{pdir}tmp/")

        # Sending calibrate and mapproject to slurm
        jobs = executor.map_array(partial(load_calibrate_project_lrocnac, dirnam=f"{pdir}tmp/"
                                          # , isisdir=isisdir, isisdata=isisdata
                                          ), cumindex.PRODUCT_ID.values[:2])
        for job in jobs:
            print(job.result())

    sollon_groupby = cumindex.groupby('subsol_lon_bin')

    def align_pair(img_cmb):

        # if images are L/R pair
        if img_cmb[0][:-2] == img_cmb[1][:-2]:
            return

        #imgA_path = f"{pdir}../RDG/lowres_map/{img_cmb[0][:-1]}.map.tif"
        #imgB_path = f"{pdir}../RDG/lowres_map/{img_cmb[1][:-1]}.map.tif"
        imgA_path = f"{pdir}prj/{targetmpp}mpp/{img_cmb[0][:-1]}.map.tif"
        imgB_path = f"{pdir}prj/{targetmpp}mpp/{img_cmb[1][:-1]}.map.tif"

        # load both images and check illuminated overlap
        imgA_da = xr.load_dataarray(imgA_path)
        imgB_da = xr.load_dataarray(imgB_path)

        #imgA_da = imgA_da.where((imgA_da > 30) & (imgA_da < 256))
        #imgB_da = imgB_da.where((imgB_da > 30) & (imgB_da < 256))
        imgA_da = imgA_da.where((imgA_da > 0.002)) #& (imgA_da < 256))
        imgB_da = imgB_da.where((imgB_da > 0.002)) #& (imgB_da < 256))

        imgB_on_imgA_da = imgB_da.rio.reproject_match(imgA_da, resampling=Resampling.cubicspline, nodata=np.nan)
        len_imgB = len(imgB_da.values.ravel())

        len_imgB_on_imgA = len(imgB_on_imgA_da.to_dataframe().dropna().values)
        overlap_percent = len_imgB_on_imgA / len_imgB * 100.
        if overlap_percent < 10:
            return

        image_align(pdir, images=[imgA_path, imgB_path], output_prefix=f"{pdir}ia_out/run-{img_cmb[0]}-{img_cmb[1]}",
                        inlier_threshold=10,
                        ecef_transform_type="translation",
                        dem1=prioridem_path, #f"{pdir}../LDEM_60S_120M.tif",
                        dem2=prioridem_path, #f"{pdir}../LDEM_60S_120M.tif",
                        o=f"{pdir}ia_out/run-{img_cmb[0]}-{img_cmb[1]}-align-intensity.tif",
                        stdout=f"{pdir}ia_out/run-{img_cmb[0]}-{img_cmb[1]}.out")

        try:
            # read cartesian shift
            df = pd.read_csv(f"{pdir}ia_out/run-{img_cmb[0]}-{img_cmb[1]}-ecef-transform.txt", header=None, index_col=None)
            df = df[0].str.split('\s+', expand=True)
            df = df.astype('float')
            # if identity, something went wrong
            assert np.max(np.abs(df.values - np.identity(4))) > 1.e-12
            xyz_ecef = df.iloc[:-1, -1].values

            # read image plan shift
            xy = pd.read_csv(f"{pdir}ia_out/run-{img_cmb[0]}-{img_cmb[1]}-transform.txt",
                             header=None, sep='\s+').iloc[:2, -1].values
            # xy = xy * 1. * targetmpp # units seem to be already meters... weird
        except:
            return

        return img_cmb[0], img_cmb[1], overlap_percent, xy[0], xy[1], xyz_ecef[0], xyz_ecef[1], xyz_ecef[2]



    if False:
        # grid slice of Mercury's NP terrain (>80N)
        grid = new_grid(10, (-4.e4, -4.e4, 4.e4, 4.e4))
        grid_gdf = gpd.GeoDataFrame(geometry=grid, crs=dem_ds.rio.crs)
        grid_gdf['centroid'] = grid_gdf.centroid
        print(grid_gdf)
        # grid_gdf.plot()
        # plt.show()

        def get_bounds(tif, path):
            lowres_ds = xr.load_dataset(path)
            bounds = lowres_ds.rio.bounds()
            return tif, box(*bounds)

        if False:
            lowres_path_sel = {img:f"{pdir}../RDG/lowres_map/{img[:-1]}.map.tif" for img in cumindex.PRODUCT_ID.values[:]}
            footprints = p_umap(get_bounds, lowres_path_sel.keys(), lowres_path_sel.values(), total=len(lowres_path_sel))
            footprints = np.vstack(footprints)
            input_images = gpd.GeoDataFrame({"img": footprints[:, 0], "geometry": footprints[:, 1]})
            input_images = input_images.set_crs(dem_ds.rio.crs)
            input_images.to_csv(f"{pdir}input_images.csv", header=None, index=None)
        else:
            input_images = pd.read_csv(f"{pdir}input_images.csv", header=None, index_col=None)
            input_images.columns = ['img', 'geometry']
            print(input_images)
            input_images = gpd.GeoDataFrame(input_images, geometry=gpd.GeoSeries.from_wkt(input_images['geometry']),
                                            crs=dem_ds.rio.crs)
            print(input_images)

        # assign images to cells
        merged = gpd.sjoin(input_images, grid_gdf, how='left', op='intersects').rename({'index_right': 'cell'},
                                                                                       axis=1)
        merged['n_nac'] = 1
        dissolve = merged.dissolve(by="cell", aggfunc="count")
        # put this into cell
        grid_gdf.loc[dissolve.index, 'n_nac'] = dissolve.n_nac.values
        groupby_merged = merged.groupby('cell')

        fig, ax = plt.subplots()
        # dem_ds.band_data.plot(robust=True, ax=ax)
        grid_gdf.plot(column='n_nac', figsize=(12, 8), cmap='viridis', edgecolor="grey", legend=True, ax=ax, alpha=0.5)
        # plt.autoscale(False)
        plt.show()

        print(grid_gdf.sort_values(by='n_nac'))
        exit()

    from datetime import datetime
    from spice_util import get_sunvec

    # read in prioridem
    Rp = 1737400
    dem_ds = xr.load_dataset(prioridem_path)

    # submitit each bin to a different slurm node
    # then use tqdm map within each node to map overlaps between images and
    # compute translations to align them (with and w/o lola offsets)
    for sollon, sollon_imgs in sollon_groupby:

        for img, start_time, inc_ang in tqdm(zip(sollon_imgs.PRODUCT_ID[-6:], sollon_imgs.START_TIME[-6:], sollon_imgs.INCIDENCE_ANGLE[-6:])):
            # from skimage.restoration import estimate_sigma, denoise_wavelet
            # from skimage.segmentation import chan_vese
            #
            # print(img)
            # print(start_time)
            # print(inc_ang)
            # # exit()
            #
            img_path = f"/home/sberton2/Lavoro/projects/Lunar_SP/RDG/lowres_map/{img[:-1]}.map.tif"
            prjimg = xr.load_dataset(img_path)
            # prjimg.band_data.plot(robust=True)
            # plt.show()
            #
            # import matplotlib.pyplot as plt
            # import numpy as np
            # from scipy.fft import fft2, fftshift
            # from skimage import img_as_float
            # from skimage.color import rgb2gray
            # from skimage.data import astronaut
            # from skimage.filters import window
            #
            # image = img_as_float(np.nan_to_num(prjimg.isel(band=0).band_data)) #rgb2gray(astronaut()))
            #
            # wimage = image * window('hann', image.shape)
            #
            # image_f = np.abs(fftshift(fft2(image)))
            # wimage_f = np.abs(fftshift(fft2(wimage)))
            #
            # print(image_f)

            # fig, axes = plt.subplots(2, 2, figsize=(50, 50))
            # ax = axes.ravel()
            # ax[0].set_title("Original image")
            # ax[0].imshow(image, cmap='gray')
            # ax[1].set_title("Windowed image")
            # ax[1].imshow(wimage, cmap='gray')
            # ax[2].set_title("Original FFT (frequency)")
            # plt.imshow(image_f, cmap='magma')
            # # ax[3].set_title("Window + FFT (frequency)")
            # # ax[3].imshow(np.log(wimage_f), cmap='magma')
            # plt.show()
            #
            # exit()
            #
            # print(prjimg.rio.crs)
            # print(dem_ds.rio.crs)
            # assert prjimg.rio.crs == dem_ds.rio.crs
            ldem_prjimg = dem_ds.rio.reproject_match(prjimg, resampling=Resampling.cubic_spline, nodata=np.nan)
            ldem_prjimg = ldem_prjimg.band_data.where(prjimg > 0)
            # ldem_prjimg.band_data.plot(robust=True)
            # plt.show()

            def hillshade(array, azimuth, angle_altitude):
                azimuth = 360.0 - azimuth

                x, y = np.gradient(array)
                slope = np.pi / 2. - np.arctan(np.sqrt(x * x + y * y))
                aspect = np.arctan2(-x, y)
                azimuthrad = azimuth * np.pi / 180.
                altituderad = angle_altitude * np.pi / 180.

                shaded = np.sin(altituderad) * np.sin(slope) \
                         + np.cos(altituderad) * np.cos(slope) \
                         * np.cos((azimuthrad - np.pi / 2.) - aspect)
                return 255 * (shaded + 1) / 2


            # # <demo> --- stop ---
            # ds = gdal.Open('data/dem.tiff')
            # band = ds.GetRasterBand(1)
            # arr = band.ReadAsArray()

            hs_array = hillshade(ldem_prjimg.band_data[0], 315, 45)
            plt.imshow(hs_array, cmap='Greys')
            plt.show()
            # exit()

            # compute sundir at start_time
            input_YYMMGGHHMMSS = datetime.strptime(start_time.strip(), '%Y-%m-%d %H:%M:%S.%f') #  datetime(2022, 1, 6, 6, 00, 00)  # datetime(2012,9,28,18,00,00)
            format_code = '%Y %m %d %H:%M:%S'
            utc0 = input_YYMMGGHHMMSS.strftime(format_code)

            sun_vecs = get_sunvec(utc0=utc0, stepet=1, et_linspace=np.linspace(0, 1, 1), path_to_furnsh='aux/simple.furnsh',
                                  target='SUN', frame='MOON_ME', observer='MOON')[0]
            # sun_vecs *= 1e3 # vector to Sun to meters (same as vector to surface)

            print(sun_vecs.shape)
            print(ldem_prjimg.band_data.values.shape)

            # print(sun_vecs)

            xgrid = ldem_prjimg.x.values
            ygrid = ldem_prjimg.y.values
            z = np.ndarray.flatten(ldem_prjimg.sel({'band': 1}).band_data.values)

            X_mesh, Y_mesh = np.meshgrid(xgrid, ygrid)
            print(X_mesh.ravel().shape, Y_mesh.ravel().shape, z.shape)
            V = np.row_stack([X_mesh.ravel(), Y_mesh.ravel(), z]).T
            print(V.shape)

            lon, lat = unproject_stereographic(V[:, 0], V[:, 1],
                                               0, -90,
                                               R=Rp)  # + V[:,2])
            x, y, z = sph2cart(z, lat, lon)
            V_cart = np.vstack([x, y, z]).T

            print(V_cart[~np.isnan(V).any(axis=1), :].shape)
            V_nisnan = V_cart[~np.isnan(V).any(axis=1), :]
            sun_to_loc = sun_vecs - V_nisnan

            print(sun_to_loc)
            print(sun_to_loc.shape)
            # transform to topocentric azi and elev
            rtmp = np.linalg.norm(sun_to_loc, axis=1)
            elev = np.arccos(sun_to_loc[:, 2] / rtmp)
            azi = np.arctan2(sun_to_loc[:, 1], sun_to_loc[:, 0])

            print(rtmp, np.rad2deg(elev), np.rad2deg(azi))
            exit()

            V_nisnan_un = V_nisnan / np.linalg.norm(V_nisnan, axis=1)[:, np.newaxis]
            # sun_to_loc += 100. * V_nisnan_un # to account for extended Sun?
            sun_to_loc_un = sun_to_loc / np.linalg.norm(sun_to_loc, axis=1)[:, np.newaxis]

            cosi = np.einsum('ki,ki->k', sun_to_loc_un, V_nisnan_un)
            print(cosi.shape)
            print(np.max(cosi), np.min(cosi))
            print(np.rad2deg(np.arccos(np.max(cosi))), np.rad2deg(np.arccos(np.min(cosi))))
            V[~np.isnan(V).any(axis=1), -1] = np.rad2deg(np.arccos(cosi))

            cosi_ds = xr.DataArray(
                data=V[:, -1].reshape(len(ygrid), len(xgrid)),
                dims=['y', 'x'],  # y,x is the ordering expected by to_raster
                # coords={'x': coords['x'] * 1e3, 'y': coords['y'][-1:0:-1] * 1e3},  # convert to meters to fit the crs
                coords={'x': xgrid, 'y': ygrid},  # shouldn't happen here, depends on input
                attrs={
                    '_FillValue': np.nan,
                    'units': '',
                    'crs': prjimg.rio.crs
                }
            )

            print(cosi_ds)
            cosi_ds.plot()
            plt.show()

        exit()


        all_combs = combinations(sollon_imgs.PRODUCT_ID, 2)

        # parallel render and compute disparities
        result = p_umap(align_pair, all_combs, total=len(list(combinations(sollon_imgs.PRODUCT_ID, 2)))) #, position=0, leave=True) #
        # print(result)
        result = np.vstack([x for x in result if x is not None])
        print(result)
        exit()

    # if overlaps are present, run image_align
    # check if output not identity
    # add to list (imgA, imgB, dx, dy)
    #


