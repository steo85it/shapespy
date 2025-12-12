import glob
import os
import logging

import pandas as pd
from p_tqdm import p_umap
from functools import partial

from asp.functions import gdal_translate, sfs, set_asp, dem_mosaic, bundle_adjust
from isis.functions import reduce as isis_reduce, set_isis
from sfs.alignment.check_align_and_clean import find_bad_images
from sfs.config import SfsOpt
from sfs.preprocessing.preprocessing import load_project_img, load_calibrate_project_img, clip_ldem
from sfs.alignment.align_from_render import align_img, project_img
from tools.general_util import replace_with_symlink


# aspdir = SfsOpt.get("aspdir")
# isisdir = SfsOpt.get("isisdir")
# isisdata = SfsOpt.get("isisdata")


def sfs_on_tile(tileid, sel, cumindex, **kwargs):

    opt = SfsOpt.get_instance()

    set_asp(opt.aspdir)
    set_isis(opt.isisdir, opt.isisdata)
    
    procdir = f"{opt.procroot}tile_{tileid}/"
    seldir = f"{procdir}sel_{sel}/"

    # clip the a priori dem, bring dem to desired resolution, and rescale if necessary
    # if not os.path.exists(f"{procdir}ldem_{tileid}.tif"):
    prioridem_path = clip_ldem(tileid)
    # else:
    #     prioridem_path = f"{procdir}ldem_{tileid}.tif"

    # input_imgs = [x for x in cumindex.loc[:, 'img_name'].values]
    #
    # bad_images, all_images = find_bad_images(mapproj_match_offset_stats_path=f"{procdir}../tile_0/ba_iter0/"
    #                                                           f"run-mapproj_match_offset_stats.txt",
    #                                          threshold_85p=opt.get('threshold_bad_image'), min_count=opt.min_count)
    #
    # input_imgs = [x for x in cumindex.loc[:, 'img_name'].values if x not in bad_images.img.values]
    # print(bad_images)
    if opt.calibrate == 'mdisnac':
        df = pd.read_csv(f"{procdir}unique_images_clusters_below_250m.csv", header=None)
        good_img_list = df.iloc[:5].values.ravel()
        print(len(cumindex), len(good_img_list))
    elif False and opt.calibrate == 'lrocnac':
        df0 = pd.read_csv(f"{procdir}unique_images_clusters_below_1.2m.csv", header=None)
        df1 = pd.read_csv(f"{procdir}unique_images_clusters_below_1.15m.csv", header=None)
        # top
        # good_img_list = df0.iloc[2].values.ravel().tolist() + df1.iloc[0].values.ravel().tolist()
        # bottom
        good_img_list = df0.iloc[1].values.ravel().tolist()
        print(len(cumindex), len(good_img_list))
    else:
        print("- Defaulting to final selection with ba_align")
        final_selection = pd.read_csv(f"{procdir}final_selection_{tileid}_sel{sel}.csv")
        good_img_list = [x for x in final_selection.loc[:, 'img_name'].values]

    input_imgs = cumindex.loc[cumindex.img_name.isin(good_img_list)].img_name.values
    print(f"after bad imgs check: {len(input_imgs)} images left out of {len(cumindex)} total images.")

    input_imgs = [x for x in input_imgs if os.path.exists(f"{procdir}ba_align/run-{x}.adjust")]
    # input_imgs = [x for x in input_imgs if os.path.exists(f"{procdir}ba_align/run-{x}.adjust")]
    # input_imgs = [x for x in input_imgs if os.path.exists(f"{procdir}ba_align_sel0/run-{x}.adjust")]
    print(f"after ba_align check: {len(input_imgs)} images left out of {len(cumindex)} total images.")

    # update links (to be on the safe side)
    for img in input_imgs:
        assert os.path.exists(f"{procdir}{img}.cal.echo.red{opt.targetmpp}.cub"), \
            f"{procdir}{img}.cal.echo.red{opt.targetmpp}.cub does not exist. Fix."
        replace_with_symlink(f"{procdir}{img}.cub", f"{procdir}{img}.cal.echo.red{opt.targetmpp}.cub")
        if opt.use_csm:
            if opt.targetmpp > 1:
                replace_with_symlink(f"{procdir}{img}.json", f"{procdir}{img}.model_state_red{opt.targetmpp}.json")
            else:
                replace_with_symlink(f"{procdir}{img}.json", f"{procdir}{img}.model_state.json")

        # # if no ba_align adjust for this image, generate
        # bundle_adjust([f"{img}.cub"],
        #               prioridem_path,
        #               dirnam=procdir,
        #               num_passes=1,
        #               apply_initial_transform_only=None,
        #               input_adjustments_prefix=f"{procdir}ba_iter0/run",
        #               output_prefix=f"{procdir}ba_align/run",
        #               parallel=False,
        #               use_csm=opt.use_csm,
        #               initial_transform=f"{procdir}ba_align/run-ecef-transform.txt",
        #               stdout=f"{procdir}ba_align/tmp_ba_align_{img}.log")

        assert os.path.exists(f"{procdir}{img}.cub"), f"No {img}.cub. Fix."
        assert os.path.exists(f"{procdir}ba_align/run-{img}.adjust"), f"No {img}.adjust. Fix."
        # assert os.path.exists(f"{procdir}ba_align_sel0/run-{img}.adjust"), f"No {img}.adjust. Fix."
        if opt.use_csm:
            assert os.path.exists(f"{procdir}{img}.json"), f"No {img}.json. Fix."

    input_imgs = [x for x in input_imgs if os.path.exists(f"{procdir}{x}.cub")]
    print("after cub check", len(cumindex), len(input_imgs))

    # exit()

    # # check maxlit of selection --> already done in "check coverage" step
    # imgs_mapproj = glob.glob(f"{procdir}prj/ba_align/*_map.tif")
    # imgs_mapproj = [x for x in imgs_mapproj if os.path.basename(x).split('_map')[0] in input_imgs]
    # input_imgs = [os.path.basename(x).split('_map')[0] for x in imgs_mapproj if x in input_imgs]
    # print(f"- Out of {len(input_imgs)}, we got {len(imgs_mapproj)} mapprojected.")
    # if not os.path.exists(f"{procdir}max_lit_ba_align_{tileid}_sel{sel}.tif"):
    #     dem_mosaic(imgs=imgs_mapproj,
    #                dirnam=procdir, tr=opt.targetmpp,
    #                max=None, output_prefix=f"max_lit_ba_align_{tileid}_sel{sel}_bottom.tif",
    #                tif_compress='Deflate')
    #
    # exit()



    # print(input_imgs)
    print(f"- Processing {len(input_imgs)} images for selection {sel} on tile {tileid}.")

    # end new test
    
    # Run sfs at desired resolution and with full selection of images
    # if not os.path.exists(f"{procdir}ldem_{tileid}_{opt.targetmpp}mpp.tif"):
    gdal_translate(procdir, filin=prioridem_path,
                   filout=f"{procdir}ldem_{tileid}_{opt.targetmpp}mpp.tif",
                   tr=f"{opt.targetmpp} {opt.targetmpp}", r='cubicspline')

    out_prefix = opt.sfsdir

    # Prepare arguments for sfs
    sfs_kwargs = {
        "dem":f"{procdir}ldem_{tileid}_{opt.targetmpp}mpp.tif",
        # "dem": f"{procdir}ldem_{tileid}_5000mpp_avg_200mpp.tif",
        "parallel":True,
        "out_prefix":f'{out_prefix}run',
        "in_ext":'.cub',
        "dirnam":procdir,
        "reflectance_type":1,
        "smoothness_weight":opt.sfs_smoothness_weight,
        "initial_dem_constraint_weight":opt.sfs_initial_dem_constraint_weight,
        "max_iterations":5,
        # bundle_adjust_prefix=f"{procdir}ba_iter0/run",
        "bundle_adjust_prefix":f"{procdir}ba_align/run",
        # "bundle_adjust_prefix":f"{procdir}ba_align_sel0/run",
        "save_dem_with_nodata":None,
        "crop_input_images":None,
        # save_sparingly=None, # will not save intermediate iteration files
        "nodes_list":opt.nodes_list,
        "image_exposures_prefix":f'{out_prefix}/run',              #uses previous exposures (crashes if not available)
        "shadow_threshold": opt.shadow_threshold,
        "resume":None,                     #will reuse previous sfs tiles if available
        "use_csm":opt.use_csm,
        "tif_compress":'Deflate'
        }

    if opt.calibrate == 'lrocnac':
        sfs_kwargs.update({
            "model_shadows": None,  # use_approx_camera_models=None,
            "robust_threshold": 0.005, # shadow_threshold was set to 0.004 for NPA
            "allow_borderline_data":None,
            "blending_dist":100, "min_blend_size":20, # should smooth blending weights around nodata blobs larger than min_blend_size
            # tile_size=700, padding=100,  # test with larger tiles
        })
    else:
        sfs_kwargs.update({
            "model_shadows": None,  # use_approx_camera_models=None,
            "robust_threshold": opt.shadow_threshold * 3.,  # shadow_threshold was set to 0.004 for NPA
            # "curvature-in-shadow": 0.15,
            # "curvature-in-shadow-weight": 0.1,
            # "lit-curvature-dist": 10,
            # "shadow-curvature-dist": 5
            "processes": 4
        })

    if os.path.exists(f'{out_prefix}/run-exposures.txt'):
        sfs_kwargs.update({"image_exposures_prefix":f'{out_prefix}/run'})

    # run sfs with arguments
    sfs(input_imgs[:], **sfs_kwargs)

    assert os.path.exists(f'{out_prefix}run-DEM-final.tif'), print("** sfs did non produce the expected output. Stop and check.")

    if True:
        # estimate height errors
        sfs(input_imgs, dem=f'{out_prefix}run-DEM-final.tif',
            estimate_height_errors=None,
            out_prefix=f'{out_prefix}run-error',
            parallel=True,
            nodes_list=opt.nodes_list,
            dirnam=procdir, in_ext='.cub',
            resume=None,
            image_exposures_prefix=f'{out_prefix}/run', # crashes if not available (it should be from the sfs run)
            use_csm=opt.use_csm,
            tif_compress='Deflate')
