import shutil
from functools import partial

import numpy as np
from p_tqdm import p_umap

from sfs.config import SfsOpt
from asp import gdal_translate, image_align, bundle_adjust, sfs, \
    parallel_stereo
import os
import pandas as pd
import glob

# retrieve options
config_path = "/explore/nobackup/people/sberton2/RING/code/sfs_helper/examples/Lunar_SP/DM2/proc/tile_6/config.json"
print('afr', os.getcwd(), config_path)
SfsOpt = SfsOpt.from_json(config_path)

SfsOpt.display()
isisdir = SfsOpt.get("isisdir")
isisdata = SfsOpt.get("isisdata")
local = SfsOpt.get("local")
debug = SfsOpt.get("debug")
procroot = SfsOpt.get("procroot")
targetmpp = SfsOpt.get("targetmpp")
prioridem_full = SfsOpt.get("prioridem_full")

# set options
targetmpp = int(targetmpp)
crop = True


def get_dxyz_for_tile(pdir, images=None):
    
    print(f"- Getting dxy for images.")

    if not os.path.exists(pdir):
        os.makedirs(pdir)

    if images == None:
        if SfsOpt.get('calibrate') == 'lrocnac':
            imgs = [f.split('/')[-1].split('-')[1] for f in glob.glob(f"{pdir}sfs_ia/run-M*E*meas*tif")
                    if os.path.exists(f"{pdir}" + f.split('/')[-1].split('-')[1].split('.')[0] + ".cub")][:]
        else:
            imgs = [f.split('/')[-1].split('-')[1] for f in glob.glob(f"{pdir}sfs_ia/run-E*meas*tif")
                    if os.path.exists(f"{pdir}" + f.split('/')[-1].split('-')[1].split('.')[0] + ".cub")][:]
    else:
        imgs = images

    corr_list = {}
    problematic_imgs = []
    for img in imgs[:]:

        print(f"- Processing {img} for dxy")
        if os.path.exists(f"{pdir}sfs_ia/run-transform.txt"):
            os.remove(f"{pdir}sfs_ia/run-transform.txt")
        if os.path.exists(f"{pdir}sfs_ia/run-ecef-transform.txt"):
            os.remove(f"{pdir}sfs_ia/run-ecef-transform.txt")

        # set paths to computed/simulated and measured/real images         
        try:
            meas_path = glob.glob(f"{pdir}sfs_ia/run-{img}-*meas-intensity.tif")[0]
            comp_path = glob.glob(f"{pdir}sfs_ia/run-{img}-*comp-intensity.tif")[0]
        except:
            problematic_imgs.append(img)
            corr_list[img] = [None, None, None]
            continue

        # set path to dem (used for transformation to ecef)
        prioridem_path = f'{pdir}ldem_afr_{targetmpp}mpp.tif'
       
        try:
            image_align(pdir, images=[comp_path, meas_path], output_prefix=f"{pdir}sfs_ia/run",
                        inlier_threshold=10,
                        ip_per_image=100000,
                        ecef_transform_type="translation",
                        dem1=f"{pdir}ldem_afr_{targetmpp}mpp.tif",
                        dem2=f"{pdir}ldem_afr_{targetmpp}mpp.tif",
                        o=f"{pdir}sfs_ia/run-align-intensity.tif")

            df = pd.read_csv(f"{pdir}sfs_ia/run-ecef-transform.txt", header=None, index_col=None)
            df = df[0].str.split('\s+', expand=True)
            df = df.astype('float')
            df.to_csv(f"{pdir}sfs_ia/run-ecef-transform.txt", header=None, index=None, sep=' ')
            # if ecef-transform is the identity matrix, something went wrong...
            assert np.max(np.abs(df.values - np.identity(4))) > 1.e-12

            bundle_adjust([f"{img}.cub"], prioridem_path, dirnam=pdir,
                          num_passes=1, apply_initial_transform_only=True,
                          input_adjustments_prefix="ba_align/run",
                          output_prefix=f"ba_align/run", parallel=False,
                          initial_transform=f"{pdir}sfs_ia/run-ecef-transform.txt")

            xyz = pd.read_csv(f"{pdir}sfs_ia/run-ecef-transform.txt", header=None, sep='\s+').iloc[:3, -1].values
            #xy = xy * -1. * targetmpp
            #xy[-1] *= -1.  # invert y sign to apply to meas
            corr_list[img] = xyz

        except:
            problematic_imgs.append(img)
            corr_list[img] = [None, None, None]

    # if got into problematic images, list them and exit
    # check df for None: if len(None)>0, extract
    if len(problematic_imgs) > 0:
        for bad_img in problematic_imgs:
            print(f"- Issue at tile:image = \n\'{pdir.split('/')[-1]}\':[\'{bad_img}\'] . Exclude and relaunch from image selection"
                      f" or correct {bad_img}.")
        #exit()

            
    df = pd.DataFrame(np.vstack(list(corr_list.values())), columns=['x', 'y', 'z'])
    df['img'] = np.vstack(list(corr_list.keys()))
    print("- Shifts after iteration")
    print(df)
    print(f"dx = {df.x.mean()}+-{df.x.std()}")
    print(f"dy = {df.y.mean()}+-{df.y.std()}")
    print(f"dz = {df.z.mean()}+-{df.z.std()}")
    df.to_csv(f"{pdir}sfs_ia/img_dxyz.csv")

    return df


def render_and_check_align(cam, pdir, dem, check_disparities=False):

    print(cam, pdir)

    sfs([cam.split('.')[0]], dem=dem, parallel=False, #use_csm=False,
        out_prefix=f'{pdir}sfs_ia/run', in_ext=f".cub", dirnam=pdir,
        reflectance_type=1, smoothness_weight=0.08, initial_dem_constraint_weight=1e-3,
        max_iterations=0, model_shadows=None,  # use_approx_camera_models=None,
        bundle_adjust_prefix=f"{pdir}ba_align/run", # save_dem_with_nodata=None,
        crop_input_images=None, save_computed_intensity_only=None,
        #shadow_threshold=0.002
        )
    print(f"- Done with sfs, checking for xy shifts between model and NACs.")

    # # check disparities
    if check_disparities:
        img = cam.split('.')[0]
        # set paths to computed/simulated and measured/real images
        meas_path = glob.glob(f"{pdir}sfs_ia/run-{img}-*meas-intensity.tif")[0]
        comp_path = glob.glob(f"{pdir}sfs_ia/run-{img}-*comp-intensity.tif")[0]

        # clean parallel_stereo dir to regenerate correlations
        if os.path.exists(f"{pdir}sfs_ia/ps_{img}"):
            shutil.rmtree(f"{pdir}sfs_ia/ps_{img}")

        parallel_stereo(dirnam=f"{pdir}sfs_ia/", images=[meas_path, comp_path],
                        ip_per_tile=2000, min_num_ip=20,
                        processes=1, threads_multiprocess=1, threads_singleprocess=1,
                        correlator_mode=None, out_prefix=f"ps_{img}/run")

def align_from_render(tile, prec_adj='ba/', img_sublist=None):

    procdir = f"{procroot}tile_{tile}/"

    # reset ba_align dir
    if os.path.exists(f"{procdir}ba_align"):
        shutil.rmtree(f"{procdir}ba_align")
    os.makedirs(f"{procdir}ba_align")

    prioridem_path = f"{procdir}ldem_{tile}_orig.tif"

    # # just for tile_1 (or when .adjust don't have the right name)
    if SfsOpt.get('calibrate') == 'lrocnac':
        template_name = f"{procdir}{prec_adj}run-M*E.adjust"
    else:
        template_name = f"{procdir}{prec_adj}run-E*.adjust"

    selected_images = pd.read_csv(f"{procdir}final_selection_{tile}.csv").loc[:, "img_name"].values[:]

    if img_sublist != None:
        print(f"- Reducing matches to sublist of images {img_sublist}.")
        subl_imgs = pd.read_csv(img_sublist).PRODUCT_ID.str.strip().values
        imgs = [x for x in selected_images if x in subl_imgs]
    else:
        imgs = selected_images
    print(len(imgs))
    
    for img in imgs: #glob.glob(template_name):

        #img = f.split('/')[-1].split('-')[1].split('.')[0]

        #if os.path.islink(f"{procdir}{img}.cub"):
        #    os.remove(f"{procdir}{img}.cub")

        # do not process images not selected/existing but with remaining ba files
        if not img in selected_images:
            print(f"* {img} not in selection. Skip.")
            continue

        # if not os.path.exists(f"{procdir}{img}.IMG"):
        #     print(f"* {img}.IMG doesn't exist. Skip.")
        #     continue

        # copy previous adjust to ba_align folder to update
        shutil.copy(f"{procdir}{prec_adj}run-{img}.adjust", f"{procdir}ba_align/run-{img}.adjust")

        # TODO check, this seems potentially harmful
        # just check that f"{procdir}{img}.cal.echo.red{targetmpp}.cub" exists? It should...
        # if not os.path.exists(f"{procdir}{img}.cal.echo.red{targetmpp}.cub"):
        #     if SfsOpt.get('calibrate') == 'lrocnac':
        #         redfact = int(targetmpp / 1.5) # int(targetmpp / MPP)
        #     else:
        #         redfact = int(targetmpp / 150) # int(targetmpp / MPP)
        #
        #     isis_reduce(from_=f"{procdir}{img}.cal.echo.cub", to=f"{procdir}{img}.cal.echo.red{targetmpp}.cub",
        #                 algorithm="average",
        #                 dirnam=procdir, sscale=redfact, lscale=redfact)
        #os.symlink(f"{procdir}{img}.cal.echo.red{targetmpp}.cub",
        #           f"{procdir}{img}.cub")

    # define input cameras for alignment
    if SfsOpt.get('calibrate') == 'lrocnac':
        template_name = f"{procdir}ba_align/run-M*E.adjust"
    else:
        template_name = f"{procdir}ba_align/run-E*.adjust"
    input_cams = [f.split('/')[-1].split('-')[1].split('.')[0] + ".cub"
                  for f in glob.glob(template_name)]
                  # if os.path.exists(f"{procdir}"+f.split('/')[-1].split('-')[1].split('.')[0] + ".cub")]
    input_cams = input_cams[:]
    print(f"- Processing {input_cams}...")

    for it in np.arange(0, 1):

        sfsdir = f"{procdir}sfs{targetmpp}_{it}a/"
        print(f"- Processing {input_cams}")

        gdal_translate(procdir, filin=prioridem_path,
                       filout=f"{procdir}ldem_afr_{targetmpp}mpp.tif",
                       tr=f"{targetmpp} {targetmpp}", r='cubicspline')

        if it >= 0:
            # parallel render and compute disparities
            p_umap(partial(render_and_check_align,
                        pdir=procdir,
                        dem=f"{procdir}ldem_afr_{targetmpp}mpp.tif"),
                   [x.split('.')[0] for x in input_cams])
            # serial
            #for cam in [x.split('.')[0] for x in input_cams][:1]:
                # print("skip")
                #render_and_check_align(cam, pdir=procdir,
                #                    dem=f"{procdir}ldem_afr_{targetmpp}mpp.tif")
                #exit()

        # estimate a shift to align each image
        input_imgs = [f.split('/')[-1].split('.')[0] for f in input_cams]
        dxyz_df = get_dxyz_for_tile(pdir=procdir, images=input_imgs)

        print(it)
        print(dxyz_df)

    return dxyz_df

    
def apply_alignments(tileid, prec_adj):

    procdir = f"{procroot}tile_{tileid}/"

    # get medians of corrections from rendering
    img_dxyz = pd.read_csv(f"{procdir}sfs_ia/img_dxyz.csv")
    med_dx = img_dxyz.x.median()
    med_dy = img_dxyz.y.median()
    med_dz = img_dxyz.z.median()
    print(f"Medians to DEM: {med_dx}, {med_dy}, {med_dz}.")
    #print(img_dxyz.x.mean(), img_dxyz.y.mean(), img_dxyz.z.mean())

    # apply median xyz to previous adjustments (same translation to all images)
    template_name = f"{procdir}{prec_adj}run-M*E.adjust"
    selected_images = pd.read_csv(f"{procdir}final_selection_{tileid}.csv").loc[:, "img_name"].values[:]

    for f in glob.glob(template_name):

        img = f.split('/')[-1].split('-')[1].split('.')[0]

        xyz = pd.read_csv(f"{procdir}{prec_adj}run-{img}.adjust", header=None, sep='\s+', nrows=1).iloc[:1, :].values[0]
        rot = pd.read_csv(f"{procdir}{prec_adj}run-{img}.adjust", header=None, sep='\s+', skiprows=1).iloc[:1, :].values[0]

        print(f"Read {img} adjust: {xyz}, {rot}")
        dx_ = xyz[0]+med_dx
        dy_ = xyz[1]+med_dy
        dz_ = xyz[2]+med_dz
        print(f"New {img} adjust: {dx_}, {dy_}, {dz_}")

        with open(f"{procdir}ba_align/run-{img}.adjust", 'w', encoding='utf-8') as f:
            f.write(f'{dx_} {dy_} {dz_}\n')
            f.write(f'{rot[0]} {rot[1]} {rot[2]} {rot[3]}\n')

if __name__ == '__main__':

    tileid = 6
    prec_adj='ba/'
    img_sublist = f"{procroot}tile_5/final_selection_5.csv"

    dxyz_df = align_from_render(tileid, prec_adj, img_sublist) # computes intensities, aligns to rendered DEM
    apply_alignments(tileid, prec_adj) # reads saved dxyz, takes medians and applies them
