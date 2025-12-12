import glob
import os
import shutil

import numpy as np
import pandas as pd
import xarray as xr

from asp import bundle_adjust, project, set_asp, sfs, gdal_translate, image_align
from isis.functions import set_isis
from sfs.preprocessing import pds3_to_df

local = False

# set soft paths and env vars
if local:
    isisdir = "/home/sberton2/.local/share/spack/opt/spack/linux-linuxmint20-icelake/gcc-9.3.0/miniconda3-4.10.3-ianfrkasgbd4wyyr6ibwpsjlqpjyehbn/envs/isis/"
    isisdata = f"{os.environ['HOME']}/Scaricati/ISIS3/ISISDATA/"
    aspdir = f"{os.environ['HOME']}/.local/share/StereoPipeline-3.2.1-alpha-2023-01-22-x86_64-Linux/"
else:
    isisdir = f"{os.environ['HOME']}/nobackup/.conda/envs/isis/"
    isisdata = f"{os.environ['HOME']}/nobackup/../jbnicho2/packages/isis-data"
    aspdir = f"{os.environ['HOME']}/nobackup/.local/opt/StereoPipeline-3.2.1-alpha-2023-01-24-x86_64-Linux/"

set_asp(aspdir)
set_isis(isisdir, isisdata)

# some useful (?) projections
crs_stereo = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=km +a=1737.4e3 +b=1737.4e3 +no_defs'  # km, else for meters a*1000, b*1000
crs_stereo_meters = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=m +a=1737.4e3 +b=1737.4e3 +no_defs'  # km, else for meters a*1000, b*1000

# working directories
if local:
    rootroot = '/home/sberton2/Lavoro/projects/SYLSFS/'
else:
    rootroot = '/explore/nobackup/people/sberton2/RING/code/sfs_helper/examples/SYLSFS/'
rootdir = f'{rootroot}root/'
procdir = f'{rootroot}proc/'
datadir = f'{rootroot}data/'

if not os.path.exists(f'{procdir}'):
    os.makedirs(f'{procdir}')
if not os.path.exists(f'{procdir}plt'):
    os.makedirs(f'{procdir}plt')

# input images
targetmpp = 5
input_imgs = ["M115225180LE", "M121124338LE",
              "M136465172LE", "M1214331442RE"]

# import and rescale dem
prioridem = f"{datadir}SLDEM15_cut.tif"
dem_ds = xr.open_dataset(prioridem,
                            mask_and_scale=False)
demvar = [x for x in dem_ds.data_vars][0]
dem_ds[demvar].values *= 1e3
dem_ds[demvar].rio.set_attrs({'scale_factor': 1}, inplace=True)
dem_ds[demvar].rio.to_raster(f"{procdir}ldem_orig.tif")
prioridem = f"{procdir}ldem_orig.tif"
gdal_translate(procdir, filin=prioridem,
               filout=f"{procdir}ldem_{targetmpp}mpp.tif",
               tr=f"{targetmpp} {targetmpp}", r='cubicspline')
prioridem = f"{procdir}ldem_{targetmpp}mpp.tif"

# input file with image list and characteristics
filnam = 'CUMINDEX_LROC'
import_index = False  # read CUMINDEX directly (and create pkl) or read stored pkl with same name and info

# only needed once, to import index
if import_index:
    df = pds3_to_df(rootdir, filnam)
# just read pkl
else:
    df = pd.read_pickle(rootdir + filnam + '.pkl')

# select input_images and download them
# str.contains would be better to avoid blanks
df = df[df["PRODUCT_ID"].isin([" " + f for f in input_imgs])]


# download_img(df.loc[:, 'FILE_SPECIFICATION_NAME'].str.strip().values[:],
#              source_url='http://pds.lroc.asu.edu/data/', out=datadir)

# process all images
for img in input_imgs[:]:
    if os.path.exists(f"{procdir}{img}.IMG"):
        os.remove(f"{procdir}{img}.IMG")
    os.symlink(f"{datadir}{img}.IMG", f"{procdir}{img}.IMG")
    # calibrate(img, dirnam=procdir)
#
    # redfact = targetmpp / 1. # more or less the original resolution of images
    # isis_reduce(from_=f"{img}.cal.echo.cub", to=f"{img}.cal.echo.red{targetmpp}.cub", algorithm="average",
    #                 dirnam=procdir, sscale=redfact, lscale=redfact)

    if os.path.exists(f"{procdir}{img}.cub"):
        os.remove(f"{procdir}{img}.cub")
    os.symlink(f"{procdir}{img}.cal.echo.red{targetmpp}.cub", f"{procdir}{img}.cub")

    project(from_=f"{procdir}{img}.cal.echo.red{targetmpp}.cub",
                to=f"{procdir}prj/{targetmpp}mpp/{img}_map.tif",
                dem=prioridem, dirnam=procdir)
    if os.path.exists(f"{procdir}prj/{img}_map.tif") or os.path.islink(f"{procdir}prj/{img}_map.tif"):
        os.remove(f"{procdir}prj/{img}_map.tif")
    if os.path.exists(f"{procdir}prj/{targetmpp}mpp/{img}_map.tif"):
        os.symlink(f"{procdir}prj/{targetmpp}mpp/{img}_map.tif", f"{procdir}prj/{img}_map.tif")
    else:
        print(f"** Something went wrong, {procdir}prj/{targetmpp}mpp/{img}_map.tif does not exist. Exit.")
        exit()

input_cams = [f"{x}.cub" for x in input_imgs]

bundle_adjust(input_cams,
              prioridem, dirnam=procdir,
              num_passes=10,
              min_triangulation_angle=0.5,
              min_matches=5,
              # rotation_weight=5000,
              # max_disp_error=1000,
              num_iterations=100,
              output_prefix="ba/run", robust_threshold=2)

gdal_translate(procdir, filin=prioridem,
               filout=f"{procdir}ldem_afr_{targetmpp}mpp.tif",
               tr=f"{targetmpp} {targetmpp}", r='cubicspline')

if os.path.exists(f"{procdir}ba_align/"):
    shutil.rmtree(f"{procdir}ba_align/")
os.mkdir(f"{procdir}ba_align/")
for img in input_imgs:
    shutil.copy(f"{procdir}ba/run-{img}.adjust", f"{procdir}ba_align/run-{img}.adjust")

for it in range(5):
    sfsdir = f"{procdir}sfs{targetmpp}_{it}a/"
    sfs(input_cams, dem=f"{procdir}ldem_afr_{targetmpp}mpp.tif", parallel=False,
        out_prefix=f'{sfsdir}run', in_ext='', dirnam=procdir,
        reflectance_type=1, smoothness_weight=0.08, initial_dem_constraint_weight=1e-3,
        max_iterations=0, # model_shadows=None,  # use_approx_camera_models=None,
        bundle_adjust_prefix=f"{procdir}ba_align/run", save_dem_with_nodata=None,
        crop_input_images=None, save_computed_intensity_only=None)
        # shadow_threshold=0.002)

    for img in input_imgs:
        meas_path = glob.glob(f"{sfsdir}run-{img}-*meas-intensity.tif")[0]
        comp_path = glob.glob(f"{sfsdir}run-{img}-*comp-intensity.tif")[0]
        image_align(procdir, images=[comp_path, meas_path], output_prefix=f"{procdir}run",
                                inlier_threshold=200,
                                ecef_transform_type="translation",
                                dem1=f"{procdir}ldem_afr_{targetmpp}mpp.tif",
                                dem2=f"{procdir}ldem_afr_{targetmpp}mpp.tif",
                                o=f"{procdir}run-align-intensity.tif")

        df = pd.read_csv(f"{procdir}run-ecef-transform.txt", header=None, index_col=None)
        df = df[0].str.split('\s+', expand=True)
        df = df.astype('float')
        # df.to_csv(f"{procdir}run-ecef-transform.txt", header=None, index=None, sep=' ')
        # if ecef-transform is the identity matrix, something went wrong...
        assert np.max(np.abs(df.values - np.identity(4))) > 1.e-12

        bundle_adjust([f"{img}.cub"], prioridem, dirnam=procdir,
                      num_passes=1, apply_initial_transform_only=True,
                      input_adjustments_prefix=f"{procdir}ba_align/run",
                      output_prefix=f"{procdir}ba_align/run", initial_transform=f"{procdir}run-ecef-transform.txt")

    if os.path.exists(f"{sfsdir}ba_align"):
        shutil.rmtree(f"{sfsdir}ba_align")
    shutil.copytree(f"{procdir}ba_align", f"{sfsdir}ba_align")

for img in input_imgs:
    project(from_=f"{procdir}{img}.cub", to=f"{procdir}prj/ba_align/{img}_map.tif",
            bundle_adjust_prefix=f"{procdir}ba_align/run",
            dem=prioridem, dirnam=procdir)
