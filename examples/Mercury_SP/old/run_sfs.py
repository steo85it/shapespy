import glob
import os
import shutil

import pandas as pd

from examples.Mercury_SP.old.config import datadir, aspdir
from examples.Mercury_SP.old.init_nac import project
from utils.slurm_tools import call_script

priori_dem = "../proc/hurley_250mpp.tif"
ba_dem = "../proc/hurley_50mpp.tif"

# input images
input_imgs = pd.read_csv("/home/sberton2/Lavoro/projects/DDAP22/root/mdis_hurley_clean.in",
                         sep="\s+", header=None).loc[:, 0].values

for img in input_imgs:
    if not os.path.exists(f"prj_ba/{img}_map.tif"):
        project(img, dem=priori_dem, out_prefix="prj_ba/", tr=50)


def bundle_adjust(imglist, dem, **kwargs):
    cublist = [f"{x}.cal.cub" for x in input_imgs]
    projlist = (" ").join([f"prj_ba/{x}_map.tif" for x in imglist] + [dem])
    args = cublist + ["--mapprojected-data", projlist
                      ]
    print(kwargs)
    for key, value in kwargs.items():
        args = args + [f"--{key.replace('_', '-')}", str(value)]

    # get map-projected images with asp
    call_script(dirnam=datadir, script=f'{aspdir}bin/bundle_adjust',
                args=args,
                is_slurm=False)


for it in range(0):
    print(f"ba_iter={it}")
    if it == 0:
        bundle_adjust(input_imgs, ba_dem, num_passes=10,
                      min_triangulation_angle=0.5,
                      min_matches=5,
                      rotation_weight=5000,
                      max_disp_error=1000,
                      output_prefix=f"ba{it}/run", robust_threshold=2)
    else:
        bundle_adjust(input_imgs, ba_dem, input_adjustments_prefix=f'ba{it - 1}/run',
                      num_passes=1,
                      match_files_prefix="run", output_prefix=f"ba{it}/run", robust_threshold=2)

    # file_path = f"{datadir}/ba{it}/run-M121124338LE.cal.echo.adjust"
    # with open(file_path) as file:
    #     print(file.read())

# shutil.move(f"ba{it}", "ba")

def align_to_dem(imglist, dem):
    # get map-projected images with asp
    call_script(dirnam=datadir, script=f'{aspdir}bin/pc_align',
                args=["--max-displacement", "1000", "--save-transformed-source-points",
                      "--csv-format", "1:lon 2:lat 3:height_above_datum", "--highest-accuracy",
                      dem, "ba/run-final_residuals_pointmap.csv",
                      "--compute-translation-only", "-o", "ba/run"],
                is_slurm=False)
    os.makedirs("ba_align", exist_ok=True)
    for f in glob.glob("ba/run*"):
        shutil.copy(f, "ba_align/.")
    print(imglist)
    bundle_adjust(imglist, ba_dem, num_passes=1, apply_initial_transform_only=True,
                  input_adjustments_prefix="ba/run",
                  output_prefix=f"ba_align/run", initial_transform="ba/run-transform.txt")

# align_to_dem(input_imgs, dem=ba_dem)

for img in input_imgs[:0]:
    # project(img, dem="../proc/kobro_komeda.tif", out_prefix='prj/ba_tot/', bundle_adjust_prefix="ba/run",
    #         tr=250)
    project(img, dem=priori_dem, out_prefix='prj/ba_align/', bundle_adjust_prefix="ba_align/run",
            tr=250)

def sfs(imglist, dem, out_prefix='sfs/run', parallel=False, **kwargs):

    imgarr = [f"{x}.cal.cub" for x in imglist]
    args = ["-i", dem] + imgarr + ["-o", out_prefix]

    print(kwargs)
    for key, value in kwargs.items():
        if value != None:
            args = args + [f"--{key.replace('_', '-')}", str(value)]
        else:
            args = args + [f"--{key.replace('_', '-')}"]

    print(args)
    # exit()
    # get map-projected images with asp
    if parallel:
        call_script(dirnam=datadir, script=f'{aspdir}bin/parallel_sfs',
                    args=args, is_slurm=False)
    else:
        call_script(dirnam=datadir, script=f'{aspdir}bin/sfs',
                    args=args, is_slurm=False)

sfs(input_imgs, dem=priori_dem, parallel=True, out_prefix='sfs/run',
    reflectance_type=1, smoothness_weight=2.5, initial_dem_constraint_weight=1e-6,
    max_iterations=20, model_shadows=None, # use_approx_camera_models=True,
    bundle_adjust_prefix="ba_align/run", save_dem_with_nodata=None,
    # crop_input_images=True,
    # blending_dist=20, min_blend_size=100,
    processes=8, shadow_threshold=0.001, save_sparingly=None)
    # curvature_in_shadow=0.2, curvature_in_shadow_weight=0.5,
    # lit_curvature_dist=10, shadow_curvature_dist=5)
