import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

from examples.Mercury_SP.optimal_translations import apply_transform
from utils.slurm_tools import call_script

asp_bin = "/home/ste/.local/opt/StereoPipeline-3.0.0-2021-12-01-x86_64-Linux/bin/"
cwd = "/home/ste/NASA/TG21/SP75/211109/align4/"  # "/home/sberton2/tmp/SP75/211109/"


def pc_align(el0, el1, orig_to_mod, outfilnam):
    start = time.time()
    # apply manual correction at first iter
    if False:
        transf_mat = np.identity(4)
        transf_mat[:-1, -1] = np.array([-1100., 300., 0.])
        print(transf_mat)
        np.savetxt(f'{cwd}transform.txt', transf_mat)

    for i in range(1):
        if i == 0:
            call_script(dirnam=f'{cwd}', script=f'{asp_bin}pc_align',
                        args=[el0, el1, '--save-transformed-source-points', '--max-displacement', '2000',
                              '--highest-accuracy', '--initial-transform-from-hillshading', 'translation',
                              # '--num-iterations', '0',
                              '--compute-translation-only',
                              # '--initial-transform','transform.txt',
                              '-o', 'trans/run'])
        else:
            call_script(dirnam=f'{cwd}', script=f'{asp_bin}point2dem',
                        args=['--tr', '500', '--search-radius-factor', '2',
                              'trans/run-trans_source.tif'])

            call_script(dirnam=f'{cwd}', script=f'{asp_bin}pc_align',
                        args=[el0, el1, '--save-transformed-source-points', '--max-displacement', '2000',
                              '--highest-accuracy',  # '--num-iterations', '0',
                              '-o', 'trans/run'])

        if True: # only apply rot+trans 2D
            rottransl_df = pd.read_csv(f"{cwd}trans/run-transform.txt", header=None, sep="\s+")
            transl = rottransl_df.loc[:2, 3].values
            rot = rottransl_df.loc[:2, :2].values
            print(transl)
            print(rot)
            transf_mat = np.identity(4)
            transf_mat[:-2, -1] = transl[:2]
            transf_mat[:2, :2] = rot[:2, :2]
            print(transf_mat)
        else:
            tmp = pd.read_csv(f"{cwd}trans/run-transform.txt", header=None, sep="\s+").values
            if i == 0:
                # transf_mat = np.identity(4)
                # transf_mat[:-1, -1] = tmp[:-1, -1] + transf_mat[:-1, -1]
                transf_mat = tmp
            else:
                tmp[:-1, -1] = tmp[:-1, -1] + transf_mat[:-1, -1]
                transf_mat = tmp
            print(f"@{i}")
            print(transf_mat)

    print(f"{cwd}transform.txt")
    np.savetxt(f'{cwd}transform.txt', transf_mat)

    shutil.copyfile(f'{cwd}transform.txt', f'{cwd}{outdir}transform-t{tile_num1}.txt')
    apply_transform(cwd, orig_to_mod, out=outfilnam)

    end = time.time()
    print(f"Aligned tile written to {outfilnam} after {int(end - start)} sec.")

    exit()

    if not os.path.exists(f'{cwd}sfs_to_usgs'):
        os.makedirs(f'{cwd}sfs_to_usgs')
    outfilnam = f'{cwd}sfs_to_usgs/t{tile_num}-align-DEM.tif'
    if False:
        el1b = f'nalign_in/trans_t{i}-DEM.tif'
        apply_transform(cwd, el1b, out=outfilnam)
    else:
        shutil.move(f'{cwd}trans/run-trans_source-DEM.tif', outfilnam)
    print(f"Aligned tile written to {outfilnam}")


if __name__ == '__main__':
    tile_num = sys.argv[1]

    tile_num0 = 0
    tile_num1 = 1

    el0 = f"trans3/trans_t{tile_num0}-DEM.tif"  # tmp-2/aligned-3-DEM-new.tif"
    el1 = f"trans3/trans_t{tile_num1}-DEM.tif"  # "aligned/align_DEM_t{tile_num}_sub2.tif" #
    orig_to_mod = el1 # f'{cwd}aligned/align_DEM_t{tile_num}.tif'

    outdir = "t2t/"
    if not os.path.exists(f'{cwd}{outdir}'):
        os.makedirs(f'{cwd}{outdir}')
    # if to be applied to another file
    outfilnam = f'{cwd}{outdir}t{tile_num1}-DEM.tif'

    pc_align(el0, el1, orig_to_mod, outfilnam)

    # el0 = f"usgs_tiles/usgs-align-{tile_num}-DEM_sub2.tif"  # tmp-2/aligned-3-DEM-new.tif"
    # el1 = f"cut/sfs-cut-{tile_num}_sub2.tif"  # "aligned/align_DEM_t{tile_num}_sub2.tif" #
    # orig_to_mod = f'{cwd}aligned/align_DEM_t{tile_num}.tif'
    #
    # pc_align(el0, el1, orig_to_mod)
