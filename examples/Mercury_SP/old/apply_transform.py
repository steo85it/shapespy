import shutil

import numpy as np

from utils.slurm_tools import call_script
cwd = "/home/ste/NASA/TG21/SP75/211109/align4/" # "/home/sberton2/tmp/SP75/211109/"
asp_bin = "/home/ste/.local/opt/StereoPipeline-3.0.0-2021-12-01-x86_64-Linux/bin/"

def apply_transform(cwd, path, transf_file, out=""):
    call_script(dirnam=f'{cwd}', script=f'{asp_bin}pc_align',
                args=[path, path, '--save-transformed-source-points', '--max-displacement', '-1',
                      '--initial-transform', transf_file, '--num-iterations', '0',
                      '-o', 'tmp/run'])
    call_script(dirnam=f'{cwd}', script=f'{asp_bin}point2dem', args=['--tr', '250', '--search-radius-factor', '2',
                                                                     'tmp/run-trans_source.tif'])
    shutil.move(f'{cwd}tmp/run-trans_source-DEM.tif', f'{out}')
    print(f"** Transformed file written to {out}")

if __name__ == '__main__':

    path = "trans4a/trans_t6-DEM.tif"
    transf_file = f"{cwd}transf_file.txt"

    # compute 2D rotation (this gives `rot_angle` deg clockwise)
    transf_mat = np.identity(4)
    rot_angle = 0.3
    transf_mat[0,0] = transf_mat[1,1] = np.cos(np.deg2rad(rot_angle))
    transf_mat[0,1] = transf_mat[1,0] = np.sin(np.deg2rad(rot_angle))
    transf_mat[0, 1] *= -1.
    # save transformation to file
    np.savetxt(transf_file,transf_mat)

    apply_transform(cwd, path, transf_file, out="test.tif")