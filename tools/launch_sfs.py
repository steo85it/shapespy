import os
import pandas as pd
import numpy as np
# from shapely.geometry import mapping, Polygon
import fiona

from sfs_helpers.copyanything import copyanything
from sfs_helpers.slurm_tools import call_script
from sfs_helpers.wait_file import wait_file

def prep_dir(cwd,dirnam):

    print(f'Copying to {dirnam}...')
    if not os.path.exists(f'{dirnam}'):
        copyanything('template', f'{dirnam}')
    copyanything(f'{dirnam}/mdis_{idxtil}.in', f'{dirnam}/mdis.in')

    # goto folder
    os.chdir(f'{dirnam}')
    data = pd.read_csv('mdis.in', delimiter='\t', header=None)
    img = data.iloc[:, 0].values
    # print(img)
    for st in img:
        if os.path.exists(f'{st}.IMG'):
            os.remove(f'{st}.IMG')
        os.symlink(f'/att/nobackup/sberton2/RING/data/{st}.IMG', f'{st}.IMG')

        # retrieve region coordinates and save to file
    c = fiona.open(f'{cwd}/tmp/clip_{idxtil}.shp')
    pol = next(iter(c))
    poly_data = pol["geometry"]["coordinates"]
    verts = [xy for xy in poly_data[0][:-1]]
    center = np.mean(verts, axis=0)
    maxv = np.max(verts, axis=0)
    to_file = np.concatenate([center, maxv - center], axis=0)
    np.savetxt(f'clip.in', to_file, fmt='%.6f')

    # go back to initial folder
    os.chdir(cwd)

if __name__ == '__main__':
    ndir = 25
    cwd = os.getcwd()
    dirnam_root = 'SP8_sfs/tile_'

    sfs_smooth = [2.5] #,5.,10.] #[2.5, 3.0, 3.5]
    sfs_prior = [1.e-6] #, 1.e-4, 1.e-3] # [1.e-4, 2.e-4, 3.e-4]

    # loop over all dirs/tiles (only needed once per dir, not per l or w)
    for idxtil in range(ndir):
        # copy template and prepare for processing
        prep_dir(cwd,dirnam=f'{dirnam_root}{idxtil}')
        # remove done_check file
        if os.path.exists(f'{dirnam_root}{idxtil}/doAllcal.done'):
            os.remove(f'{dirnam_root}{idxtil}/doAllcal.done')
        # launch doAllcal slurm script
        call_script(dirnam=f'{cwd}/{dirnam_root}{idxtil}', script='doAllcal.sh')

    # check if all slurm jobs are finished
    files = [f'{cwd}/{dirnam_root}{idxtil}/doAllcal.done' for idxtil in range(ndir)]
    wait_file(files)

    # launch SfS in all dirs/tiles (repeat for new l or w)
    for idxtil in range(ndir):
        for w in sfs_smooth:
            for l in sfs_prior:
                # remove done_check file
                if os.path.exists(f'{dirnam_root}{idxtil}/doSweep{w}{l}.done'):
                    os.remove(f'{dirnam_root}{idxtil}/doSweep{w}{l}.done')

#                call_script(f'{cwd}/{dirnam_root}{idxtil}', script='doSmoothSweep.sh', args=[str(l), str(w)])

    # check if all slurm jobs are finished
#    files = [f'{cwd}/{dirnam_root}{idxtil}/doSweep{w}{l}.done' for idxtil in range(ndir) for w in sfs_smooth for l in sfs_prior]
#    wait_file(files)

    # launch postprocessing in all dirs/tiles and settings (also repeat for new l or w)
    for idxtil in range(ndir):
        for w in sfs_smooth:
            for l in sfs_prior:
                call_script(dirnam=f'{cwd}/{dirnam_root}{idxtil}', script='summaryPlots.slurm.sh', args=[str(w), str(l)])

