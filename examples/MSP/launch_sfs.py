import os
import sys

# from shapely.geometry import mapping, Polygon
import fiona
import numpy as np
import pandas as pd

from examples.MSP.config import procroot, rootdir, datadir
from utils.copyanything import copyanything


def prep_dir(cwd,dirnam,nimg):

    print(f'Copying {nimg} images to {dirnam} and preparing dir...')
    if not os.path.exists(f'{dirnam}'):
        os.makedirs(dirnam)
        # copyanything(f"{('/').join(dirnam.split('/')[:-1])}/template", f'{dirnam}')
    copyanything(f'{rootdir}mdis_{idxtil}.in', f'{dirnam}/mdis.in')
    # exit()
    # goto folder
    os.chdir(f'{dirnam}')
    data = pd.read_csv('mdis.in', delimiter='\t', header=None)
    img = data.iloc[:, 0].values[:nimg] # only select first n images
    # print(img)

    # symlink the reference DEM to tile folder
    if os.path.islink(f'DEMref.tif'):
        os.remove(f'DEMref.tif')
    # TODO add check if the original exists
    if os.path.exists(f'{procroot}DEMref.tif'):
        os.symlink(f'{procroot}DEMref.tif', f'DEMref.tif')

    # copy scripts to folder
    if not os.path.exists(f'sfs_steps.sh'):
        os.symlink(f'{dirnam}/../../../sfs_steps.sh', 'sfs_steps.sh')
    if not os.path.exists(f'doBunAdj.sh'):
        os.symlink(f'{dirnam}/../../../doBunAdj.sh', 'doBunAdj.sh')
    
    # symlink existing IMG to tile folder
    for st in img:
        if os.path.islink(f'{st}.IMG'):
            os.remove(f'{st}.IMG')
        # TODO add check if the original exists
        if os.path.exists(f'{datadir}{st}.IMG'):
            os.symlink(f'{datadir}{st}.IMG', f'{st}.IMG')

    # retrieve region coordinates and save to file
    c = fiona.open(f'{rootdir}clip_{idxtil}.shp')
    pol = next(iter(c))
    poly_data = pol["geometry"]["coordinates"]
    verts = [xy for xy in poly_data[0][:-1]]

    maxx, maxy = np.max(verts, axis=0)
    minx, miny = np.min(verts, axis=0)
    # add 10% overlap
    maxx += 0.2*(maxx - minx)
    maxy += 0.2*(maxx - minx)
    minx -= 0.2*(maxx - minx)
    miny -= 0.2*(maxx - minx)

    to_file = np.array([minx, maxy, maxx, miny])*1e3
    np.savetxt(f'projwin.in', to_file, fmt='%.0f')

    center = np.mean(verts, axis=0)
    maxv = np.max(verts, axis=0)
    to_file = np.concatenate([center, maxv - center], axis=0)
    np.savetxt(f'clip.in', to_file, fmt='%.6f')

    # go back to initial folder
    os.chdir(cwd)

if __name__ == '__main__':
    ndir = 1
    nimg = 20
    cwd = os.getcwd()
    dirnam_root = procroot

    tiles_list = sys.argv[1:]
    tiles_list = [int(l) for l in tiles_list]

    print(tiles_list)
    
    sfs_smooth = [2.0] # [0.1, 1.0, 2.0]
    sfs_prior = [1.e-4] # [1.e-6, 1.e-5, 1.e-4]

    # # download and generate reference DEM (add DEM name as argument+path)
    # # module load doesn't work...
    # if not os.path.exists(f'{procroot}DEMref.tif'):
    #     call_script(dirnam=f'{procroot}', script=f'{cwd}/import_dem.sh')
    # else:
    #     print(f'{procroot}DEMref.tif already exists. Please check.')
    #     os.lstat('DEMref.tif', procroot)

    # loop over all dirs/tiles
    for idxtil in tiles_list: #[25,26]:
        # copy template and prepare for processing
        prep_dir(cwd,dirnam=f'{dirnam_root}tile_{idxtil}',nimg=nimg)

        # remove done_check file
        if os.path.exists(f'{dirnam_root}{idxtil}/doAllcal.done'):
            os.remove(f'{dirnam_root}{idxtil}/doAllcal.done')
        # launch doAllcal slurm script
        #call_script(dirnam=f'{cwd}/{dirnam_root}{idxtil}', script='doAllcal.sh')
    exit()
        
    # check if all slurm jobs are finished
    files = [f'{cwd}/{dirnam_root}{idxtil}/doAllcal.done' for idxtil in range(ndir)]
    #wait_file(files)
    
    # launch SfS in all dirs/tiles
    for idxtil in [21]: #range(ndir):
        df = pd.read_csv(f'{dirnam_root}{idxtil}/mdis.in',header=None, sep='\s+')
        df.columns = ['img_nam','sol_ang','res']
        df['cubidx'] = list(map(chr, list(range(97, 123))+list(range(65, 91))))[:len(df)]
        df[['sol_ang','res']] = df[['sol_ang','res']].apply(pd.to_numeric)
        df = df.loc[df.sol_ang < 240]
        # choose first image
        img_for_sfs = ['C']
        img_for_sfs.extend(df.loc[~df.cubidx.isin(img_for_sfs)].sample(frac=1)['cubidx'].values)
        img_for_sfs = [x+'.cub' for x in img_for_sfs]
        for last in range(len(img_for_sfs))[1:]:
            for l in sfs_prior:
                for w in sfs_smooth:
                # remove done_check file
                    if os.path.exists(f'{dirnam_root}{idxtil}/doSweep{w}{l}.done'):
                        os.remove(f'{dirnam_root}{idxtil}/doSweep{w}{l}.done')
                    # assign a priori DEM link to last update
                    if os.path.islink(f'{cwd}/{dirnam_root}{idxtil}/DEMfile1.tif'):
                        os.remove(f'{cwd}/{dirnam_root}{idxtil}/DEMfile1.tif')
                    os.symlink(f'sfs_run{w}{l}/run{last}-DEM-final.tif', f'{cwd}/{dirnam_root}{idxtil}/DEMfile1.tif') 

                    call_script(f'{cwd}/{dirnam_root}{idxtil}', script='doSmoothSweep.sh', args=[str(l), str(w), (' ').join([x for x in img_for_sfs[:last+1]])])

            # check if all slurm jobs are finished
            files = [f'{cwd}/{dirnam_root}{idxtil}/doSweep{w}{l}.done' for l in sfs_prior for w in sfs_smooth]
            print(f"waiting for {files}...")
            wait_file(files)

    # launch postprocessing in all dirs/tiles and settings
    for idxtil in [21]: #range(ndir):
        for w in sfs_smooth:
            for l in sfs_prior:
                call_script(dirnam=f'{cwd}/{dirnam_root}{idxtil}', script='summaryPlots.slurm.sh', args=[str(w), str(l)])

