import os
import sys
import glob
import subprocess as s
import pandas as pd
import numpy as np
# from shapely.geometry import mapping, Polygon
import fiona # needs export PROJ_LIB=/att/nobackup/sberton2/.spack_repo/opt/spack/linux-debian8-broadwell/gcc-9.3.0/proj-7.2.1-ifcg6uuvkc5svqcn5d22mfdn6ksme6df/share/proj

from utils.copyanything import copyanything
from utils.slurm_tools import call_script
from utils.wait_file import wait_file

new_order = False
start_from_iter_img = -1
max_num_img = start_from_iter_img+1
prepro = True
dirnam_root = 'proc/SP75_sfs/tile_'

def prep_dir(cwd,dirnam):

    print(f'Copying to {dirnam}...')
    if not os.path.exists(f'{dirnam}'):
        copyanything(f"{('/').join(dirnam.split('/')[:-1])}/template", f'{dirnam}')
    copyanything(f'{dirnam}/mdis_{idxtil}.in', f'{dirnam}/mdis.in')

    # goto folder
    os.chdir(f'{dirnam}')
    data = pd.read_csv('mdis.in', delimiter='\t', header=None, nrows=52) # only read 52, since indexing .cub by A..Za..z
    img = data.iloc[:, 0].values
    # print(img)
    for st in img:
        if os.path.islink(f'{st}.IMG'):
            os.remove(f'{st}.IMG')
        # TODO add check if the original exists
        os.symlink(f'/att/nobackup/sberton2/RING/data/{st}.IMG', f'{st}.IMG')

    # retrieve region coordinates and save to file
    #shpfil = f'{cwd}/tmp/mercury_SP_shp/clip_{idxtil}.shp' # mercury_NP_shp/clip_{idxtil}.shp'
    shpfil = f'{cwd}/tmp/mercury_SP_shp/SP75_shp/clip_{idxtil}.shp' # for SP75
    c = fiona.open(shpfil)
    pol = next(iter(c))
    poly_data = pol["geometry"]["coordinates"]
    verts = [xy for xy in poly_data[0][:-1]]
    center = np.mean(verts, axis=0)
    maxv = np.max(verts, axis=0)
    to_file = np.concatenate([center, 2.4*(maxv - center)], axis=0) # 2.4*half_tile to get full side length + 20% margin
    to_file *= 1.e3 # km to meters
    # save to file
    np.savetxt(f'clip.in', to_file, fmt='%.6f')
    # go back to initial folder
    os.chdir(cwd)

if __name__ == '__main__':
    ndir = 1
    cwd = os.getcwd()

    tile_nb = int(sys.argv[1])
    
    sfs_smooth = [2.5]
    sfs_prior = [1.e-6]

    if prepro:
        # loop over all dirs/tiles
        for idxtil in [tile_nb]: #range(ndir):
            # copy template and prepare for processing
            prep_dir(cwd,dirnam=f'{dirnam_root}{idxtil}')
            exit()
            # remove done_check file
            if os.path.exists(f'{dirnam_root}{idxtil}/doAllcal.done'):
                os.remove(f'{dirnam_root}{idxtil}/doAllcal.done')
                # launch doAllcal slurm script
            call_script(dirnam=f'{cwd}/{dirnam_root}{idxtil}', script='doAllcal.sh')

        # check if all slurm jobs are finished
        files = f'{cwd}/{dirnam_root}{idxtil}/doAllcal.done' # for idxtil in range(ndir)]
        print(f"waiting for {files}...")
        exit()
        wait_file(files,time_to_wait=20.*60.) # not sure why this one doesn't work (hence the timeout)...

    # back to original folder
    os.chdir(cwd)
        
    # launch SfS in all dirs/tiles
    for idxtil in [tile_nb]: #range(ndir):

        if new_order:        
            df = pd.read_csv(f'{cwd}/{dirnam_root}{idxtil}/mdis.in',header=None, sep='\s+')
            df.columns = ['img_nam','sol_ang','res']
            # get list of small and capital letters (same as ?.prj.tif to process)
            df['cubidx'] = list(map(chr, list(range(97, 123))+list(range(65, 91))))[:len(df)]
            df[['sol_ang','res']] = df[['sol_ang','res']].apply(pd.to_numeric)

            # remove images containing only noise
            imgs_with_smth = []
            for cubidx in df.cubidx.values:
                for line in s.check_output(['gdalinfo','-stats',
                                            f'{cwd}/{dirnam_root}{idxtil}/{cubidx}.prj.tif']).decode().splitlines():
                    if "STATISTICS_MAXIMUM" in line:
                        max_img = float(line.split("=")[-1])
                        if max_img > 5.e-3:
                            imgs_with_smth.append(cubidx)
            df = df.loc[df.cubidx.isin(imgs_with_smth)]
            # generate list of images to process
            img_for_sfs = [x for x in df['cubidx'].values[:15]] # eventually place here first image to process, if any in particular
            img_for_sfs.extend(df.loc[~df.cubidx.isin(img_for_sfs)].sample(frac=1)['cubidx'].values)
            img_for_sfs = [x+'.cub' for x in img_for_sfs]
            # save order to restart from checkpoint
            orderfil=open(f'{cwd}/{dirnam_root}{idxtil}/imglist_{idxtil}.in','w')
            orderfil.writelines((',').join(img_for_sfs))
            orderfil.close()
        else:
            with open(f'{cwd}/{dirnam_root}{idxtil}/imglist_{idxtil}.in', "r") as order_lst:
                lines = order_lst.readlines()
                for l in lines:
                    as_list = l.split(",")
            img_for_sfs = [x.replace("\n", "") for x in as_list]
            print(img_for_sfs)

        print(len(img_for_sfs))

        # if less valid images than settings, use all images
        if start_from_iter_img > len(img_for_sfs):
            start_from_iter_img = -1
            
        for last in range(len(img_for_sfs))[start_from_iter_img:]: # start from N if last available DEM-final is N for all cases
            print(last)
            for l in sfs_prior:
                for w in sfs_smooth:
                # remove done_check file
                    if os.path.exists(f'{cwd}/{dirnam_root}{idxtil}/doSweep{w}{l}.done'):
                        os.remove(f'{cwd}/{dirnam_root}{idxtil}/doSweep{w}{l}.done')
                    if os.path.exists(f'{cwd}/{dirnam_root}{idxtil}/doBunAdj{w}{l}.done'):
                        os.remove(f'{cwd}/{dirnam_root}{idxtil}/doBunAdj{w}{l}.done') 
                    if os.path.exists(f'{cwd}/{dirnam_root}{idxtil}/DEMfile{w}{l}.tif'):
                        os.remove(f'{cwd}/{dirnam_root}{idxtil}/DEMfile{w}{l}.tif')
                    if os.path.islink(f'{cwd}/{dirnam_root}{idxtil}/DEMfile{w}{l}.tif'):
                        os.remove(f'{cwd}/{dirnam_root}{idxtil}/DEMfile{w}{l}.tif')
                    # assign a priori DEM link to last update
                    if last > 0:
                        if os.path.exists(f'{cwd}/{dirnam_root}{idxtil}/sfs_run{w}{l}/run{last}-DEM-final.tif'):
                            os.symlink(f'{cwd}/{dirnam_root}{idxtil}/sfs_run{w}{l}/run{last}-DEM-final.tif', f'{cwd}/{dirnam_root}{idxtil}/DEMfile{w}{l}.tif') 
                        elif last-1>0: # if for some reason the last DEM failed
#                            try:
#                                print("Falling back to previous DEM...")
#                                os.symlink(f'{cwd}/{dirnam_root}{idxtil}/sfs_run{w}{l}/run{last-1}-DEM-final.tif', f'{cwd}/{dirnam_root}{idxtil}/DEMfile{w}{l}.tif')
#                            except: # if second iter, fall back to a priori
                                print("Falling back to a priori DEM...")
                                initdem = glob.glob(f'{cwd}/{dirnam_root}{idxtil}/polar75_cut_*mpp.tif')[0]
                                os.symlink(f'{initdem}', f'{cwd}/{dirnam_root}{idxtil}/DEMfile{w}{l}.tif')
                    else:
                        if os.path.islink(f'{cwd}/{dirnam_root}{idxtil}/DEMfile1.tif'):
                            os.remove(f'{cwd}/{dirnam_root}{idxtil}/DEMfile1.tif')                            
                        initdem = glob.glob(f'{cwd}/{dirnam_root}{idxtil}/polar75_cut_*mpp.tif')[0]
                        os.symlink(f'{initdem}', f'{cwd}/{dirnam_root}{idxtil}/DEMfile{w}{l}.tif')

                    #                    print(f"'{(' ').join(np.repeat(str(0.002),len([x for x in img_for_sfs[:last+1]])).tolist())}'")
                    #                    call_script(f'{cwd}/{dirnam_root}{idxtil}', script='doSmoothSweep.sh', args=[str(l), str(w),
                    #                                                                                                 (' ').join([x for x in img_for_sfs[:last+1]])]) #,  # images up to last (to process)
                    # bundle adjust images only with a priori DEM (iter 0)
                    if last == 0:
                        call_script(f'{cwd}/{dirnam_root}{idxtil}', script='doBunAdj.sh', args=[str(l), str(w)])#,  # images up to last (to process)
                        files = [f'{cwd}/{dirnam_root}{idxtil}/doBunAdj{w}{l}.done' for l in sfs_prior for w in sfs_smooth]
                        print(f"waiting for {files}...")
                        wait_file(files,time_to_wait=20.*60.) 
                        
                    # run parallel SfS on each tile
#                    call_script(f'{cwd}/{dirnam_root}{idxtil}', script='doParSfs.sh', args=[str(l), str(w),(' ').join([x for x in img_for_sfs[:last+1]])])
                    
            # check if all slurm jobs are finished
            files = [f'{cwd}/{dirnam_root}{idxtil}/doSweep{w}{l}.done' for l in sfs_prior for w in sfs_smooth]
            print(f"waiting for {files}...")
#            wait_file(files,time_to_wait=864000.)

    # launch postprocessing in all dirs/tiles and settings
    for idxtil in [tile_nb]: #range(ndir):
        for last in range(len(img_for_sfs))[:1]:
            for w in sfs_smooth:
                for l in sfs_prior:
                    call_script(dirnam=f'{cwd}/{dirnam_root}{idxtil}', script='summaryPlots.slurm.sh', args=[str(w), str(l), str(len([x for x in img_for_sfs[:]]))])
#                     continue
