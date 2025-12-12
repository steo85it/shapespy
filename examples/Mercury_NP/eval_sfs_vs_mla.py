import os
import subprocess as s

from old_tools import sel_altdata_in_tile
# from sfs_helpers.copyanything import copyanything
from utils.slurm_tools import call_script
from utils.wait_file import wait_file

if __name__ == '__main__':
    #ndir = 3
    tiles = [2] # np.arange(0,25)
    cwd = os.getcwd()
    dirnam_root = 'tile_'

    sfs_smooth = [2.5] #, 3.0, 3.5]
    sfs_prior = [1.e-6] #, 2.e-4, 3.e-4]

    # launch pc_align over all dirs/tiles and settings
    for idxtil in tiles:
        #try:
        sel_altdata_in_tile.run(dirnam=f'{cwd}/{dirnam_root}{idxtil}')
        #    continue
        #except:
        #    print(f"*** issue with tile {idxtil}")

        for w in sfs_smooth:
            for l in sfs_prior:
                # remove done_check file
                if os.path.exists(f'{cwd}/{dirnam_root}{idxtil}/doalign{w}{l}.done'):
                    os.remove(f'{cwd}/{dirnam_root}{idxtil}/doalign{w}{l}.done')
                call_script(dirnam=f'{cwd}/{dirnam_root}{idxtil}', script='alignSLURM.sh', args=['4','1000',str(w), str(l)])
                continue

    # out of tile dir
    os.chdir(cwd)
    # check if all slurm jobs are finished
    files = [f'{cwd}/{dirnam_root}{idxtil}/doalign{w}{l}.done'
             for idxtil in tiles for w in sfs_smooth for l in sfs_prior]
    #print(f"waiting for {files}")
    wait_file(files)

    # generate load file for slurm
    with open(f"{cwd}/load_dem2altres", "w") as myfile:
        [myfile.write(f"python dem2altres.py {idxtil} {w} {l}"+'\n')
            for idxtil in tiles for w in sfs_smooth for l in sfs_prior]

    iostat = s.call(
        ['/home/sberton2/launchLISTslurm', 'load_dem2altres', 'dem2altres', '1',
         '00:30:00', '5Gb', '20'])
    if iostat != 0:
        print("*** dem2altres failed")
        exit(iostat)
    else:
        print("## Processing done!")

    # # loop over all dirs/tiles
    # if os.path.exists(f'load_dem2altres'):
    #     os.remove(f"load_dem2altres")
    # for idxtil in tiles:
    #     for w in sfs_smooth:
    #         for l in sfs_prior:
    #
                #
                # os.chdir(f"{cwd}/{dirnam_root}{idxtil}")
                # #
                # MLAdata = f'mladata_latlonrad.csv'
                # sfs_outdir = f"{cwd}/{dirnam_root}{idxtil}/sfs_run{w}{l}/"
                # pc_align_outdir = f"{cwd}/{dirnam_root}{idxtil}/pc_align_MLA/{w}{l}"
                #
                # preDEM = f'{sfs_outdir}run-DEM-final.tif'
                # postDEM = f'{pc_align_outdir}-alignedMLA-DEM.tif'
                # crs_merc_np_stereo = '+proj=stere +lat_0=90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=m +a=2440e3 +b=2440e3 +no_defs'  # km, else for meters a*1000, b*1000
                #
                # try:
                #     # run postprocessing
                #     dem2altres.run(altdata=MLAdata, demlist=[preDEM, postDEM], crs=crs_merc_np_stereo, outnam=f'{pc_align_outdir}-MLAvsDEM',basedir='')
                #     dem2altres.getstats(f'{pc_align_outdir}-MLAvsDEM',basedir='')
                #     dem2altres.plot(f'{pc_align_outdir}-MLAvsDEM',basedir='')
                # except:
                #     print(f"Processing failed at {idxtil}-{w}{l}")
                    
        # os.chdir(cwd)
