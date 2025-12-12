import glob
import sys
import logging
import os

from utils.slurm_tools import call_script

pgda = True
step = 0
if step == 0:
    max_points = 4000000 # 400000
else:
    max_points = 4000000
basedir = "/att/nobackup/sberton2/RING/proc/SP8_sfs/"
    
if __name__ == '__main__':

    if len(sys.argv) > 1:
        tile0 = int(sys.argv[1])
    else:
        logging.error("Use as python align_dems.py tile_no")

    if pgda:
        if step == 0:
            tiles_dir = f"{basedir}align5/"   # basedir if normal tile_X solution
            tiles_pre = "DEM-align-*-DEM"  # "DEMfile*1e-06" # first step only
            outdir = f'{basedir}align6/tile_{tile0}/' # this change should also be reflected in step1/2
        elif step == 1:
            tiles_dir = f"{basedir}align/"
            tiles_pre = "blended"
            outdir = f'{tiles_dir}step{step+1}/tile_{tile0}/'
        else:
            tiles_dir = f"{basedir}align/step{step}/"
            tiles_pre = "blended"
            outdir = f'{tiles_dir}step{step+1}/'
            
        prgdir = ''
    else:
        tiles_dir = "/home/sberton2/tmp/SP_aux/"
        outdir = f'/home/sberton2/tmp/align/tile_{tile0}/'
        prgdir = '/home/sberton2/tmp/StereoPipeline-2.7.0-2020-07-29-x86_64-Linux/bin/'

    if not os.path.exists(outdir):
        os.mkdir(outdir)

    geotiffs = [f for t in [tile0,tile0+1,tile0+5,tile0+6] for f in glob.glob(f"{tiles_dir}tile_{t}/{tiles_pre}.tif")
                if len(f) > 0]
    if step == 2: # we want all mega-tiles as input
        geotiffs = glob.glob(f"{tiles_dir}tile_*/{tiles_pre}.tif")

    # if step == 0:
    #     # erode margins at first step (removes artifacts)
    #     for idx,gtif in enumerate(geotiffs):
    #         call_script(outdir, script=f'{prgdir}dem_mosaic',
    #                     # each element need a separate string, arguments of arguments included
    #                                     args=[gtif,"--erode-length","15","-o",f"{outdir}trimmed-DEM-{idx}"], is_slurm=False)
    #
    #     geotiffs = glob.glob(f"{outdir}trimmed-DEM-*-tile-0.tif")

    print(geotiffs)
    call_script(outdir, script=f'{prgdir}n_align',
    # each element need a separate string, arguments of arguments included
                args=geotiffs+["-o","align-","--threads","6","--max-num-points",str(max_points),"--save-transformed-clouds"], is_slurm=False)

    # point2dem
    for i in range(4):
        call_script(outdir, script=f'{prgdir}point2dem',
                    args=[f"align--trans_cloud-{i}.tif","-o",f"DEM-align-{i}","--nodata-value","-3.40282e+38","-s","250"], is_slurm=False)
