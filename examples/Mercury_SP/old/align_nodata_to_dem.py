import glob
import sys
import logging
import os

from utils.slurm_tools import call_script

pgda = True
max_points = 4000000
basedir = "/att/nobackup/sberton2/RING/proc/SP8_sfs/"
refdem = "/att/nobackup/sberton2/RING/data/usgs_SP_300mpp_2440_cut.tif" # "/att/nobackup/sberton2/RING/proc/SP_sfs/align/step2/step3/blended.tif"
which_engine = 'pc_align' # 'n_align'

if __name__ == '__main__':

    if len(sys.argv) > 1:
        tile0 = int(sys.argv[1])
    else:
        logging.error("Use as python align_dems.py tile_no")

    if pgda:
        tiles_dir = f"{basedir}tile_{tile0}/sfs_run2.51e-06/tile_*/"
        tiles_pre = "run*-DEM-nodata-final" # first step only
        outdir = f'{basedir}align6/tile_{tile0}/'
        prgdir = ''
    else:
        tiles_dir = "/home/sberton2/tmp/SP_aux/"
        outdir = f'/home/sberton2/tmp/align/tile_{tile0}/'
        prgdir = '/home/sberton2/tmp/StereoPipeline-2.7.0-2020-07-29-x86_64-Linux/bin/'

    if not os.path.exists(outdir):
        os.mkdir(outdir)

    print(f"{tiles_dir}{tiles_pre}.tif")
    geotiffs_list = glob.glob(f"{tiles_dir}{tiles_pre}.tif")
    print(geotiffs_list)
    
    for idx, geotiffs in enumerate(geotiffs_list):
    
    # erode margins at first step (removes artifacts)
#    call_script(outdir, script=f'{prgdir}dem_mosaic',
                # each element need a separate string, arguments of arguments included
#                args=[geotiffs,"--erode-length","15","-o",f"{outdir}trimmed-DEM-"], is_slurm=False)


        if which_engine == 'n_align':
            #add reference tiff first
            geotiffs = glob.glob(refdem)+[geotiffs] # glob.glob(f"{outdir}trimmed-DEM-*.tif")
            if len(geotiffs)>2:
                print("There should be only 2 DEMs here...")
                exit()

                call_script(outdir, script=f'{prgdir}n_align',
                # each element need a separate string, arguments of arguments included
                    args=geotiffs+["-o","align-","--threads","4","--align-to-first-cloud","--max-num-points",str(max_points),"--save-transformed-clouds"], is_slurm=False)

            pc_name = "-trans_cloud-1"
        else:
            #add reference tiff first
            geotiffs = [geotiffs]+glob.glob(refdem) # glob.glob(f"{outdir}trimmed-DEM-*.tif")
            if len(geotiffs)>2:
                print("There should be only 2 DEMs here...")
                exit()

            call_script(outdir, script=f'{prgdir}pc_align',
                    args=geotiffs+["--max-displacement","5000","--save-inv-transformed-reference-points", \
                                   "-o","align-","--highest-accuracy","--outlier-ratio","0.5","--max-num-source-points","1000000", \
                                   "--compute-translation-only"], is_slurm=False)
        #"--initial-transform-from-hillshading","translation", "--max-num-reference-points","10000000", \
            pc_name = "-trans_reference" 
         
        # points2dem (trans-cloud-1 since 0 is the main DEM I'm aligning to)
        call_script(outdir, script=f'{prgdir}point2dem',
                args=[f"{outdir}align-{pc_name}.tif","-o",f"{outdir}DEM-align-{tile0}-{idx}","-s","250","--nodata-value","-3.40282e+38"], is_slurm=False)
