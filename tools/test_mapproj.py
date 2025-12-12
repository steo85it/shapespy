from asp.functions import mapproject, set_asp, gdal_translate
#import xarray as xr
#import rioxarray
#from rasterio._io import Resampling
import os

dirnam = "/explore/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/DM2b4/proc/tile_0/"

sfsdem_path = dirnam+'sfs1_0.02_0.001/run-DEM-final_3-4-0.tif'

aspdir="/home/sberton2/nobackup/.local/opt/StereoPipeline-3.3.0-Linux/"

set_asp(aspdir)

ls_imgs = ["M131241905RE.cub", "M134844460LE.cub", "M137212514RE.cub", "M141921399RE.cub", "M141928184LE.cub", "M141934967LE.cub", "M141934967RE.cub", "M141941751LE.cub", "M141941751RE.cub", "M150068470LE.cub", "M177340605LE.cub", "M179691829RE.cub", "M180678470LE.cub", "M185403334RE.cub", "M187747924LE.cub", "M1098567811LE.cub", "M1098574958LE.cub", "M1098574958RE.cub", "M1105647304RE.cub", "M1120696648LE.cub", "M1120710849RE.cub", "M1141883475LE.cub", "M1144222804LE.cub", "M1144229917LE.cub", "M1146576313LE.cub", "M1146590534LE.cub", "M1148945610RE.cub", "M1153636708RE.cub", "M1159879672LE.cub", "M1159879672RE.cub", "M1164591380RE.cub", "M1171663731LE.cub", "M1171663731RE.cub", "M1174833454RE.cub", "M1179516710RE.cub", "M1179530901RE.cub", "M1181875360LE.cub", "M1181882429LE.cub", "M1192854324LE.cub", "M1192854324RE.cub", "M1195208671LE.cub", "M1195222724RE.cub", "M1197557120RE.cub", "M1199927204LE.cub", "M1203042910LE.cub", "M1205391800LE.cub", "M1205398837LE.cub", "M1205398837RE.cub", "M1210103727RE.cub", "M1212459759RE.cub", "M1214794709RE.cub", "M1221124452LE.cub", "M1221131494RE.cub", "M1223459543LE.cub", "M1225822680RE.cub", "M1225829723LE.cub", "M1232876866RE.cub", "M1235978472RE.cub", "M1256437539LE.cub", "M1258779563LE.cub", "M1258779563RE.cub", "M1286998151RE.cub", "M1291701450RE.cub", "M1312877135RE.cub", "M1312884152LE.cub", "M1312884152RE.cub", "M1312891183RE.cub", "M1315227517LE.cub", "M1315227517RE.cub", "M1317586979LE.cub", "M1319948796LE.cub", "M1343447670LE.cub", "M1345772867RE.cub", "M1345793926RE.cub", "M1350488985LE.cub"]

for img in ls_imgs:

    
    prj_img_path = f"{dirnam}sel_0/prj/LROC-NAC-maps/{img.split('.cub')[0]}_map.tif"

    if os.path.exists(prj_img_path):
        continue

    mapproject(from_=f"{dirnam}{img}", to=prj_img_path,
                               dem=sfsdem_path, dirnam=dirnam,
                               bundle_adjust_prefix=f"sel_0/ba_align/run"
                               #threads=num_threads,
                               #stdout=f"{dirnam}prj/{opt.targetmpp}mpp/tmp_{img}.log"
               )
