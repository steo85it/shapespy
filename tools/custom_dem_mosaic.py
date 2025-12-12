import pandas as pd
from asp.functions import dem_mosaic, set_asp
import sys
import glob
import os
import logging
from p_tqdm import p_umap
from functools import partial

#aspdir = "/home/sberton2/nobackup/.local/opt/StereoPipeline-3.3.0-Linux/"
aspdir = "/explore/nobackup/people/sberton2/.local/opt/StereoPipeline-3.4.0-alpha-2024-05-29-x86_64-Linux/"

siteid = sys.argv[1] # 'A3CLS'
tileid = sys.argv[2] # 6
rootroot = f"/home/sberton2/nobackup/RING/code/sfs_helper/examples/HLS/{siteid}/"
rootdir = f"{rootroot}root/"
procdir = f"{rootroot}proc/tile_{tileid}/"
set_asp(aspdir)

tif_to_mosaic = sorted(glob.glob(procdir+'sfs1_0.02_0.001/tile_*/run-DEM-final.tif'))

#p_umap(partial(dem_mosaic,
#               dirnam=procdir+'sfs1_0.02_0.001/',
#               erode_length=2,
#               output_prefix=f"{tif.split('.tif')}[0]-eroded.tif"),
#       imgs=tif_to_mosaic, desc='eroding', total=len(tif_to_mosaic))

for tif in tif_to_mosaic:

    dem_mosaic(imgs=[tif],
           dirnam=procdir+'sfs1_0.02_0.001/',
           erode_length=2,
           output_prefix=f"{tif.split('.tif')[0]}-eroded.tif")
    
tif_to_mosaic = sorted(glob.glob(procdir+'sfs1_0.02_0.001/tile_*/run-DEM-final-eroded.tif'))
# and produce max_lit mosaic
dem_mosaic(imgs=tif_to_mosaic,
           dirnam=procdir+'sfs1_0.02_0.001/',
           weights_exponent=2,
           use_centerline_weights=None,
           output_prefix=f"run-DEM-final-eroded.tif")
