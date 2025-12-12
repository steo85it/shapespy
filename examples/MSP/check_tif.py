import glob
import os.path
import sys
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import colorcet as cc
import rioxarray as rxr

body = "Mercury"
var = 'z (m)' #
method = 'diff' #'falsecolor' #
debug = False

if __name__ == '__main__':

    cwd = "/home/sberton2/Lavoro/code/"
    raster1_path = f"{cwd}python-flux/examples/gerlache/LDEM_80S_150M.tif" #nac_kplo/aux/ldem_20mpp_Stefano.tif"

    raster1_ds = rxr.open_rasterio(raster1_path)*1.e3
    raster1_ds['x'] = raster1_ds['x']*1.e3
    raster1_ds['y'] = raster1_ds['y']*1.e3
    print("- modeled dataset has been loaded")
    print(raster1_ds)

    raster1_ds.sel(band=1).plot.imshow(robust=True)
    print(raster1_ds.rio.crs)
    raster1_ds.rio.write_crs('PROJCS["Moon_South_Pole_Stereographic",GEOGCS["Moon 2000",DATUM["D_Moon_2000",'
                             'SPHEROID["Moon_2000_IAU_IAG",1737400.0,0.0]],PRIMEM["Greenwich",0],'
                             'UNIT["Degree",0.017453292519943295]],PROJECTION["Stereographic"],'
                             'PARAMETER["False_Easting",0],PARAMETER["False_Northing",0],'
                             'PARAMETER["Central_Meridian",0],PARAMETER["Scale_Factor",1],'
                             'PARAMETER["Latitude_Of_Origin",-90],UNIT["Meter",1]]', inplace=True)
    print(raster1_ds.rio.crs)

    # plt.savefig(out)
    plt.show()
    plt.close()

    raster1_ds.rio.to_raster(f"{cwd}nac_kplo/aux/LDEM_80S_150M_m.tif")

    raster2_path = '/home/sberton2/Scaricati/Mercury_Messenger_USGS_DEM_SPole_665m_v2_32bit.tif'
    raster2_ds = rxr.open_rasterio(raster2_path)
    raster2_ds.sel(band=1).plot.imshow(robust=True)
    plt.show()
    plt.close()

    print(raster2_ds.rio.crs)
