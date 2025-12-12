from matplotlib import pyplot as plt

from tools.coverage_util import rough_imgsel_sites
from utils.gridding import new_grid

import os
from tqdm import tqdm

import numpy as np
import geopandas as gpd

import pandas as pd

procroot = "/home/sberton2/Lavoro/projects/mdis_nac_cov/"
crs_stereo_sp = ('+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=m +a=2439.4e3 ' \
                 '+b=2439.4e3 +no_defs')
crs_stereo_np = ('+proj=stere +lat_0=90 +lon_0=0 +lat_ts=90 +k=1 +x_0=0 +y_0=0 +units=m +a=2439.4e3 ' \
                 '+b=2439.4e3 +no_defs')
crs_lonlat = "+proj=lonlat +units=m +a=2439.4e3 +b=2439.4e3 +no_defs"

rootdir = "/home/sberton2/Lavoro/code/geotools/examples/sfs/Mercury/MSP/root/"
pds_index_name = 'CUMINDEX_MSGRMDS_1001'

min_resolution = 400
resolution_name = 'HORIZONTAL_PIXEL_SCALE'
max_slew = 25

debug = False
calibrate = 'mdisnac'

if __name__ == '__main__':

    latrange = None
    lonrange = None  # [0, 360]
    crs_proj = None  # crs_eqc
    siteid = 0

    shpinput = f"/home/sberton2/Lavoro/projects/DDAP_meyer/target_psr_sp_lonlat.geojson"
    box_list = gpd.read_file(shpinput)
    box_list.crs = crs_lonlat

    # print(box_list.columns)
    # print(box_list.crs)
    # print(box_list)
    # box_list.to_crs(crs_stereo_sp).plot()
    # # box_list.plot()
    # plt.show()
    # exit()

    # Read and prepare images
    # ----------------------------------
    df = pd.read_parquet(rootdir + pds_index_name + '.parquet')

    for idxbox in tqdm(box_list.iterrows(), total=len(box_list)):

        idx, box = idxbox

        outfile = f"{procroot}{siteid}/{siteid}_COV_{idx}.shp"

        # skip row if outfile already exists
        if os.path.exists(outfile):
            continue

        lon0, lat0 = [x[0] for x in zip(*box.geometry.centroid.coords)]

        if np.abs(lat0) < 60:
            crs_proj = f"+proj=eqc +lat_0={lat0} +lon_0={lon0} +lat_ts={lat0} +units=m +a=2439.4e3 +b=2439.4e3 +no_defs"
        elif lat0 >= 60:
            crs_proj = crs_stereo_np
        elif lat0 <= -60:
            crs_proj = crs_stereo_sp
        else:
            print(lon0, lat0)
            print("where are we??")
            exit()

        # define large box for images
        latrange = [lat0-2., lat0+2]
        if np.abs(lat0) < 60:
            lonrange = [lon0-2, lon0+2]

        # convert box to projected crs
        box = gpd.GeoDataFrame([box], crs=crs_lonlat)
        box = box.to_crs(crs_proj)

        # compute xy sizes for each box
        minx, miny, maxx, maxy = [x[0] for x in zip(*box.bounds.values)]
        len_x = maxx - minx
        len_y = maxy - miny

        # add 10% buffer size (meters)
        buffer_size = 0.1 * np.average([len_x, len_y])

        box = box.geometry.buffer(buffer_size, cap_style='square')

        n_cells_per_side = buffer_size * 100
        if n_cells_per_side > 40:
            n_cells_per_side = 40
        n_cells_x = None
        n_cells_y = None

        grid = new_grid(n_cells_per_side, box.bounds.values[0], n_cells_x=n_cells_x, n_cells_y=n_cells_y)
        grid_gdf = gpd.GeoDataFrame(geometry=grid, crs=crs_proj)

        grid_gdf['centroid'] = grid_gdf.centroid

        rough_imgsel_sites(df, grid_gdf, procroot, calibrate, rootdir, pds_index_name,
                           crs_lonlat, min_resolution, outfile=outfile,
                           latrange=latrange, lonrange=lonrange, crs_proj=crs_proj)
