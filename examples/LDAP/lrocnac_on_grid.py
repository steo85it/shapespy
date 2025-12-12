from tools.coverage_util import rough_imgsel_sites
from utils.gridding import new_grid

import os
from tqdm import tqdm

import numpy as np
import geopandas as gpd

import pandas as pd

procroot = "/home/sberton2/Lavoro/projects/lroc_nac_cov/"
crs_stereo_sp = ("+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=m "
              "+a=1737.4e3 +b=1737.4e3 +no_defs")
crs_stereo_np = ("+proj=stere +lat_0=90 +lon_0=0 +lat_ts=90 +k=1 +x_0=0 +y_0=0 +units=m "
              "+a=1737.4e3 +b=1737.4e3 +no_defs")
crs_lonlat = "+proj=lonlat +units=m +a=1737.4e3 +b=1737.4e3 +no_defs"

rootdir = "/home/sberton2/Lavoro/projects/"
pds_index_name = 'CUMINDEX_LROC'

min_resolution = 5
max_slew = 5

debug = False
calibrate = 'lrocnac'

if __name__ == '__main__':

    latrange = None
    lonrange = None  # [0, 360]
    crs_proj = None  # crs_eqc
    siteid = 'LUNAR_SWIRLS' # 'ESM5PassiveRadiometryTargets' # 'WRINKLE_RIDGES' # 'LUNAR_IMP_LOCATIONS' #  'LOBATE_SCARPS' # 'POLAR_SCARP_LOCATIONS' # 'CX_TARGETS' #

    if False:
        lonc = 0
        latc = -90
        box_list = gpd.GeoSeries(Point([lonc, latc]), crs=crs_lonlat)
        box_list = box_list.to_crs(crs_proj)
        box_list = box_list.geometry.buffer(450, cap_style=3)
    elif False:
        shpinput = "/home/sberton2/Lavoro/projects/lroc_nac_cov/ESM5PassiveRadiometryTargets.csv"
        df = pd.read_csv(shpinput)
        df['Center_Longitude'] = df['Center_Longitude'].apply(lambda x: np.mod(x - 180.0, 360.0) - 180.0)
        box_list = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df['Center_Longitude'], df['Center_Latitude']),
                               crs=crs_lonlat)
        box_list.to_file(f"/home/sberton2/Lavoro/projects/lroc_nac_cov/ESM5PassiveRadiometryTargets.shp")
    else:
        shpinput = f"/home/sberton2/Lavoro/projects/lroc_nac_cov/{siteid}_180/{siteid}_180.SHP"
        # shpinput = "/home/sberton2/Lavoro/projects/lroc_nac_cov/POLAR_SCARP_LOCATIONS_180/POLAR_SCARP_LOCATIONS_180.SHP"
        # shpinput = "/home/sberton2/Lavoro/projects/lroc_nac_cov/LOBATE_SCARPS_180/LOBATE_SCARPS_180.SHP"
        # shpinput = "/home/sberton2/Lavoro/projects/lroc_nac_cov/WRINKLE_RIDGES_180/WRINKLE_RIDGES_180.SHP"
        # shpinput = "/home/sberton2/Lavoro/projects/lroc_nac_cov/LUNAR_IMP_LOCATIONS_180/LUNAR_IMP_LOCATIONS_180.SHP"
        box_list = gpd.read_file(shpinput)

    # print(box_list.columns)
    # print(box_list.crs)
    # print(box_list)
    # box_list.plot()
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

        # adapt input (not very efficient...)
        if ("LOBATE_SCARPS" in shpinput):
            if "Center Lon" not in box.index:
                box['Center Lon'] = np.average([box['lon_end'], box['lon_start']])

            if "Center Lat" not in box.index:
                box['Center Lat'] = np.average([box['lat_end'], box['lat_start']])

        elif ("WRINKLE_RIDGES" in shpinput):
            if "Center Lon" not in box.index:
                box['Center Lon'] = np.average([box['end_lon'], box['start_lon']])

            if "Center Lat" not in box.index:
                box['Center Lat'] = np.average([box['end_lat'], box['start_lat']])

        elif ("POLAR_SCARP" in shpinput) | ("LUNAR_IMP" in shpinput):
            box['Center Lon'] = box['LON']
            box['Center Lat'] = box['LAT']

        elif ("ESM5PassiveRadiometryTargets" in shpinput):
            box['Center Lon'] = box['Center_Longitude']
            box['Center Lat'] = box['Center_Latitude']

        elif ("LUNAR_SWIRLS" in shpinput):
            box['Center Lon'] = box['Longitude']
            box['Center Lat'] = box['Latitude']

        elif ("CX_TARGETS" not in shpinput):
            print(f"Unknown shpinput={shpinput}. Exit.")
            exit()

        if np.abs(box['Center Lat']) < 60:
            lon_0 = box['Center Lon']
            lat_0 = box['Center Lat']
            crs_proj = f"+proj=eqc +lat_0={lat_0} +lon_0={lon_0} +lat_ts={lat_0} +units=m +a=1737.4e3 +b=1737.4e3 +no_defs"
        elif box['Center Lat'] >= 60:
            crs_proj = crs_stereo_np
        elif box['Center Lat'] <= -60:
            crs_proj = crs_stereo_sp
        else:
            print(box['Center Lat'])
            print("where are we??")
            exit()

        # define large box for images
        latrange = [box['Center Lat']-1., box['Center Lat']+1]
        lonrange = [box['Center Lon']-1, box['Center Lon']+1]

        # treat linestrings and points differently
        if ("LOBATE_SCARPS" in shpinput) or ("WRINKLE_RIDGES" in shpinput):
            buffer_size = 0.5
        if ("CX_TARGETS" in shpinput):
            buffer_size = 10.
        elif ("ESM5PassiveRadiometryTargets" in shpinput):
            buffer_size = int(round(box['Diameter']/2.))
            if buffer_size < 1.:
                buffer_size = 1.
        elif ("LUNAR_SWIRLS" in shpinput):
            # bounds = box.geometry.bounds
            # width = bounds[2] - bounds[0]  # maxx - minx
            # height = bounds[3] - bounds[1]  # maxy - miny
            # buffer_size = np.average([width, height])
            buffer_size = None # useless for this
        else:
            buffer_size = 2.

        # convert buffer size to meters (consistent with crs)
        buffer_size *= 1000.

        box = gpd.GeoDataFrame([box], crs=crs_lonlat)
        box = box.to_crs(crs_proj)
        if ("LUNAR_SWIRLS" in shpinput):
            box = box.geometry
        else:
            box = box.geometry.buffer(buffer_size, cap_style=3)

        # treat linestrings and points differently
        if ("LOBATE_SCARPS" in shpinput) or ("WRINKLE_RIDGES" in shpinput) or ("LUNAR_SWIRLS" in shpinput):
            n_cells_per_side = None
            minx, miny, maxx, maxy = [x[0] for x in zip(*box.bounds.values)]
            len_x = maxx - minx
            len_y = maxy - miny
            cell_size = 1000.  # m
            n_cells_x = int(len_x / cell_size)
            n_cells_y = int(len_y / cell_size)
        else:
            n_cells_per_side = buffer_size * 10 # --> i.e., 100 m/side cells
            if n_cells_per_side > 40:
                n_cells_per_side = 40
            n_cells_x = None
            n_cells_y = None

        grid = new_grid(n_cells_per_side, box.bounds.values[0], n_cells_x=n_cells_x, n_cells_y=n_cells_y)
        grid_gdf = gpd.GeoDataFrame(geometry=grid, crs=crs_proj)

        grid_gdf['centroid'] = grid_gdf.centroid

        # grid_gdf.plot(cmap='viridis')
        # plt.show()
        # exit()

        # import xarray as xr
        # # da = xr.open_dataarray("/home/sberton2/Downloads/SLDEM2015_256_0N_60N_240_360.JP2")
        # # da['x'] = np.mod(da['x'].values - 180.0, 360.0) - 180.0
        # # print(da)
        # # da.rio.to_raster("/home/sberton2/Downloads/SLDEM2015_256_0N_60N_240_360.tif", compress='zstd')
        # # print(grid_gdf.to_crs(crs_lonlat))
        # da = xr.open_dataarray("/home/sberton2/Downloads/LDAM_10.GRD")
        # da['x'] = np.mod(da['x'].values - 180.0, 360.0) - 180.0
        # da.rio.set_crs(crs_lonlat, inplace=True)
        # da = da.sortby('x')
        #
        # da.rio.to_raster("/home/sberton2/Downloads/LDAM_10.tif", compress='zstd')
        # exit()

        rough_imgsel_sites(df, grid_gdf, procroot, calibrate, rootdir, pds_index_name,
                            crs_lonlat, min_resolution, outfile=outfile,
                           latrange=latrange, lonrange=lonrange, crs_proj=crs_proj)
        # exit()


