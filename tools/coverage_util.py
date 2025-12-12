import logging
import time

# os.chdir(f'/home/sberton2/Lavoro/projects/DDAP_NP/proc/tile_13')

import fiona
from shapely import Polygon, Point
from shapely.geometry import mapping

from sfs.preprocessing.import_cumindex import pds3_to_df, downsize
from sfs.preprocessing.preprocessing import preprocess_mdis
from utils.gridding import new_grid
from utils.mitsuta import angrange, angstd, maxdist

from matplotlib import pyplot as plt

import os
from tqdm import tqdm

import numpy as np
import geopandas as gpd

from sfs.config import SfsOpt

import pandas as pd

# procroot = "/home/sberton2/Lavoro/projects/lroc_nac_cov/"
# crs_stereo_sp = ("+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=m "
#               "+a=1737.4e3 +b=1737.4e3 +no_defs")
# crs_stereo_np = ("+proj=stere +lat_0=90 +lon_0=0 +lat_ts=90 +k=1 +x_0=0 +y_0=0 +units=m "
#               "+a=1737.4e3 +b=1737.4e3 +no_defs")
# crs_lonlat = "+proj=lonlat +units=m +a=1737.4e3 +b=1737.4e3 +no_defs"
#
# rootdir = "/home/sberton2/Lavoro/projects/"
# pds_index_name = 'CUMINDEX_LROC'
#
# min_resolution = 5
# max_slew = 5
#
# debug = False
# calibrate = 'lrocnac'


def rough_imgsel_sites(df, grid_gdf, procroot, calibrate, rootdir, pds_index_name,
                       crs_lonlat, min_resolution, outfile, latrange=None, lonrange=None,
                       crs_proj=None, debug=None):
    # get NAC footprints?
    # select images in latitudinal range
    # get list of NACs overlapping the tile
    # plot count, maxres, azimuth_range for each grid element

    # prepare some useful dirs
    os.makedirs(f'{procroot}', exist_ok=True)
    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    os.makedirs(f'{procroot}plt', exist_ok=True)

    # Read and prepare images
    #----------------------------------

    columns_subset0 = ['VOLUME_ID', 'FILE_SPECIFICATION_NAME',
                      'START_TIME',
                      'SUB_SOLAR_LONGITUDE', 'RESOLUTION',
                      'EMISSION_ANGLE',
                      'DATA_QUALITY_ID', 'SLEW_ANGLE',
                      'ORIGINAL_PRODUCT_ID',
                      'INCIDENCE_ANGLE',
                      'NAC_LINE_EXPOSURE_DURATION',
                      'CENTER_LATITUDE', 'CENTER_LONGITUDE']

    if calibrate == 'lrocnac':
        img_poly = ['UPPER_RIGHT_LATITUDE', 'UPPER_RIGHT_LONGITUDE', 'LOWER_RIGHT_LATITUDE',
                    'LOWER_RIGHT_LONGITUDE', 'LOWER_LEFT_LATITUDE', 'LOWER_LEFT_LONGITUDE',
                    'UPPER_LEFT_LATITUDE', 'UPPER_LEFT_LONGITUDE', 'DATA_QUALITY_ID']
        columns_subset = columns_subset0 + img_poly
    elif calibrate[:4] == 'mdis':
        df = preprocess_mdis(mdis_index_df=df, geojson_file_path=rootdir,
                             nacwac=str.upper(calibrate[4:]), latrange=latrange)
        columns_subset = columns_subset0 + ['geometry']
    else:
        logging.error("** get_lnac_single_cell.py: Unknown calibrate option.")
        exit()

    # if lonrange is not None:
    #     df[['CENTER_LONGITUDE']] = df[['CENTER_LONGITUDE']].apply(
    #             lambda x: np.mod(x - 180.0, 360.0) - 180.0)

    # downsize by columns and central latitude
    df = downsize(df[:], filnam=pds_index_name,
                  lat_bounds=latrange, lon_bounds=lonrange,
                  column_names=columns_subset)

    if calibrate == 'lrocnac':
        # normalize to lon=[-180,180]
        # df[['UPPER_RIGHT_LONGITUDE', 'LOWER_LEFT_LONGITUDE', 'LOWER_RIGHT_LONGITUDE',
        #     'UPPER_LEFT_LONGITUDE']] = \
        #     df[['UPPER_RIGHT_LONGITUDE', 'LOWER_LEFT_LONGITUDE', 'LOWER_RIGHT_LONGITUDE',
        #         'UPPER_LEFT_LONGITUDE']].apply(
        #         lambda x: np.mod(x - 180.0, 360.0) - 180.0)
        # transform to (lon, lat) tuple demanded by shapely
        df['UR'] = df[['UPPER_RIGHT_LONGITUDE', 'UPPER_RIGHT_LATITUDE']].astype('float').apply(tuple, axis=1)
        df['LR'] = df[['LOWER_RIGHT_LONGITUDE', 'LOWER_RIGHT_LATITUDE']].astype('float').apply(tuple, axis=1)
        df['LL'] = df[['LOWER_LEFT_LONGITUDE', 'LOWER_LEFT_LATITUDE']].astype('float').apply(tuple, axis=1)
        df['UL'] = df[['UPPER_LEFT_LONGITUDE', 'UPPER_LEFT_LATITUDE']].astype('float').apply(tuple, axis=1)
        # generate geodf of polygons in lonlat and convert to stereo
        gpol = gpd.GeoDataFrame(df.loc[:, ['LL', 'LR', 'UR', 'UL']].apply(lambda x: Polygon(x), axis=1),
                                columns=['geometry'], crs=crs_lonlat)
        # add image polygons to other info from label
        df = pd.merge(df, gpol, left_index=True, right_index=True)
        df = df.loc[:, ~df.columns.duplicated()].copy()
        input_images = gpd.GeoDataFrame(df, geometry='geometry', crs=crs_lonlat)
    elif calibrate[:4] == 'mdis':
        input_images = gpd.GeoDataFrame(df, geometry='geometry', crs=crs_lonlat)
    else:
        logging.error("** get_lnac_single_cell.py: Unknown calibrate option.")
        exit()

    # bring to proj crs
    input_images = input_images.to_crs(crs_proj)

    # set selection criteria to get "good obs"
    incidence_limit = 2 if np.abs(np.average(latrange)) < 80 else 0.
    select_criteria = ((input_images['RESOLUTION'] < min_resolution) & (input_images['RESOLUTION'] > 0.)
                       & (input_images['SLEW_ANGLE'].abs() <= (5 if calibrate == 'lrocnac' else 45))
                       & (input_images['DATA_QUALITY_ID'] == 0)
                       & (90. - input_images['INCIDENCE_ANGLE'] > incidence_limit) # incidence angle check that sometimes needs to be commented out
                       # & (input_images['NAC_LINE_EXPOSURE_DURATION'] < 5e-3)
                       )

    if debug:
        # plot histo of available images to set selection criteria
        axs = input_images[['RESOLUTION', 'SUB_SOLAR_LONGITUDE', 'DATA_QUALITY_ID', 'SLEW_ANGLE',
                        'FILE_SPECIFICATION_NAME', #'EXPOSURE_DURATION',
                        'INCIDENCE_ANGLE', 'EMISSION_ANGLE']].hist(figsize=(15, 10), layout=(3, 3))
        plt.tight_layout()
        filnam = f"{procroot}img_hist.pdf"
        plt.savefig(filnam)
        logging.info(f"Histogram of selected images saved in {filnam}")

    # got subselection of images
    input_images = input_images.loc[select_criteria, ['FILE_SPECIFICATION_NAME', 'SUB_SOLAR_LONGITUDE',
                                                      'INCIDENCE_ANGLE', 'RESOLUTION', 'geometry']]

    # assign images to cells
    # Spatial join between input_images and grid_gdf
    merged = gpd.sjoin(input_images, grid_gdf, how='left', op='intersects').rename({'index_right': 'cell'}, axis=1)
    merged = merged.dropna()

    # Create a mask for FILE_SPECIFICATION_NAME with counts of SUB_SOLAR_LONGITUDE > 10% of grid_gdf length
    cells_per_img = merged.groupby('FILE_SPECIFICATION_NAME').count().rename(
        {'SUB_SOLAR_LONGITUDE': 'cells_per_img'}, axis=1)['cells_per_img']
    # cells_per_img.rename({'SUB_SOLAR_LONGITUDE': 'cells_per_img'}, inplace=True)
    # print(cells_per_img.sort_values())
    mask = cells_per_img > 0.1 * len(grid_gdf)

    # Filter out rows where the FILE_SPECIFICATION_NAME matches the mask
    merged = merged.loc[merged['FILE_SPECIFICATION_NAME'].isin(mask[mask].index)]

    # save list of overlapping images for testing purposes
    df_out = merged.drop_duplicates(subset=['FILE_SPECIFICATION_NAME'])
    df_out = df_out[['FILE_SPECIFICATION_NAME', 'SUB_SOLAR_LONGITUDE', 'INCIDENCE_ANGLE', 'RESOLUTION']]
    df_out['img_name'] = df_out['FILE_SPECIFICATION_NAME'].apply(os.path.basename).apply(lambda x: x.split('.')[0].strip())
    df_out = pd.merge(df_out, cells_per_img, left_on='FILE_SPECIFICATION_NAME', right_index=True)
    df_out.to_csv(f'{outfile.split(".")[0]}.csv', index=False)

    print(f"{len(df_out)} images selected.")

    # save histo of info
    df_out.hist(figsize=(10, 10), layout=(2, 2))
    plt.title(f"Histogram of selected images {os.path.basename(outfile).split('.')[0]}")
    plt.tight_layout()
    plt.savefig(f'{outfile.split(".")[0]}.png')
    # print(df_out.sort_values('cells_per_img'))
    # exit()
    # grid_gdf.reset_index().plot(cmap='viridis')
    # plt.show()
    #
    # input_images.plot()
    # plt.show()
    #
    # merged.plot('cell')
    # plt.show()
    #
    # merged.to_crs(crs_lonlat).plot('cell')
    # plt.show()
    # exit()

    print(f"Removing {len(merged.loc[~merged.is_valid])} rows out of {len(merged)}.")
    merged = merged.loc[merged.is_valid]
    # print(merged.geometry.is_valid_reason())
    # merged.geometry = merged.geometry.make_valid()

    merged['n_nac'] = 1
    dissolve = merged.dissolve(by="cell", aggfunc="count")
    # put this into cell
    grid_gdf.loc[dissolve.index, 'n_nac'] = dissolve.n_nac.values

    groupby_merged = merged.groupby('cell')

    range_sol_long = groupby_merged['SUB_SOLAR_LONGITUDE'].apply(lambda x: angrange(x.values))
    grid_gdf.loc[range_sol_long.index, 'sollon_rng'] = range_sol_long.values

    std_sol_long = groupby_merged['SUB_SOLAR_LONGITUDE'].apply(lambda x: angstd(x.values))
    grid_gdf.loc[std_sol_long.index, 'sollon_std'] = std_sol_long.values

    maxdist_sol_long = groupby_merged['SUB_SOLAR_LONGITUDE'].apply(lambda x: maxdist(x.values))
    grid_gdf.loc[maxdist_sol_long.index, 'sollon_max'] = maxdist_sol_long.values

    # write to shapefile
    # Define a polygon feature geometry with one attribute
    schema = {
        'geometry': 'Polygon',
        'properties': {'id': 'int', 'n_nac': 'int',
                       'sollon_rng': 'float',
                       'sollon_std': 'float',
                       'sollon_max': 'float'
                       }
    }

    grid_gdf = grid_gdf.to_crs(crs_lonlat)

    filename = outfile
    with fiona.open(filename, 'w', 'ESRI Shapefile', schema, crs=crs_lonlat) as c:
        ## If there are multiple geometries, put the "for" loop here
        for row in grid_gdf.iterrows():
            rowname = row[0]
            row = row[-1]
            c.write({
                'geometry': mapping(row.geometry),
                'properties': {'id': int(rowname),
                               'n_nac': int(np.nan_to_num(row.n_nac)),
                               'sollon_rng': np.nan_to_num(row.sollon_rng),
                               'sollon_std': np.nan_to_num(row.sollon_std),
                               'sollon_max': np.nan_to_num(row.sollon_max)
                               },
                'crs': crs_proj
            })

    print(f"- Results saved to {filename}.")

    if False:
        fig, ax = plt.subplots()
        # ds = xr.load_dataset("/home/sberton2/Lavoro/projects/DDAP_NP/prioridem/mladata_latlonrad_80_90-DEM_fill.tif")
        # ds.band_data.plot(ax=ax)
        grid_gdf.plot(column='n_nac', figsize=(12, 8), cmap='viridis', edgecolor="grey", legend=True, ax=ax)
        plt.autoscale(False)
        # ax.axis('off')
        plt.show()

    return filename

# if __name__ == '__main__':
#
#     latrange = None
#     lonrange = None  # [0, 360]
#     crs_proj = None  # crs_eqc
#     siteid = 'LUNAR_SWIRLS' # 'ESM5PassiveRadiometryTargets' # 'WRINKLE_RIDGES' # 'LUNAR_IMP_LOCATIONS' #  'LOBATE_SCARPS' # 'POLAR_SCARP_LOCATIONS' # 'CX_TARGETS' #
#
#     if False:
#         lonc = 0
#         latc = -90
#         box_list = gpd.GeoSeries(Point([lonc, latc]), crs=crs_lonlat)
#         box_list = box_list.to_crs(crs_proj)
#         box_list = box_list.geometry.buffer(450, cap_style=3)
#     elif False:
#         shpinput = "/home/sberton2/Lavoro/projects/lroc_nac_cov/ESM5PassiveRadiometryTargets.csv"
#         df = pd.read_csv(shpinput)
#         df['Center_Longitude'] = df['Center_Longitude'].apply(lambda x: np.mod(x - 180.0, 360.0) - 180.0)
#         box_list = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df['Center_Longitude'], df['Center_Latitude']),
#                                crs=crs_lonlat)
#         box_list.to_file(f"/home/sberton2/Lavoro/projects/lroc_nac_cov/ESM5PassiveRadiometryTargets.shp")
#     else:
#         shpinput = f"/home/sberton2/Lavoro/projects/lroc_nac_cov/{siteid}_180/{siteid}_180.SHP"
#         # shpinput = "/home/sberton2/Lavoro/projects/lroc_nac_cov/POLAR_SCARP_LOCATIONS_180/POLAR_SCARP_LOCATIONS_180.SHP"
#         # shpinput = "/home/sberton2/Lavoro/projects/lroc_nac_cov/LOBATE_SCARPS_180/LOBATE_SCARPS_180.SHP"
#         # shpinput = "/home/sberton2/Lavoro/projects/lroc_nac_cov/WRINKLE_RIDGES_180/WRINKLE_RIDGES_180.SHP"
#         # shpinput = "/home/sberton2/Lavoro/projects/lroc_nac_cov/LUNAR_IMP_LOCATIONS_180/LUNAR_IMP_LOCATIONS_180.SHP"
#         box_list = gpd.read_file(shpinput)
#
#     # print(box_list.columns)
#     # print(box_list.crs)
#     # print(box_list)
#     # box_list.plot()
#     # plt.show()
#     # exit()
#
#     # Read and prepare images
#     # ----------------------------------
#     df = pd.read_parquet(rootdir + pds_index_name + '.parquet')
#
#     for idxbox in tqdm(box_list.iterrows(), total=len(box_list)):
#
#         idx, box = idxbox
#
#         outfile = f"{procroot}{siteid}/{siteid}_COV_{idx}.shp"
#
#         # skip row if outfile already exists
#         if os.path.exists(outfile):
#             continue
#
#         # adapt input (not very efficient...)
#         if ("LOBATE_SCARPS" in shpinput):
#             if "Center Lon" not in box.index:
#                 box['Center Lon'] = np.average([box['lon_end'], box['lon_start']])
#
#             if "Center Lat" not in box.index:
#                 box['Center Lat'] = np.average([box['lat_end'], box['lat_start']])
#
#         elif ("WRINKLE_RIDGES" in shpinput):
#             if "Center Lon" not in box.index:
#                 box['Center Lon'] = np.average([box['end_lon'], box['start_lon']])
#
#             if "Center Lat" not in box.index:
#                 box['Center Lat'] = np.average([box['end_lat'], box['start_lat']])
#
#         elif ("POLAR_SCARP" in shpinput) | ("LUNAR_IMP" in shpinput):
#             box['Center Lon'] = box['LON']
#             box['Center Lat'] = box['LAT']
#
#         elif ("ESM5PassiveRadiometryTargets" in shpinput):
#             box['Center Lon'] = box['Center_Longitude']
#             box['Center Lat'] = box['Center_Latitude']
#
#         elif ("LUNAR_SWIRLS" in shpinput):
#             box['Center Lon'] = box['Longitude']
#             box['Center Lat'] = box['Latitude']
#
#         elif ("CX_TARGETS" not in shpinput):
#             print(f"Unknown shpinput={shpinput}. Exit.")
#             exit()
#
#         if np.abs(box['Center Lat']) < 60:
#             lon_0 = box['Center Lon']
#             lat_0 = box['Center Lat']
#             crs_proj = f"+proj=eqc +lat_0={lat_0} +lon_0={lon_0} +lat_ts={lat_0} +units=m +a=1737.4e3 +b=1737.4e3 +no_defs"
#         elif box['Center Lat'] >= 60:
#             crs_proj = crs_stereo_np
#         elif box['Center Lat'] <= -60:
#             crs_proj = crs_stereo_sp
#         else:
#             print(box['Center Lat'])
#             print("where are we??")
#             exit()
#
#         # define large box for images
#         latrange = [box['Center Lat']-1., box['Center Lat']+1]
#         lonrange = [box['Center Lon']-1, box['Center Lon']+1]
#
#         # treat linestrings and points differently
#         if ("LOBATE_SCARPS" in shpinput) or ("WRINKLE_RIDGES" in shpinput):
#             buffer_size = 0.5
#         if ("CX_TARGETS" in shpinput):
#             buffer_size = 10.
#         elif ("ESM5PassiveRadiometryTargets" in shpinput):
#             buffer_size = int(round(box['Diameter']/2.))
#             if buffer_size < 1.:
#                 buffer_size = 1.
#         elif ("LUNAR_SWIRLS" in shpinput):
#             # bounds = box.geometry.bounds
#             # width = bounds[2] - bounds[0]  # maxx - minx
#             # height = bounds[3] - bounds[1]  # maxy - miny
#             # buffer_size = np.average([width, height])
#             buffer_size = None # useless for this
#         else:
#             buffer_size = 2.
#
#         # convert buffer size to meters (consistent with crs)
#         buffer_size *= 1000.
#
#         box = gpd.GeoDataFrame([box], crs=crs_lonlat)
#         box = box.to_crs(crs_proj)
#         if ("LUNAR_SWIRLS" in shpinput):
#             box = box.geometry
#         else:
#             box = box.geometry.buffer(buffer_size, cap_style=3)
#
#         # treat linestrings and points differently
#         if ("LOBATE_SCARPS" in shpinput) or ("WRINKLE_RIDGES" in shpinput) or ("LUNAR_SWIRLS" in shpinput):
#             n_cells_per_side = None
#             minx, miny, maxx, maxy = [x[0] for x in zip(*box.bounds.values)]
#             len_x = maxx - minx
#             len_y = maxy - miny
#             cell_size = 1000.  # m
#             n_cells_x = int(len_x / cell_size)
#             n_cells_y = int(len_y / cell_size)
#         else:
#             n_cells_per_side = buffer_size * 10 # --> i.e., 100 m/side cells
#             if n_cells_per_side > 40:
#                 n_cells_per_side = 40
#             n_cells_x = None
#             n_cells_y = None
#
#         grid = new_grid(n_cells_per_side, box.bounds.values[0], n_cells_x=n_cells_x, n_cells_y=n_cells_y)
#         grid_gdf = gpd.GeoDataFrame(geometry=grid, crs=crs_proj)
#
#         grid_gdf['centroid'] = grid_gdf.centroid
#
#         # grid_gdf.plot(cmap='viridis')
#         # plt.show()
#         # exit()
#
#         # import xarray as xr
#         # # da = xr.open_dataarray("/home/sberton2/Downloads/SLDEM2015_256_0N_60N_240_360.JP2")
#         # # da['x'] = np.mod(da['x'].values - 180.0, 360.0) - 180.0
#         # # print(da)
#         # # da.rio.to_raster("/home/sberton2/Downloads/SLDEM2015_256_0N_60N_240_360.tif", compress='zstd')
#         # # print(grid_gdf.to_crs(crs_lonlat))
#         # da = xr.open_dataarray("/home/sberton2/Downloads/LDAM_10.GRD")
#         # da['x'] = np.mod(da['x'].values - 180.0, 360.0) - 180.0
#         # da.rio.set_crs(crs_lonlat, inplace=True)
#         # da = da.sortby('x')
#         #
#         # da.rio.to_raster("/home/sberton2/Downloads/LDAM_10.tif", compress='zstd')
#         # exit()
#
#         rough_imgsel_sites(df, grid_gdf, outfile=outfile,
#                            latrange=latrange, lonrange=lonrange, crs_proj=crs_proj)
#         # exit()


