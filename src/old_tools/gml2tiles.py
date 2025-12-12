#!/usr/bin/env python3
# ----------------------------------
# Read gml from ISIS containing polygons of MDIS images and relate images to lonlat tiles on the surface
# ----------------------------------
# Author: Stefano Bertone
# Created: 01-Sep-2020
#
import sys
import xml.etree.cElementTree as ET
from glob import glob

import numpy as np
import pandas as pd
# options
from tqdm import tqdm

# import pyproj
# import matplotlib.pyplot as plt
# import cartopy.crs as ccrs
#
# from dem_util import get_demz_grd

debug = False
new_img_list_per_tile = True # False
root = '/home/sberton2/tmp/RING/'

# subroutines
def parser(item1, item2):
    return item1.text, item2.text

def parse_one_series(series):
    return [parser(item1, item2) for item1, item2 in
            zip(series.iter(tag='{http://www.opengis.net/gml}X'),  # '{http://www.opengis.net/waterml/2.0}time'),
                series.iter(tag='{http://www.opengis.net/gml}Y'))]  # '{http://www.opengis.net/waterml/2.0}value'))]

def get_img_per_tile(files):

    lat_bounds, lon_tiles_dict = get_ring()
    lon_tiles = lon_tiles_dict.values()

    df_list = []
    for f in tqdm(files):
        tree = ET.ElementTree(file=f)  # '/home/sberton2/tmp/test.xml') #

        # parse and read external bounds
        external_bounds = zip(*(parse_one_series(series) for series in
                                tree.iter(
                                    tag='{http://www.opengis.net/gml}coord')))  # '{http://www.opengis.net/waterml/2.0}MeasurementTimeseries')))

        ### max lat and lon
        # deconvolute these stupid zips (actually useless as min and max of poly df give the same ^^)
        min, max = zip(*external_bounds)
        dict_min = dict(zip(['lon', 'lat'], min[0]))
        dict_max = dict(zip(['lon', 'lat'], max[0]))
        df = pd.DataFrame.from_dict(dict(zip(['min', 'max'], [dict_min, dict_max]))).astype('float')
        # print(df)
        #############################

        lat_min = df.loc['lat', 'min']
        lat_max = df.loc['lat', 'max']
        lon_min = df.loc['lon', 'min']
        lon_max = df.loc['lon', 'max']

        # check if image crosses lat ring
        in_lat_ring = (((lat_min < lat_bounds[0]) & (lat_max > lat_bounds[1])) +
                       ((lat_min > lat_bounds[0]) & (lat_min < lat_bounds[1])) +
                       ((lat_max > lat_bounds[0]) & (lat_max < lat_bounds[1])))
        if in_lat_ring:
            # loop over all tiles and associate array with True tiles (possibly inefficient...)
            ok_tiles = []
            for current_tile in range(len(lon_tiles)):
                in_tile = (((lon_min < lon_tiles_dict[current_tile][0]) & (lon_max > lon_tiles_dict[current_tile][1])) +
                           ((lon_min > lon_tiles_dict[current_tile][0]) & (lon_min < lon_tiles_dict[current_tile][1])) +
                           ((lon_max > lon_tiles_dict[current_tile][0]) & (lon_max < lon_tiles_dict[current_tile][1])))
                if in_tile:
                    ok_tiles.append(current_tile)
            df_list.append(
                [f.split('/')[-1].split('.')[0], lon_min, lon_max, lat_min, lat_max, (ok_tiles[0], ok_tiles[-1])])
            if debug:
                print(f, (lon_min, lon_max), ok_tiles)
        else:
            if debug:
                print(f + " not in ring. Remove. (", lat_min, lat_max, ")")
            pass
        # exit()
    df = pd.DataFrame(df_list, columns=['file', 'lon_min', 'lon_max', 'lat_min', 'lat_max', 'in_tiles'])

    return df

def poly_per_tile(df,selected_tile):
    """
    gml files need to be in root + 'out/*.gml'
    :param df:
    """
    # extract images covering the selected tile
    imgs_in_tile = []
    for idx, x in enumerate(df.loc[:, 'in_tiles']):
        low, high = x
        if low <= selected_tile <= high:
            imgs_in_tile.append(idx)
    # TODO images around lon==0 give some trouble... but they will be excluded in next step anyway
    # not_greenwich_images = (df.lon_max != 360.)&(df.lon_min != 0.)
    # select images on tile
    df_intile = df.loc[imgs_in_tile]  # .loc[not_greenwich_images]
    print(df_intile)

    # read gml only for a subset of images
    imgid = df_intile.file.values
    files = [root + 'out/' + x + '.gml' for x in imgid]
    # print(files)
    poly_intile = []
    # set projection to NP stereo for Mercury
    # crs = '+proj=stere +lat_0=90 +lon_0=0 +lat_ts=90 +k=1 +x_0=0 +y_0=0 +units=km +a=2440 +b=2440 +no_defs'  # km, else for meters a*1000, b*1000
    # p = pyproj.Proj(crs)
    for idx, f in enumerate(files[:]):
        tree = ET.ElementTree(file=f)
        # parse and read polygon
        poly = [parser(series, series) for series in
                tree.iter(tag='{http://www.opengis.net/gml}coordinates')]
        poly = poly[0][0].strip().split(' ')
        poly_df = pd.DataFrame([x.split(',') for x in poly], columns=['lon', 'lat'])

        # print(poly_df.max(axis=0))
        # print(poly_df.min(axis=0))
        # exit()

        # xi, yi = p(poly_df.lon.values, poly_df.lat.values, inverse=False)
        # poly_intile.extend([(idx, x, y, phi, th) for x, y, phi, th in zip(xi, yi, poly_df.lon.values, poly_df.lat.values)])
        poly_intile.extend([(imgid[idx], phi, th) for phi, th in zip(poly_df.lon.values, poly_df.lat.values)])
    df = pd.DataFrame(poly_intile, columns=['img', 'lon', 'lat'])
    df.index.name = "#tile:"+str(selected_tile)

    return df


def get_ring():
    # define tiles (lon_step deg in longitude, overlap of overlap deg)
    min_lon = 0.
    max_lon = 360.
    lon_step = 17.
    overlap = 5.
    tmp = np.arange(min_lon, max_lon, lon_step - overlap)
    lon_tiles = list(zip(tmp, tmp + lon_step))
    lon_tiles_dict = dict(zip(range(len(lon_tiles)), lon_tiles))
    # for this study, we just want a latitudinal ring
    max_lat = 84.
    min_lat = 82.
    lat_bounds = [min_lat, max_lat]
    # select longitudinal tile out of dict below
    # print(lon_tiles_dict)

    return lat_bounds, lon_tiles_dict

def process(selected_tile):

    # lat_bounds, lon_tiles_dict = get_ring()
    # selected_tile = 10

    iofil = root + 'tmp/img_per_tile.pkl'
    if new_img_list_per_tile:
        files = glob(root+'out/*.gml')
        img_assign_df = get_img_per_tile(files=files)
        img_assign_df.to_pickle(iofil)
    else:
        img_assign_df = pd.read_pickle(iofil)
        print("# Images rough assignments read from",iofil)

    poly_intile_df= poly_per_tile(img_assign_df,selected_tile)
    # print(poly_intile_df)
    filnam = root+'tmp/df_poly_intile_'+str(selected_tile)+'.pkl'
    poly_intile_df.to_pickle(filnam)
    print("# Polygons for tile", selected_tile,"saved to",filnam)

if __name__ == '__main__':

    if len(sys.argv) > 1:
        selected_tile = sys.argv[1]
    else:
        print('### usage: python3 gml2tiles.py file (file=-1 for prepro)' )
        exit()

    process(selected_tile)

    exit()

 #    # plotting stuff to cannibalize
 #    # import DEM
 #    lon_dem = np.arange(0,90,0.015)
 #    lat_dem = np.arange(82,84,0.015)
 #    lon_dem, lat_dem = np.meshgrid(lon_dem, lat_dem)
 #    xi_dem, yi_dem = p(lon_dem, lat_dem, inverse=False)
 #
 #    dem = get_demz_grd(filin='/home/sberton2/Works/NASA/Mercury_tides/aux/HDEM_64.GRD',lon=lon_dem.ravel(),lat=lat_dem.ravel())
 #    # print(dem)
 #
 #    fig = plt.figure(figsize=(10, 10))
 #
 #    # crs_proj4 = dict(zip(['proj','lat_0','lon_0','lat_ts','k','x_0','y_0','units','a','b'],['stere',90,0,90,1,0,0,'km',2440,2440]))   # km, else for meters a*1000, b*1000
 #    # print(ccrs.NorthPolarStereo().proj4_params)
 #    # exit()
 #    ax = fig.add_subplot(1, 1, 1, projection=ccrs.NorthPolarStereo())
 #
 # #, #ccrs.PlateCarree(),
 #                # cmap='nipy_spectral')
 #    # ax.coastlines()
 #    # ax.set_global()
 #    # print(lon_dem.shape,lat_dem.shape,dem.shape)
 #    ax.contourf(xi_dem, yi_dem, dem.reshape(lon_dem.shape),
 #               transform=ccrs.NorthPolarStereo()) # ccrs.PlateCarree())
 #
 #    ax.scatter(df.x[::20], df.y[::20],
 #                transform=ccrs.NorthPolarStereo(),marker='.',s=0.2,c='r')
 #    # ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
 #    #               linewidth=2, color='gray', alpha=0.5, linestyle='--')
 #    plt.savefig(root+'tmp/test.png')