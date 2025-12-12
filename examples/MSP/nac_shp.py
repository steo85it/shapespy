import fiona
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon, mapping

from examples.Lunar_SP.config import rootdir, pds_index_name

# define projection
crs_moon_lonlat = "+proj=lonlat +units=m +a=1737.4e3 +b=1737.4e3 +no_defs"
crs_stereo = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=km +a=1737.4e3 +b=1737.4e3 +no_defs'  # km, else for meters a*1000, b*1000
crs_stereo_meters = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=m +a=1737.4e3 +b=1737.4e3 +no_defs'  # km, else for meters a*1000, b*1000

cells = [468, 469, 485, 486]
# read full cumindex
df_full = pd.read_pickle(rootdir + pds_index_name + '.pkl')

for icell in cells:
    # CODE
    mdis_file = f"{rootdir}mdis_{icell}.in"
    imglist = pd.read_csv(mdis_file, header=None, sep="\s+")
    imglist.columns = ['img_id', 'resolution', 'azimuth', 'incidence']
    imglist = imglist.iloc[:20]
    # print(imglist)

    df = df_full.loc[df_full.PRODUCT_ID.isin(imglist.img_id.values)].reset_index(drop=True)

    # normalize to lon=[-180,180]
    df[['UPPER_RIGHT_LONGITUDE', 'LOWER_LEFT_LONGITUDE', 'LOWER_RIGHT_LONGITUDE', 'UPPER_LEFT_LONGITUDE']] = \
        df[['UPPER_RIGHT_LONGITUDE', 'LOWER_LEFT_LONGITUDE', 'LOWER_RIGHT_LONGITUDE', 'UPPER_LEFT_LONGITUDE']].apply(
            lambda x: np.mod(x - 180.0, 360.0) - 180.0)
    # transform to (lon, lat) tuple demanded by shapely
    df['UR'] = df[['UPPER_RIGHT_LONGITUDE', 'UPPER_RIGHT_LATITUDE']].astype('float').apply(tuple, axis=1)
    df['LR'] = df[['LOWER_RIGHT_LONGITUDE', 'LOWER_RIGHT_LATITUDE']].astype('float').apply(tuple, axis=1)
    df['LL'] = df[['LOWER_LEFT_LONGITUDE', 'LOWER_LEFT_LATITUDE']].astype('float').apply(tuple, axis=1)
    df['UL'] = df[['UPPER_LEFT_LONGITUDE', 'UPPER_LEFT_LATITUDE']].astype('float').apply(tuple, axis=1)
    # generate geodf of polygons in lonlat and convert to stereo
    gpol = gpd.GeoDataFrame(df.loc[:, ['LL', 'LR', 'UR', 'UL']].apply(lambda x: Polygon(x), axis=1), columns=['geometry'])
    gpol.crs = crs_moon_lonlat
    gpol_stereo = gpol.to_crs(crs_stereo)
    gpol_stereo['sol_lon'] = (df['SUB_SOLAR_LONGITUDE'].values / 30.).astype(int) * 30.
    # print(gpol_stereo)

    # cut to tile
    tile = gpd.read_file(f"{rootdir}clip_{icell}.shp")
    tile.crs = crs_stereo
    gpol_stereo_within = gpd.overlay(gpol_stereo, tile, how='intersection')
    # print(gpol_stereo_within)

    # write to shapefile
    schema = {
        'geometry': 'Polygon',
        'properties': {'azi': 'int'}
    }
    filename = f"{rootdir}lroc_nac_{icell}.shp"
    # print(cell.iloc[icell].values[0])
    with fiona.open(filename, 'w', 'ESRI Shapefile', schema, crs=crs_stereo) as c:
        ## If there are multiple geometries, put the "for" loop here
        for index, row in gpol_stereo_within.iterrows():
            print(row)
            c.write({
                'geometry': mapping(row.geometry),
                'properties': {'azi': int(row.sol_lon)},
                'crs': crs_stereo
            })
    print("- Lunar_SP track saved to shp")