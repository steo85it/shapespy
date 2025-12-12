import glob

import numpy as np
import pandas as pd
import geopandas as gpd
from matplotlib import pyplot as plt
from shapely.geometry import Polygon

pgda = False

crs_merc_lonlat = "+proj=lonlat +units=m +a=2440.e3 +b=2440.e3 +no_defs"
crs_stereo = '+proj=stere +lat_0=90 +lon_0=0 +lat_ts=90 +k=1 +x_0=0 +y_0=0 +units=km +a=2440.0e3 +b=2440.0e3 +no_defs'  # km, else for meters a*1000, b*1000


if pgda:
    infil_list = glob.glob("/att/nobackup/sberton2/MLA/data/MLA_1*/MLASCIRDR1*.TAB")
else:
    infil_list = glob.glob("/home/sberton2/Scaricati/MLASCIRDR/MLASCIRDR1303*.TAB")

df_list = []
for infil in infil_list:
    infil_tag = infil.split('/')[-1].split('.')[0].split('RDR')[-1]

    try:
        df = pd.read_csv(infil, sep=',', header=0)
        # print(df.columns)
        df.columns = [s.strip() for s in df.columns]
        try:
            df = df[["TOF_ns_ET","Longitude","Latitude"]]
        except: # sometimes column names change in the files...
            # df = df.rename(columns={"geoc_long":"Longitude","geoc_lat":"Latitude","longitude":"Longitude","latitude":"Latitude"})
            df = df.rename(columns={"Sat_long":"Longitude","Sat_lat":"Latitude"})   # check impact of pointing
            df = df[["TOF_ns_ET","Longitude","Latitude"]]
        df['orb'] = infil_tag
        df_list.append(df)
    except:
        print(f"Failed on {infil}")

df = pd.concat(df_list).reset_index(drop=True)
df = df.loc[(df.Latitude > 82.) & (df.Latitude < 84.)].reset_index(drop=True)
print(f"Initial number of orbits: {len(df.orb.unique())}")


gdf = gpd.GeoDataFrame(df,geometry=gpd.points_from_xy(x=df.Longitude, y=df.Latitude), crs=crs_merc_lonlat)
print(gdf.head())

if pgda:
    shp_tile = "/att/nobackup/sberton2/RING/tmp/mercury_NP_shp/NP82_9x9_shp/clip_13.shp"
else:
    shp_tile = "/home/sberton2/Scaricati/clip_13.shp"

tile_gpd = gpd.read_file(shp_tile) # LOLA_81S_SP_PSR_STEREOGRAPHIC_10KM2_20170227.shp')
tile_gpd.crs = crs_stereo
print(tile_gpd)

fig, ax = plt.subplots()
tile_gpd.plot(ax=ax)
gdf.to_crs(crs_stereo).plot(ax=ax, c='k')
ax.set_xlabel("x (km from NP)")
ax.set_ylabel("y (km from NP)")
plt.show()


merged = gpd.sjoin(gdf.to_crs(crs_stereo), tile_gpd, how='right', op='within')
print(merged.head())
print(merged.index_left.values)
selection = gdf.iloc[merged.index_left.values]
print(selection.head())

if not pgda:
    fig, ax = plt.subplots()
    tile_gpd.plot(ax=ax)
    gdf.to_crs(crs_stereo).plot(ax=ax, c='k')
    selection.to_crs(crs_stereo).plot(ax=ax, c='r')
    ax.set_xlabel("x (km from NP)")
    ax.set_ylabel("y (km from NP)")
    plt.show()

print(f"Selected number of orbits: {len(selection.orb.unique())}")
print(selection.orb.unique())
print(selection.groupby(['orb']).size().reset_index().values) #.unstack(fill_value=0))
np.savetxt("sel_orbs_t13_y.txt",selection.orb.unique(), fmt='%s')
np.savetxt("sel_norbs_t13_y.txt",selection.groupby(['orb']).size().reset_index().values, fmt='%s %s')
