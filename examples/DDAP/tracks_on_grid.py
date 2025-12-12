import glob

import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from shapely.geometry import Polygon
import colorcet as cc

from utils.geopandas_utils import to_square
from utils.gridding import new_grid

crs_merc_lonlat = "+proj=lonlat +units=m +a=2440.e3 +b=2440.e3 +no_defs"
crs_stereo = '+proj=stere +lat_0=90 +lon_0=0 +lat_ts=90 +k=1 +x_0=0 +y_0=0 +units=km +a=2440.0e3 +b=2440.0e3 +no_defs'  # km, else for meters a*1000, b*1000


polar_ = pd.DataFrame(np.arange(0, 360, 1), columns=['longitude'])
polar_['latitude'] = 60
polar_ = gpd.GeoDataFrame([Polygon(polar_.values)], columns=['geometry'])
polar_.crs = crs_merc_lonlat
polar_ = polar_.to_crs(crs_stereo)

# get smallest square around selected polar circle (we want a square final map in stereo proj)
polar_['geometry'] = polar_['geometry'].map(to_square)

# get grid (n_cells --> (n_cells,n_cells))
grid_cells = new_grid(n_cells_per_side=24, bounds=polar_.total_bounds)
cell = gpd.GeoDataFrame(grid_cells, columns=['geometry'],
                        crs=crs_stereo)

# plot annotated cells over region
fig, ax1 = plt.subplots()

cell_plt = cell.copy()
cell_plt.reset_index().plot(column='index', cmap='viridis', edgecolor="grey", ax=ax1)
cell_plt['coords'] = cell_plt['geometry'].apply(lambda x: x.representative_point().coords[:])
cell_plt['coords'] = [coords[0] for coords in cell_plt['coords']]
for idx, row in cell_plt.reset_index().iterrows():
    plt.annotate(xy=row['coords'],  # s=row['index'],
                 horizontalalignment='center', text=f"{idx}")
plt.xlabel("x distance from NP, km")
plt.ylabel("y distance from NP, km")

for idx, polcir in enumerate([60., 70., 82., 84.]):
    polar_ = pd.DataFrame(np.arange(0, 360, 1), columns=['longitude'])
    polar_['latitude'] = polcir
    polar_ = gpd.GeoDataFrame([Polygon(polar_.values)], columns=['geometry'])
    polar_.crs = crs_merc_lonlat
    polar_ = polar_.to_crs(crs_stereo)
    polar_.plot(ax=ax1, color=['red', 'blue', 'red', 'blue'][idx], alpha=0.5)

# mla_tracks = []
mla_files = glob.glob("/home/sberton2/Lavoro/projects/NP/gtracks/MLASCIRDR1304*.TAB")[:]

for idx, f in enumerate(mla_files):
    df = pd.read_csv(f)
    df.columns = [s.strip() for s in df.columns]
    df.rename(columns = {'Sat_long':'longitude', 'Sat_lat':'latitude'}, inplace = True)
    mla_track_ = gpd.GeoDataFrame(geometry=gpd.points_from_xy(x=df.longitude, y=df.latitude))
    mla_track_.crs = crs_merc_lonlat
    mla_track_ = mla_track_.to_crs(crs_stereo)
    mla_track_.plot(ax=ax1, color=cc.rainbow4[idx*30],
                    markersize=0.1, label=f'{mla_files[idx].split("/")[-1]}')

plt.legend()
# plt.savefig(f"{rootdir}tst.png")  # plot grid with latitude rings
plt.show()
exit()