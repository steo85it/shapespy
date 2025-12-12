import matplotlib.pyplot as plt
from scipy import io as sio
import numpy as np
import pandas as pd
from shapely.geometry import Polygon, Point
import geopandas as gpd
crs_stereo = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=km +a=1737.4e3 +b=1737.4e3 +no_defs'  # km, else for meters a*1000, b*1000

matfiles = ["/home/sberton2/Scaricati/reqres_45deg.mat","/home/sberton2/Scaricati/reqres_90deg.mat"]

for matfile in matfiles:
    matin = sio.loadmat(matfile)
    print(matin)
    print(matin.keys())

    # for key in ['__header__', '__version__', '__globals__', 'fov', 'gsd']:
    #     matin.pop(key, None)
    # print(matin)

    # strip_box = np.array(list(zip(matin['xsg'][0], matin['ysg'][0]
    #                               , matin['long_'][0], matin['latg_'][0])))

    strip_box = np.array(list(zip(matin['xsg'][0], matin['ysg'][0],range(len(matin['xsg'][0])),range(len(matin['xsg'][0])))))
    print(strip_box)
    plt.scatter(*zip(*strip_box))
    plt.show()



exit()

print(strip_box)

# strip_box = [(-1485.27, 721.91), (150.37, 55.81), (168.88, 118.72), (-1422.36, 773.71)]
strip_poly = Polygon(strip_box[:4,:])
print(strip_poly)

from geopandas import GeoSeries
polygon_geom = Polygon(zip(matin['xsg'][0], matin['ysg'][0]))
# print(polygon_geom)
# exit()
s = gpd.GeoDataFrame(index=[0], crs=crs_stereo, geometry=[polygon_geom])
# s.crs = crs_stereo
print(s)
s.plot()
plt.show()
exit()
df = s.dissolve()

# Declare the result as a new a GeoDataFrame
df = gpd.GeoDataFrame(df, geometry = 'geometry')
print(df)
df.plot()
plt.show()
exit()

strip_box = gpd.GeoDataFrame([strip_poly], columns=['geometry'])
strip_box.crs = crs_stereo

strip_box.plot()
plt.show()