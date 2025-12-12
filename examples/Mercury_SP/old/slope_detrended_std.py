import sys

import matplotlib.pyplot as plt
import xarray as xr
import numpy as np
from tqdm import tqdm

model = 'usgs'

# wins = [3] # 3, 4, 5, 6, 9, 12, 15, 20]
wins = [int(arg) for arg in sys.argv[1:]]

def slope_detrended_std(xv,yv,zv):

    # x = da.coords['x'].values
    # y = da.coords['y'].values
    # xv, yv = np.meshgrid(x, y)
    # zv = da.data

    # get best fitting plane to xyz pc from xarray
    # https://scikit-spatial.readthedocs.io/en/stable/gallery/fitting/plot_plane.html
    # https://stackoverflow.com/questions/57367352/how-to-fit-a-plane-to-a-3d-dataset-in-python
    from skspatial.objects import Plane, Points
    from skspatial.plotting import plot_3d

    xyz = np.vstack([xv.ravel(), yv.ravel(), zv.ravel()]).T
    points = Points(xyz[~np.isnan(xyz).any(axis=1), :])
    plane = Plane.best_fit(points)
    # print(plane)

    residuals = np.array([plane.distance_point(point) for point in points])
    # print(np.max(residuals), np.min(residuals), np.std(residuals))

    return np.std(residuals)

# use the steps above as function to apply along moving window to xarray
# https://tutorial.xarray.dev/fundamentals/03.3_windowed.html

datafil = f"out/roughness/crop_large_{model}_50mpp.tif"
da = xr.open_dataset(datafil).band_data.isel(band=0)
ds = da.to_dataset(name='zv')
# print(ds)
x = da.coords['x'].values
y = da.coords['y'].values
xv, yv = np.meshgrid(x, y)
# print(xv.shape, yv.shape)
ds['xv'] = (('y', 'x'), xv)
ds['yv'] = (('y', 'x'), yv)
# print(ds)

ds.zv.plot()
plt.savefig(f'out/roughness/crop_large_dem_{model}.png')
plt.clf()
#plt.show()
# exit()


for winsize in wins:

    raster_out = f'out/roughness/crop_large_{model}_rough_{winsize}.tif'
    png_out = f'out/roughness/crop_large_{model}_rough_{winsize}.png'

    zwin = ds.zv.rolling({'x': winsize, 'y': winsize}, center=True).construct(
                                    x='xw', y='yw')
    xwin = ds.xv.rolling({'x': winsize, 'y': winsize}, center=True).construct(
                                    x='xw', y='yw')
    ywin = ds.yv.rolling({'x': winsize, 'y': winsize}, center=True).construct(
                                    x='xw', y='yw')

    # print(zwin)
    # print(xwin)
    print(zwin.shape, xwin.shape, ywin.shape)
    # exit()

    rough_list = []
    for idx in tqdm(range(zwin.shape[1])):
        for idy in range(zwin.shape[0]):
            r = slope_detrended_std(xv=xwin.isel(x=idx, y=idy).data, yv=ywin.isel(x=idx, y=idy).data,
                                              zv=zwin.isel(x=idx, y=idy).data)
            # print(idx, idy, r)
            rough_list.append(r)

    roughness = np.reshape(rough_list, (zwin.shape[1], zwin.shape[0]))
    ds['roughness'] = (('y','x'), roughness.T)

    # print average roughness
    print(f"mean/std/median for {winsize}: {ds['roughness'].mean()},"
          f"{ds['roughness'].std()}, {ds['roughness'].median()}")

    # save to geotiff
    ds.roughness.rio.to_raster(raster_out)

    # plot geotiff
    ds.roughness.plot()
    plt.savefig(png_out)
#    plt.show()
    plt.clf()
    print(f"Done winsize={winsize}!")
