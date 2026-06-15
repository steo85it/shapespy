import rioxarray as rxr
import xarray as xr
import numpy as np
from matplotlib import pyplot as plt
import pygmt

hemi = 'S'

def plot(filein=None, fileout=None, dataset=None):

    pygmt.makecpt(cmap="vik", series=[-2, 2]) # [-5, 3])
    # pygmt.makecpt(cmap="gray", series=[0, 255])

    # if not dataset:
    #     dataset = rxr.open_rasterio(filein)

    fig = pygmt.Figure()

    fig.grdimage(
        grid=dataset.isel(band=0),
        shading=False,
        # cmap=True,
        transparency=0
    )

    if hemi == 'N':
        fig.basemap(projection="s0/90/2.95i/81", region="0/360/81/90", frame="f10a60g90")  # f10a60g90/g5::SWEN")
    else:
        fig.basemap(projection="s0/-90/2.95i/-75", region=[-180, 180, -90, -75], frame=["WSNE", "xf10a60g90", "yf10a10g10"])
    fig.colorbar(frame=["af","y+lkm"])
    # fig.colorbar(frame=["af","y+ldeg"])

    # fig.show()
    fig.savefig(fileout)
    print(f"- {filein} plot saved to {fileout}.")

if __name__ == '__main__':

    raster1_path = "/home/sberton2/Lavoro/projects/SP75/out/sfs_75_90_2440_250mpp.tif"
    raster2_path = "/home/sberton2/Lavoro/projects/SP75/out/usgs_75_90_2440_250mpp.tif"
    # raster1_path = "/home/sberton2/Lavoro/projects/mercury_SP/paper/sfs_75_90_2449_250mpp_hill.tif"
    # raster2_path = "/home/sberton2/Lavoro/projects/mercury_SP/paper/usgs_75_90_2449_250mpp_hill.tif"

    raster1_ds = rxr.open_rasterio(raster1_path, masked=True)
    raster2_ds = rxr.open_rasterio(raster2_path, masked=True)
    raster1_ds.values = raster1_ds.values/1e3
    raster2_ds.values = raster2_ds.values/1e3
    print("- datasets loaded")

    # print(raster1_ds)
    # print(raster2_ds)

    raster2_ds = raster2_ds.rio.reproject_match(raster1_ds)
    raster3_ds = raster1_ds - raster2_ds

    pygmt_plot = f'/home/sberton2/Lavoro/projects/mercury_SP/paper/sfs_usgs_75_90_2440_250mpp_diff.pdf'
    # plot(dataset=raster3_ds, fileout=pygmt_plot)

    pygmt_plot = f'/home/sberton2/Lavoro/projects/mercury_SP/paper/usgs_75_90_2440_250mpp_hill.pdf'
    # plot(dataset=raster2_ds, fileout=pygmt_plot)

    hist_plot = f'/home/sberton2/Lavoro/projects/mercury_SP/paper/sfs-usgs_75_90_2440_250mpp_hist.pdf'
    fig, ax = plt.subplots(1,1, ) #, aspect=1, size=5)
    xr.plot.hist(raster1_ds, bins=30, label='sfs', density=True, # aspect=1, size=5,
                 histtype='stepfilled', log=True, color='r', ax=ax, alpha=0.5)
    xr.plot.hist(raster2_ds, bins=30, label='usgs', density=True, # aspect=1, size=5,
                 histtype='stepfilled', log=True, color='b', ax=ax, alpha=0.5)
    xr.plot.hist(raster3_ds, bins=30, label='sfs-usgs', density=True, # aspect=1, size=5,
                 histtype='step', log=True, color='k', ax=ax)
    # xr.plot.hist(raster2_ds, bins=20, label='usgs') #, aspect=1, size=5)
    # plt.xlim([-5,3])
    ax.set(aspect=1.6) # , xlim=[0, 10], ylim=[0, 20])
    plt.grid()
    plt.title('')
    plt.ylabel('Normalized frequency')
    plt.xlabel('Elevation (differences), km')
    plt.legend()
    plt.savefig(hist_plot)
    exit()