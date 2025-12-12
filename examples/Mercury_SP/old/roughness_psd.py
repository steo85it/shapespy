import numpy as np
import rioxarray as rxr
import xrft
from dask.diagnostics import ProgressBar
from matplotlib import pyplot as plt
from matplotlib import colors

if __name__ == '__main__':

    # raster1_path = "/home/sberton2/Lavoro/projects/mercury_SP/paper/sfs_75_90_2440_250mpp_roughness.tif"
    raster1_path = "/home/sberton2/Lavoro/projects/mercury_SP/paper/resolution/sfs_crop_test_250.tif"
    # raster2_path = "/home/sberton2/Lavoro/projects/mercury_SP/paper/resolution/sfs_crop_test_250.tif"
    raster2_path = "/home/sberton2/Lavoro/projects/mercury_SP/paper/resolution/usgs_crop_test_665.tif"
    # raster1_path = "/home/sberton2/Scaricati/test_sfs_250mpp.tif"
    # raster2_path = "/home/sberton2/Scaricati/test_usgs_100mpp.tif"

    raster1_ds = rxr.open_rasterio(raster1_path, masked=True)
    raster2_ds = rxr.open_rasterio(raster2_path, masked=True)
    # print(raster1_ds)
    # print(raster2_ds)
    # raster2_ds.plot()
    # plt.show()
    # exit()
    print("- datasets loaded")

    for ds in [raster1_ds,raster2_ds]:
        ds.coords['x'] = ds.coords['x'].values / 1.e3
        ds.coords['y'] = ds.coords['y'].values / 1.e3
        ds.data /= 1.e3

    print(raster2_ds)
    print(raster2_ds.data)
    exit()
    # raster2_ds.data *= 2
    # print(raster2_ds.data)

    # xrft stuff
    with ProgressBar():
        ps1 = xrft.isotropic_power_spectrum(raster1_ds,
                                    dim=['x', 'y'], detrend='linear', window=True).compute()
        ps2 = xrft.isotropic_power_spectrum(raster2_ds,
                                    dim=['x', 'y'], detrend='linear', window=True).compute()

    # print(ps1)
    # print(ps1.interp({"freq_r":1/1000}))
    # print(ps1.interp({"freq_r":1/2000}))
    # print(ps2.interp({"freq_r":1/1000}))
    # print(ps2.interp({"freq_r":1/2000}))
    # exit()

    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(20,6))
    fig.set_tight_layout(True)
    # raster1_ds.plot(ax=axes[0], cmap='viridis') #, robust=True) #, vmin=0)
    # raster2_ds.plot(ax=axes[1], cmap='viridis') #, robust=True) #, vmin=0)
    axes[0].set_title('SfS')
    axes[0].set_xlabel(r'x from SP, km')
    axes[0].set_ylabel(r'y from SP, km')

    axes[1].set_title('USGS')
    axes[1].set_xlabel(r'x from SP, km')
    axes[1].set_ylabel(r'y from SP, km')

    axes[2].plot(1./ps1.freq_r, ps1[0], label="SfS")
    axes[2].plot(1./ps2.freq_r, ps2[0], label='USGS')
    # axes[2].plot(ps1.freq_r, ps1[0], label="sfs")
    # axes[2].plot(ps2.freq_r, ps2[0], label='usgs')
    axes[2].legend() #loc="upper right")
    axes[2].grid(which='both')
    # axes[2].set_xlim([1, 5])
    # cbar.set_label(r'[m$^2$ s$^{-2}$]')
    axes[2].set_xscale('log')
    axes[2].set_yscale('log')
    axes[2].set_xlabel(r'baseline [km]')
    # axes[2].set_xlabel(r'frequency [1/m?]')
    axes[2].set_ylabel(r'elevation (z) psd [km^2]')
    axes[2].set_title('')
    # axes[3].set_xlabel(r'k$_r$ [cpkm]')
    # axes[3].set_ylabel(r'[m$^3$ s$^{-2}$]')

    # plt.savefig("/home/sberton2/Lavoro/projects/mercury_SP/paper/dem_fft_iso_100mpp.png")
    # plt.savefig("/home/sberton2/Lavoro/projects/mercury_SP/paper/dem_fft_iso_100mpp.svg")
    plt.savefig("/home/sberton2/Lavoro/projects/mercury_SP/paper/resolution/psd_crop_test_km.png")
    plt.savefig("/home/sberton2/Lavoro/projects/mercury_SP/paper/resolution/psd_crop_test_km.pdf")
    # plt.savefig("/home/sberton2/Scaricati/test_psd_dem.png")
    plt.show()


    # exit()
    #
    #
    # with ProgressBar():
    #     ps1_2d = xrft.power_spectrum(raster1_ds,
    #                                 dim=['x', 'y'], detrend='linear', window=True).compute()
    #     ps2_2d = xrft.power_spectrum(raster2_ds,
    #                                 dim=['x', 'y'], detrend='linear', window=True).compute()
    #
    # plt.clf()
    # fig, axes = plt.subplots(nrows=1, ncols=5, figsize=(25,4))
    # fig.set_tight_layout(True)
    # raster1_ds.plot(ax=axes[0], vmin=0, vmax=180, cmap='viridis') # robust=True)
    # axes[0].set_title('sfs')
    # axes[0].set_xlabel(r'x from SP, m')
    # axes[0].set_ylabel(r'y from SP, m')
    #
    # im = axes[1].pcolormesh(ps1_2d.freq_x, ps1_2d.freq_y, ps1_2d[0],
    #                        norm=colors.LogNorm())
    # cbar = fig.colorbar(im, ax=axes[1])
    # cbar.set_label(r'roughness psd')
    # axes[1].set_xlabel(r'freq [1/m?]')
    # axes[1].set_ylabel(r'freq [1/m?]')
    # axes[1].set_title('sfs fft-2d')
    #
    # raster2_ds.plot(ax=axes[2], vmin=0, vmax=180, cmap='viridis') # robust=True)
    # axes[2].set_title('usgs')
    # axes[2].set_xlabel(r'x from SP, m')
    # axes[2].set_ylabel(r'y from SP, m')
    #
    # im = axes[3].pcolormesh(ps2_2d.freq_x, ps2_2d.freq_y, ps2_2d[0],
    #                        norm=colors.LogNorm())
    # cbar = fig.colorbar(im, ax=axes[3])
    # cbar.set_label(r'roughness psd')
    # axes[3].set_xlabel(r'freq [1/m?]')
    # axes[3].set_ylabel(r'freq [1/m?]')
    # axes[3].set_title('usgs fft-2d')
    #
    # im = axes[4].pcolormesh(ps2_2d.freq_x, ps2_2d.freq_y, ps1_2d[0]-ps2_2d[0],
    #                        norm=colors.LogNorm())
    # cbar = fig.colorbar(im, ax=axes[4])
    # cbar.set_label(r'roughness diffs psd')
    # axes[4].set_xlabel(r'freq [1/m?]')
    # axes[4].set_ylabel(r'freq [1/m?]')
    # axes[4].set_title('fft-2d (sfs-usgs)')
    #
    # plt.savefig("/home/sberton2/Lavoro/projects/mercury_SP/paper/resolution/psd_crop_1_rough.tif")
    # plt.show()
