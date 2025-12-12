import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import xarray as xr
from tools.normals import compute_cartesian_normals
from tools.general_util import reassign_normals_with_coords
from rasterio._io import Resampling

def deriv_matrix(nrows):
    a = np.diag(np.repeat(1, nrows-1), 1)
    b = np.diag(np.repeat(-1, nrows-1), -1)
    c = a+b
    c[0, :3] = [-3, 4, -1]
    c[-1, -3:] = [1, -4, +3]

    return c

def sylvester_to_elev():
    # implement Fernandes & Mosegaard, PSS, 2022 (doi:10.1016/j.pss.2022.105514)
    # Potential workflow:
    # 1- do at 5 or 10mpp a prelim model that just uses the original images; obtain DEM that may have soft-shadows issues
    # 2- do raytracing simulation of images (footprint+time) to get solar flux ratio actually seen (0 to 1)
    # 3- get corrected images (original image divided by that ratio, interpolated to full image res)
    # 4- use corrected images to get full-res DEM

    crs_moon_lonlat = "+proj=lonlat +units=m +a=1737.4e3 +b=1737.4e3 +no_defs"
    crs_moon_cart = "+proj=geocent +units=m +a=1737.4e3 +b=1737.4e3 +no_defs"
    crs_stereo = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=km +a=1737.4e3 +b=1737.4e3 +no_defs'  # km, else for meters a*1000, b*1000
    crs_stereo_meters = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=m +a=1737.4e3 +b=1737.4e3 +no_defs'  # km, else for meters a*1000, b*1000

    debug = True
    use_nacs = True
    # set regularisation (the larger the stronger)
    eps = 5.e-1
    it = 0.
    tileid = 9

    root = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/LDAP/craters25/"
    # sfs_dir = os.path.join(root, f"site_{tileid}","lima_ba_1","iteration_0_cos","test_cos","test_9")
    sfs_dir = os.path.join(root, f"site_{tileid}","sfs_asp")
    auxdir = f"{root}aux/"
    outdir = f"{root}out/"
    os.makedirs(outdir, exist_ok=True)
    # priori DEM
    # prioridem = os.path.join(root, f"site_{tileid}", f"ldem_{tileid}_clipped.tif")
    prioridem = os.path.join(root, f"site_8", f"ldem_8_clipped.tif")

    # sfs derived gradients
    Nx_sfs = xr.open_dataarray(os.path.join(sfs_dir, f'Nx.tif')).squeeze()
    Ny_sfs = xr.open_dataarray(os.path.join(sfs_dir, f'Ny.tif')).squeeze()
    Nz_sfs = xr.open_dataarray(os.path.join(sfs_dir, f'Nz.tif')).squeeze()
    X = 2 * Nx_sfs / Nz_sfs
    Y = 2 * Ny_sfs / Nz_sfs

    X = reassign_normals_with_coords(X, Nx_sfs, Nx_name='X0')
    Y = reassign_normals_with_coords(Y, Nx_sfs, Nx_name='Y0')

    # load a priori dem M0 and clip to region
    dem_ds_st = xr.open_dataarray(prioridem).squeeze()
    dem_ds_st = dem_ds_st.rio.reproject_match(Nx_sfs, resampling=Resampling.cubic_spline)
    print(dem_ds_st.rio.resolution())

    M0 = dem_ds_st.values
    nrows, ncols = M0.shape
    assert nrows == ncols

    # gradient of a priori DEM (from Harker & O'Leary, J Math Imaging, 2015)
    G = deriv_matrix(nrows)

    # DEM gradients
    # X0 = G * M0
    # Y0 = M0 * G
    X0 = np.matmul(G, M0)
    Y0 = - 1 * np.matmul(M0, G.T) # to account for -1 in y axis

    X0 = reassign_normals_with_coords(X0, dem_ds_st, Nx_name='X0')
    Y0 = reassign_normals_with_coords(Y0, dem_ds_st, Nx_name='Y0')

    #  Gradient residuals
    DX = X - X0
    DY = Y - Y0

    # remove NaNs
    DX = xr.where(np.isnan(DX), 0, DX)
    DY = xr.where(np.isnan(DY), 0, DY)

    # plot gradients to check for artifacts or weird values
    if debug:
        # print(np.nanmin(X0), np.nanmax(X0), np.nanmean(X0))
        # print(np.nanmin(Y0), np.nanmax(Y0), np.nanmean(Y0))
        # print(np.nanmin(X), np.nanmax(X), np.nanmean(X))
        # print(np.nanmin(Y), np.nanmax(Y), np.nanmean(Y))
        # print(np.min(DX), np.max(DX), np.mean(DX))
        # print(np.min(DY), np.max(DY), np.mean(DY))

        clim = (np.min(X0), np.max(X0))
        # clim = (max(np.min(Y0), np.min(Y0))

        # (dem_ds_st.X-dem_ds_st.X0).rio.to_raster(f"{outdir}DX_{it}.tif")
        # (dem_ds_st.Y-dem_ds_st.Y0).rio.to_raster(f"{outdir}DY_{it}.tif")

        fig, axes = plt.subplots(3, 3, sharey=True, sharex=True)

        dem_ds_st.plot(robust=True, ax=axes[0, 0])
        X0.plot(robust=True, ax=axes[0, 1], cmap="Greys")
        Y0.plot(robust=True, ax=axes[0, 2], cmap="Greys")
        # dem_ds_st.d.plot(robust=True, ax=axes[1, 0])
        X.plot(robust=True, ax=axes[1, 1], cmap="Greys")
        Y.plot(robust=True, ax=axes[1, 2], cmap="Greys")
        DX.plot(robust=True, ax=axes[2, 1], cmap="Greys")
        DY.plot(robust=True, ax=axes[2, 2], cmap="Greys")
        axes[0, 0].set_title('prior DEM')
        axes[0, 1].set_title('X0-grad')
        axes[0, 2].set_title('Y0-grad')
        # axes[1, 0].set_title(f'')
        axes[1, 1].set_title('X-grad')
        axes[1, 2].set_title('Y-grad')
        # plt.tight_layout()
        axes[2, 1].set_title('DX-grad')
        axes[2, 2].set_title('DY-grad')

        # plt.savefig(f"{outdir}gradients_{it}.png")
        # plt.close()
        plt.show()
        # exit()


    # fill and solve sylvester equation to get DM = M - M0 (M being the elevation map)
    I = np.identity(nrows)
    # I = identity(nrows*ncols)

    # A = G.T * G + eps**2 * I
    # B = G.T * G
    # C = G.T * X + Y * G
    B = np.einsum("ij, ik -> jk", G, G)
    A = B + eps**2 * I
    C = np.einsum("ij, ik -> jk", G, DX) + np.einsum("ji, ik -> jk", DY, G)

    DM = scipy.linalg.solve_sylvester(A, B, C)
    # print(np.shape(DM), np.nanmax(DM), np.nanmin(DM))
    print("corrections at iteration #", it, np.max(np.abs(DM)), np.mean(np.abs(DM)), np.median(np.abs(DM)), np.std(DM))

    # add correction DM to a priori dem to get updated dem
    M = M0 + DM

    M = reassign_normals_with_coords(M, Nx_sfs, Nx_name='M')
    DM = reassign_normals_with_coords(DM, Nx_sfs, Nx_name='DM')

    M.rio.to_raster(os.path.join(sfs_dir, "M.tif"))
    DM.rio.to_raster(os.path.join(sfs_dir, "DM.tif"))

    if debug:
        asp_dem_path = os.path.join(root, f"site_9", f"ldem_9_clipped.tif")
        asp_dem = xr.open_dataarray(asp_dem_path).squeeze()

        fig, axes = plt.subplots(2, 2, sharey=True)
        # dem_ds_st.band_data.plot(ax=axes[0], robust=True)
        dem_ds_st.plot(ax=axes[0][0], robust=True)
        (M-asp_dem).plot(ax=axes[0][1], robust=True)
        DM.plot(ax=axes[1][0], robust=True)
        M.plot(ax=axes[1][1], robust=True)
        axes[0][0].set_title('prior DEM')
        axes[0][1].set_title('DDEM vs ref')
        axes[1][0].set_title('correction')
        axes[1][1].set_title('final DEM')
        # plt.tight_layout()
        plt.show()
        # outpng = f"{outdir}dem_solution_{it}.png"
        # plt.savefig(outpng)
        # plt.close()
        # print(f'- Results saved to {outpng}')

        # plot hillshaded updated DEM
        from xrspatial import hillshade
        illuminated = hillshade(M,
                                azimuth=300,
                                angle_altitude=20)

        illuminated.plot(cmap='Greys')  # , robust=True)
        plt.title("Hillshade")
        plt.show()
        # outpng = f"{outdir}dem_hillshade_.png"
        # plt.savefig(outpng)
        # plt.close()
        # print(f'- Hillshade saved to {outpng}')

if __name__ == '__main__':

    sylvester_to_elev()