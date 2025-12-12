import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import xarray as xr
from pyproj import Transformer
from scipy import sparse as sp
from scipy.sparse.linalg import lsqr
from tqdm import tqdm

from examples.SYLSFS.sfs_tools import deriv_matrix
from sfs.preprocessing import pds3_to_df
from render.spice_util import get_sunvec
from rasterio._io import Resampling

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

root = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/SYLSFS/"
auxdir = f"{root}aux/"
outdir = f"{root}out/"
os.makedirs(outdir, exist_ok=True)

prioridem = f"{auxdir}ldem_orig.tif" #SLDEM15_cut.tif"
orthoimgs_path = f"{auxdir}prj/M*E_map.tif"
cumindex_path = "/explore/nobackup/projects/pgda/LRO/data/LROC/CUMINDEX"

# load a priori dem M0 and clip to region
dem_ds_st = xr.load_dataset(prioridem)
dem_ds_st = dem_ds_st.rio.clip_box(minx=-423500, miny=-1089800,
                                   maxx=-422000, maxy=-1088300)

demvar = [x for x in dem_ds_st.data_vars][0]
dem_ds_st = dem_ds_st.rename_vars({demvar: 'M'})

M0 = dem_ds_st.M.values[0]
nrows, ncols = M0.shape
assert nrows == ncols

# cut DEM to square if not squared
# if nrows != ncols:
#     M0 = M0[:min(nrows, ncols), :min(nrows, ncols)]
#     nrows, ncols = M0.shape

# get brightness of each image at (x,y), (nimg,nx*ny)? (nimg,nx,ny)? --> pixel intensity
if use_nacs:
    orthoimgs = glob.glob(orthoimgs_path)[:]
    orthoimgs = {x.split('/')[-1].split('_')[0]: x for x in orthoimgs}

    try:
        print(f"- Reading LROC NAC index...")
        cumindex = pd.read_pickle(f"{auxdir}CUMINDEX_LROC.pkl")
    except:
        print(f"- Importing {cumindex_path}...")
        pds3_to_df(cumindex_path, '', save_to=f"{auxdir}CUMINDEX_LROC.pkl")
        cumindex = pd.read_pickle(f"{auxdir}CUMINDEX_LROC.pkl")

    cumindex = cumindex[['PRODUCT_ID', 'START_TIME', 'STOP_TIME']]
    cumindex['PRODUCT_ID'] = cumindex.PRODUCT_ID.str.strip()
    img_epo = cumindex.loc[cumindex.PRODUCT_ID.isin([x for x in orthoimgs.keys()])]
    img_epo.index = img_epo.PRODUCT_ID
else: # use simulated images (not a bad idea)
    orthoimgs = glob.glob(f"{auxdir}illcosiSun*.tif")[:]
    orthoimgs = {x.split('/')[-1].split('.tif')[0]: x for x in orthoimgs}
    img_epo = pd.DataFrame([[x.split('/')[-1].split('.tif')[0], x.split('_')[-1].split('.tif')[0]]
                            for x in orthoimgs], columns=['PRODUCT_ID', 'START_TIME'])
    img_epo.set_index('PRODUCT_ID', inplace=True)
    img_epo['START_TIME'] = pd.to_datetime(img_epo['START_TIME'], format="%y%m%d%H%M%S", errors='raise')
    img_epo['START_TIME'] = img_epo['START_TIME'].dt.strftime('%m/%d/%Y %H:%M:%S')
    print(img_epo)

print(orthoimgs)

# stack brightness values from images
dr_list = []
for img, path in orthoimgs.items():
    nac_ds = xr.load_dataset(path)
    if debug and False:
        nac_ds.band_data.plot.hist()
        plt.show()
        nac_ds.band_data.plot(robust=True)
        plt.show()
    d = nac_ds.rio.reproject_match(dem_ds_st,
                                   resampling=Resampling.cubic_spline).band_data.values[0]
    d = d[:nrows, :ncols]
    # remove weird pixels
    d = np.nan_to_num(d)
    d[np.where(d < 0)] = 0.

    dr = d.ravel()
    # dr /= exposures[img] # normalize?
    dr_list.append(dr)

# stack and rearrange
dr = np.hstack(dr_list)

# albedo at (x,y), (1,nx*ny)? (1,nx,ny)?
a = np.ones((nrows, ncols)).ravel()

# covariance matrix, (nimg,nx*ny)? (nimg,nx,ny)?,
# sigma brightness of images at (x,y) location --> can put all 1s for a start?
# C = identity(nrows*ncols)

# gradient of a priori DEM (from Harker & O'Leary, J Math Imaging, 2015)
G = deriv_matrix(nrows)

# iterate DEM resolution
for it in tqdm(range(1)):

    # reinitialise a priori
    M0 = dem_ds_st.M.values[0]

    # compute Sun position w.r.t. terrain
    spS_list = []
    for img, path in tqdm(orthoimgs.items(), desc='compute Sun vectors'): # for each image, get Sun vector to pixels

        # Sun to (x,y) terrain, k-th row relates to k-th image, (nimg,nx*ny)? (nimg,nx,ny)?
        utc0 = img_epo.loc[img].START_TIME # '2021 JUL 15 00:00:00.00'
        # get Sun vector in Moon-fixed frame
        sun_vecs = get_sunvec(utc0=utc0, et_linspace=np.array([0]),
                              target="SUN", observer='MOON', frame='IAU_MOON',
                              path_to_furnsh='/explore/nobackup/projects/pgda/LRO/data/furnsh/furnsh.LRO.def.spkonly.LOLA')[:]

        # reproject apriori DEM
        trans = Transformer.from_proj(crs_stereo_meters, crs_moon_cart)
        df = dem_ds_st.to_dataframe()[['M']]
        df = df.reset_index().drop('band', axis=1)
        df.columns = ['xx', 'yy', 'zz']
        dem_cart = np.vstack(trans.transform(xx=df.loc[:, 'xx'], yy=df.loc[:, 'yy'],
                                             zz=df.loc[:, 'zz'], radians=False)).T
        # dem_cart *= 1.e-3 #km'
        S = sun_vecs - dem_cart
        S = S/np.linalg.norm(S, axis=1)[:, np.newaxis]

        # get sparse version of S (with one Sun direction@given pixel per row, columns are xyz for each pixel)
        # Sx_0 Sy_0 0    0    ... 0
        # 0    0    Sx_1 Sy_1 ... 0
        # ...
        row = np.indices(S.shape)[0].ravel()
        col = (3*np.indices(S.shape)[0] + np.indices(S.shape)[1]).ravel()
        data = S.ravel()
        # plt.hist(data[np.where(data != 0.)], density=True, cumulative=True)
        # plt.show()
        spS = sp.bsr_array((data, (row, col)), shape=(S.shape[0], 3*S.shape[0])) #.toarray()

        # print(img, utc0, dr.shape, spS.shape)
        spS_list.append(spS)

    # stack and rearrange light source directions
    spS = sp.vstack(spS_list)

    # # compute terrain gradient from brightness (use lsqr solution)
    # SCS = S.T * Cinv * S
    # n = S.T*Cinv*d / (a*SCS) # terrain gradient, (nx,ny)?
    ntilde = lsqr(spS, dr, show=True, atol=0., btol=0., conlim=0.)[0]
    # print(ntilde.shape)

    # plot gradient
    if debug and False:
        ntilde_x = ntilde.reshape(-1, 3)[:, 0]
        ntilde_y = ntilde.reshape(-1, 3)[:, 1]
        ntilde_z = ntilde.reshape(-1, 3)[:, 2]

        dem_ds_st['grad_x'] = (('band', 'y', 'x'), [ntilde_x.reshape(nrows, ncols)])
        dem_ds_st['grad_y'] = (('band', 'y', 'x'), [ntilde_y.reshape(nrows, ncols)])
        dem_ds_st['grad_z'] = (('band', 'y', 'x'), [ntilde_z.reshape(nrows, ncols)])

        fig, axes = plt.subplots(1, 4)
        dem_ds_st.band_data.plot(ax=axes[0])
        dem_ds_st.grad_x.plot(ax=axes[1])
        dem_ds_st.grad_y.plot(ax=axes[2])
        dem_ds_st.grad_z.plot(ax=axes[3])

        plt.show()

    #
    # # normalize n and compute terrain gradient (from image)
    # N = -1.*n/n[:,-1]
    ntilde = ntilde.reshape(-1, 3)
    N = 1. * ntilde/ntilde[:, -1][:, np.newaxis]
    X = N[:, 0]
    Y = N[:, 1]

    X = X.reshape(nrows, ncols)
    Y = Y.reshape(nrows, ncols)

    X = np.nan_to_num(X)
    Y = np.nan_to_num(Y)

    # smooth gradients (?)
    # from scipy import ndimage
    # X = ndimage.median_filter(X, size=3)
    # Y = ndimage.median_filter(Y, size=3)

    # print(G.shape, M0.shape)

    # DEM gradients
    # X0 = G * M0
    # Y0 = M0 * G
    X0 = np.matmul(G, M0)
    Y0 = np.matmul(M0, G.T)

    #  Gradient residuals
    DX = X - X0
    DY = Y - Y0

    # plot gradients to check for artifacts or weird values
    if debug:
        clim = (np.min(X0), np.max(X0))
        # clim = (max(np.min(Y0), np.min(Y0))

        dem_ds_st['d'] = (('band', 'y', 'x'), [d])
        dem_ds_st['X0'] = (('band', 'y', 'x'), [X0])
        dem_ds_st['Y0'] = (('band', 'y', 'x'), [Y0])
        dem_ds_st['X'] = (('band', 'y', 'x'), [X])
        dem_ds_st['Y'] = (('band', 'y', 'x'), [Y])

        dem_ds_st.X0.rio.to_raster(f"{outdir}X0_{it}.tif")
        dem_ds_st.Y0.rio.to_raster(f"{outdir}Y0_{it}.tif")
        dem_ds_st.X.rio.to_raster(f"{outdir}X_{it}.tif")
        dem_ds_st.Y.rio.to_raster(f"{outdir}Y_{it}.tif")
        (dem_ds_st.X-dem_ds_st.X0).rio.to_raster(f"{outdir}DX_{it}.tif")
        (dem_ds_st.Y-dem_ds_st.Y0).rio.to_raster(f"{outdir}DY_{it}.tif")

        fig, axes = plt.subplots(2, 3, sharey=True, sharex=True)

        dem_ds_st.M.plot(robust=True, ax=axes[0, 0])
        dem_ds_st.X0.plot(robust=True, ax=axes[0, 1], cmap="Greys")
        dem_ds_st.Y0.plot(robust=True, ax=axes[0, 2], cmap="Greys")
        dem_ds_st.d.plot(robust=True, ax=axes[1, 0])
        dem_ds_st.X.plot(robust=True, ax=axes[1, 1], cmap="Greys")
        dem_ds_st.Y.plot(robust=True, ax=axes[1, 2], cmap="Greys")
        axes[0, 0].set_title('prior DEM')
        axes[0, 1].set_title('X0-grad')
        axes[0, 2].set_title('Y0-grad')
        axes[1, 0].set_title(f'{img}')
        axes[1, 1].set_title('X-grad')
        axes[1, 2].set_title('Y-grad')
        # plt.tight_layout()

        plt.savefig(f"{outdir}gradients_{it}.png")
        plt.close()
        # plt.show()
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

    dem_ds_st['M0'] = (('band', 'y', 'x'), [M0])
    dem_ds_st['DM'] = (('band', 'y', 'x'), [DM])
    dem_ds_st['M'] = (('band', 'y', 'x'), [M])

    dem_ds_st.DM.rio.to_raster(f"{outdir}delta_dem_{it}.tif")
    dem_ds_st.M.rio.to_raster(f"{outdir}new_dem_{it}.tif")

    if debug:

        fig, axes = plt.subplots(1, 3, sharey=True)
        # dem_ds_st.band_data.plot(ax=axes[0], robust=True)
        dem_ds_st.M0.plot(ax=axes[0], robust=True)
        dem_ds_st.DM.plot(ax=axes[1], robust=True)
        dem_ds_st.M.plot(ax=axes[2], robust=True)
        axes[0].set_title('prior DEM')
        axes[1].set_title('correction')
        axes[2].set_title('final DEM')
        # plt.tight_layout()
        outpng = f"{outdir}dem_solution_{it}.png"
        plt.savefig(outpng)
        plt.close()
        print(f'- Results saved to {outpng}')

        # plot hillshaded updated DEM
        from xrspatial import hillshade
        illuminated = hillshade(dem_ds_st.M.isel({'band': 0}),
                                azimuth=300,
                                angle_altitude=20)

        illuminated.plot(cmap='Greys')  # , robust=True)
        plt.title("Hillshade")

        outpng = f"{outdir}dem_hillshade_{it}.png"
        plt.savefig(outpng)
        plt.close()
        print(f'- Hillshade saved to {outpng}')