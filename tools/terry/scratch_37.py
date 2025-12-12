import glob
import os

import numpy as np
import xarray as xr
import rioxarray
import zarr
from scipy.io import savemat as sio_savemat

# Contents of sfs_mat -
# -------------------
#
# M0            = 2-D matrix of a priori DEM heights (meters) at target pixel scale, dpix0
# dpix0         = Scalar, target pixel scale in meters
# M0x           = 1-D vector of equally spaced DEM x values (meters)
# M0y           = 1-D vector of equally spaced DEM y values (meters)
# M0xgr         = 2-D matrix of x values made using Matlab’s meshgrid: [M0xgr,M0ygr]=meshgrid(M0x,M0y);
# M0ygr         = 2-D matrix of y values made using Matlab’s meshgrid
# nrows         = Scalar, number of rows in the DEM and images (= number of elements in M0y)
# ncols         = Scalar, number of columns in the DEM and images (= number of elements in M0x)
# nimg          = Scalar, number of images
# nDemPix       = Scalar, number of pixels in DEM and each image (ncols*nrows)
# dr3           = 3-D matrix of all 2-D images stacked in the 3rd dimension (nrows x ncols x nimg)
# dr3err        = 3-D matrix of all 2-D image brightness uncertainties stacked in the 3rd dimension (nrows x ncols x nimg)
# albedo0       = a priori estimate of albedo 0-1 (nrow x ncol)
# albedo0err    = a priori albedo uncertainty (nrow x ncol)
# oazim3        = 3-D matrix of observer azimuth (degrees) forall iimages stacked in the same order as dr3 (nrow x ncol x nimg)
# oalt3         = 3-D matrix of observer altitude (degrees) forall iimages stacked in the same order as dr3 (nrow x ncol x nimg)
# salt3         = 3-D matrix of solar altitude (degrees) for all images stacked in the same order as dr3 (nrows x ncols x nimg)
# sazim3        = 3-D matrix of solar azimuth (degrees) for all images stacked in the same order as dr3 (nrows x ncols x nimg)
# M0err         = 2-D matrix of a priori DEM height uncertainty (meters)
# scov          = 3-D matrix of a priori DEM surface normal angular covariance (nrows x ncols x 3). Third dimension is declination variance,
#                 azimuthal variance, and declination-azimuthal covariance, respectively.
# aapriori      = 2 x ngrd array corresponding to a priori surface normal colatitude and azimuth.

tileid = 1
tdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/LDAP/shadowcam25/site_{tileid}"
iteration_dir = os.path.join(tdir, "lima_ba_1", "iteration_0")
zarr_store_path = os.path.join(iteration_dir, "brightness_stack_group.zarr")
alb = os.path.join(zarr_store_path, "albedo_array")
dr3 = os.path.join(zarr_store_path, "brightness_stack")
sazim3 = os.path.join(zarr_store_path, "sazim3")
salt3 = os.path.join(zarr_store_path, "salt3")

mat = {}

prioridem_path = os.path.join(tdir, f"ldem_0.tif")
# crop LDEM and images to box
dem = xr.open_dataarray(prioridem_path, mask_and_scale=False).squeeze()

mat["M0"] = dem.data
mat["dpix0"] = dem.rio.resolution()[0]
mat["M0x"] = dem.coords['x']
mat["M0y"] = dem.coords['y']

[mat["M0xgr"],mat["M0ygr"]]=np.meshgrid(mat["M0x"],mat["M0y"])
mat["nrows"] = len(mat["M0y"])
mat["ncols"] = len(mat["M0x"])

imgs = glob.glob(os.path.join(tdir, 'prj', 'test_5mpp', f'*_map.tif'))
mat["nimg"] = len(imgs)
mat["nDemPix"] = mat["nrows"] * mat["ncols"]

dr3 = zarr.open(dr3, mode='r')
dr3 = dr3[:]
mat["dr3"] = dr3.transpose(1,2,0)
mat["dr3err"] = np.tile(0., mat["dr3"].shape)

albedo0 = zarr.open(alb, mode='r')
mat["albedo0"] = albedo0
mat["albedo0err"] = np.tile(0., mat["albedo0"].shape)

salt3 = zarr.open(salt3, mode='r')
salt3 = salt3[:]
mat["salt3"] = salt3.transpose(1,2,0)
mat["salt3err"] = np.tile(0., mat["salt3"].shape)

sazim3 = zarr.open(sazim3, mode='r')
sazim3 = sazim3[:]
mat["sazim3"] = sazim3.transpose(1,2,0)
mat["sazim3err"] = np.tile(0., mat["sazim3"].shape)

mat["oazim3"] = np.tile(0., mat["salt3"].shape)
mat["oazim3err"] = np.tile(0., mat["salt3"].shape)
mat["oalt3"] = np.tile(0., mat["salt3"].shape)
mat["oalt3err"] = np.tile(0., mat["salt3"].shape)

mat["M0err"] = np.tile(10, mat["M0"].shape)

mat["scov"] = np.tile(1, (mat["M0"].shape[0], mat["M0"].shape[1], 3))

print(mat)
sio_savemat(os.path.join(tdir, "shd_site1.mat"), mat)
