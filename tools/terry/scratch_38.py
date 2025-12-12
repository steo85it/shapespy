import glob
import os

import numpy as np
import xarray as xr
import rioxarray
import zarr
from scipy.io import savemat as sio_savemat

# Contents of sfs_mat -
# -------------------
# ok, thanks. For reference, here is what the input MAT file ("nor_mat") contains in this CH3 case:
#
# M0                389x389
#
# M0err             389x389
#
# dpix0               1x1
#
# inum           151321x1
#
# napriori            3x151321
#
# ncols               1x1
#
# nimg                1x1
#
# nrows               1x1
#
# nsmooth             3x151321
#
# nsolution           3x151321
#
# vsolution           6x151321
#
# Better described in the code itself:
#
# % Contents of nor_mat -
#
# % -------------------
#
# % nimg      = Scalar, number of images
#
# % ncols     = Scalar, number of columns in the DEM and images (= number of elements in M0x)
#
# % nrows     = Scalar, number of rows in the DEM and images (= number of elements in M0y)
#
# % dpix0     = Scalar, target pixel scale in meters
#
# % inum      = Number of images per pixel.
#
# % nsmooth   = Same as nsolution, but after smoothing.
#
# % nsolution = 3 x ngrd array, where ngrd is number of grid points, in column-major form,
#
# %             where the first, second, and third rows are the updated x, y, and z,
#
# %             components, repectively, of the unit surface normals.
#
# % vsolution = 6 x ngrd array corresponding to nsolution, where the first, second, and
#
# %             third rows are the auto-covariances for x, y, and z, respectively, and
#
# %             the fourth, fifth, and sixth rows are the cross-covariance between xy,
#
# %             yz, and xz, respectively.
#
# % napriori  = 3 x ngrd array corresponding to nsolution with a priori surface normals.
#
# % M0        = 2-D matrix of a priori DEM heights (meters) at target pixel scale, dpix0
#
# % M0err     = 2-D matrix of a priori DEM height uncertainty (meters)
#
# inum is the number of images per pixel (max=nimg), but that doesn't really seem to be used in step3.
# napriori is the normals computed from the DEM apriori (M0)
# nsolution is what step1 solved (so the LIMA output too), and nsmooth is the smoothed version (not used really)
# vsolution gives the Nx/Ny/Nz covariances for each pixel, so could be kept as purely non-correlated for now.
#

tileid = 0
tdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/LDAP/shadowcam25/site_{tileid}"
iteration_dir = os.path.join(tdir, "lima_ba_1", "iteration_0")
zarr_store_path = os.path.join(iteration_dir, "brightness_stack_group.zarr")
alb = os.path.join(zarr_store_path, "albedo_array")
dr3 = os.path.join(zarr_store_path, "brightness_stack")
sazim3 = os.path.join(zarr_store_path, "sazim3")
salt3 = os.path.join(zarr_store_path, "salt3")
Nx_path = os.path.join(iteration_dir, "test_9", "Nx.tif")
Ny_path = os.path.join(iteration_dir, "test_9", "Ny.tif")
Nz_path = os.path.join(iteration_dir, "test_9", "Nz.tif")

mat = {}

# crop LDEM and images to box
dem = xr.open_dataarray(prioridem_path, mask_and_scale=False).squeeze()
Nx = xr.open_dataarray(Nx_path).data
Ny = xr.open_dataarray(Ny_path).data
Nz = xr.open_dataarray(Nz_path).data

mat["M0"] = dem.data
mat["dpix0"] = dem.rio.resolution()[0]
mat["M0x"] = dem.coords['x']
mat["M0y"] = dem.coords['y']

mat["napriori"] = np.vstack([Nx, Ny, Nz])
print(mat["napriori"])
print(mat["napriori"].shape)
exit()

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
