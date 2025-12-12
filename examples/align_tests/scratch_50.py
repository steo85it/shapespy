import os

import xarray as xr
from scratch_49 import get_disparities

# take 2 well aligned images

procdir = "/home/sberton2/Lavoro/projects/Lunar_SP/DM2/proc_test/tile_4/"
# if os.path.isdir(f"{procdir}mv/"):
#     shutil.rmtree(f"{procdir}mv/")
# os.mkdir(f"{procdir}mv/")

# take 2 well aligned images
img1 = f"{procdir}prj/2mpp/M185389034RE_map.tif"
img2 = f"{procdir}ia3_tst/M183030152RE_map.tif"
# ds1 = xr.load_dataset(img1)
# ds1 = xr.load_dataset(img1).isel({"band": 0})
ds2 = xr.load_dataset(img2).isel({"band": 0})
# ds1 = ds1.rio.reproject_match(ds2)
# ds2 = ds2.rio.reproject_match(ds1)

# add dx or dy to one of them
ds2.coords['x'] = ds2.coords['x'].values + 0.5
# ds2.coords['y'] = ds2.coords['y'].values + 0.2

# save and compare by eye
moved_img = f"{procdir}mv/M183030152RE_map.tif"
ds2.rio.to_raster(moved_img)

# check disparities
img1_ = f"{procdir}mv/{img1.split('/')[-1]}"
if os.path.islink(img1_):
    os.remove(img1_)
os.symlink(img1, img1_)
# ds1.rio.to_raster(img1_)

outpng = get_disparities(img1_, moved_img, f"{procdir}mv/")
print(outpng)

exit()
# this doesn't work...
# get "real" disparities
parallel_stereo(dirnam=f"{procdir}", images=[img1_, moved_img],
                # ip_per_tile=3000, verbose=None,
                # nodata_value=-1,
                correlator_mode=None, out_prefix=f"rdisp/run")
ds = xr.load_dataset(f"{procdir}rdisp/run-F.tif")
print(ds)
b1 = ds.sel({"band": 1}).band_data # * resolution
b2 = ds.sel({"band": 2}).band_data # * resolution

fig, axes = plt.subplots(1, 3) #, sharex=True, sharey=True)
b1.plot(ax=axes[0], cbar_kwargs={'label': ''}, robust=True)
b2.plot(ax=axes[1], cbar_kwargs={'label': ''}, robust=True)
print(b1.values.ravel().shape)
print(b2.values.ravel().shape)
# b1.plot(ax=axes[version - 1, 0], cbar_kwargs={'label': ''}, robust=True)
# b1.plot(ax=axes[version - 1, 1], cbar_kwargs={'label': ''}, robust=True)
# ds.sel({"band": 3}).band_data.plot(ax=axes[version - 1, 2], cbar_kwargs={'label': ''})
twoderr = np.linalg.norm(np.vstack([b1.values.ravel(), b2.values.ravel()]), axis=0)
print(twoderr.shape, np.max(twoderr), np.min(twoderr), np.mean(twoderr), np.std(twoderr))
axes[2].hist(twoderr, density=True)

axes[0].set_title(f'dx (pix)')
axes[1].set_title(f'dy (pix)')
axes[2].set_title(f'2d err (pix)')

plt.savefig(f"{procdir}rdisp/disp_xy.png")
