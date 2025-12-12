import numpy as np
from matplotlib import pyplot as plt
from asp import image_align, bundle_adjust, mapproject

procdir = "/home/sberton2/Lavoro/projects/Lunar_SP/DM2/proc_test/tile_4/"

def rms(x):
    return np.linalg.norm(x) / np.sqrt(len(x.ravel()))

fig, axes = plt.subplots(1, 2, sharex=True, sharey=True)

img1 = f"{procdir}prj/2mpp/M185389034RE_map.tif"
img2 = f"{procdir}ia2_tst/M183030152RE_map.tif"
prioridem = f"{procdir}ldem_4.tif"

for i in range(4):

    input_adj_dir = f"ia{i}_tst/"
    ia_dir = f"ia{i+1}_tst/"

    image_align(procdir, images=[img1, img2], output_prefix=f"{procdir}{ia_dir}run",
                inlier_threshold=5,
                ecef_transform_type="rigid",
                dem1=prioridem,
                dem2=prioridem,
                o=f"{procdir}{ia_dir}run-align-intensity.tif")

    if i > 0:
        bundle_adjust(["M183030152RE.cub"], prioridem, dirnam=procdir,
                      num_passes=1, apply_initial_transform_only=True,
                      input_adjustments_prefix=f"{input_adj_dir}run",
                      output_prefix=f"{ia_dir}run",
                      initial_transform=f"{procdir}{ia_dir}run-ecef-transform.txt")
    else:
        bundle_adjust(["M183030152RE.cub"], prioridem, dirnam=procdir,
                      num_passes=1, apply_initial_transform_only=True,
                      output_prefix=f"{ia_dir}run",
                      initial_transform=f"{procdir}{ia_dir}run-ecef-transform.txt")


    mapproject(from_=f"{procdir}M183030152RE.cub", dem=prioridem, to=f'{ia_dir}M183030152RE_map.tif',
                           dirnam=procdir, bundle_adjust_prefix=f"{ia_dir}run")

exit()

parallel_stereo(dirnam=f"{procdir}", images=[img1, img2],
                # ip_per_tile=3000, verbose=None,
                nodata_value=-1,
                correlator_mode=None, out_prefix=f"disp/run")
ds = xr.load_dataset(f"{procdir}disp/run-F.tif")

b1 = ds.sel({"band": 1}).band_data # * resolution
b2 = ds.sel({"band": 2}).band_data # * resolution

b1.plot(ax=axes[0], cbar_kwargs={'label': ''}, robust=True)
b1.plot(ax=axes[1], cbar_kwargs={'label': ''}, robust=True)
# b1.plot(ax=axes[version - 1, 0], cbar_kwargs={'label': ''}, robust=True)
# b1.plot(ax=axes[version - 1, 1], cbar_kwargs={'label': ''}, robust=True)
# ds.sel({"band": 3}).band_data.plot(ax=axes[version - 1, 2], cbar_kwargs={'label': ''})

axes[0].set_title(f'dx')
axes[1].set_title(f'dy')

plt.show()
