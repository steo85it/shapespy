#!/usr/bin/env python3
import sys
import os
import numpy as np
import xarray as xr
import rasterio
from rasterio.enums import Resampling
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import rioxarray   # registers the rasterio engine

def load_and_standardize(path, da_ref, baseline_list):
    """
    Read each VRM at the given baselines, robustly standardize,
    and return a stacked array of shape (n_baselines, y, x).
    """
    stack = []
    for b in baseline_list:
        with rasterio.open(path.format(b=b)) as src:
            arr = src.read(
                1,
                out_shape=(da_ref.sizes['y'], da_ref.sizes['x']),
                resampling=Resampling.bilinear
            ).astype(float)

        # robust standardization
        med = np.nanmedian(arr)
        mad = np.nanmedian(np.abs(arr - med))
        arr_z = (arr - med) / (mad * 1.4826)
        arr_z = np.clip(arr_z, -2, +2)
        arr_norm = (arr_z + 2) / 4.0

        stack.append(arr_norm)

    return np.stack(stack, axis=0)  # shape = (n_baselines, y, x)

def make_falsecolor(vrm_stack, da_ref, palette):
    """
    Given a VRM stack (baseline, y, x) and a palette (n_baselines, 3),
    returns an xarray.DataArray with dims (y, x, rgb).
    """
    rgb = np.tensordot(vrm_stack, palette, axes=([0],[0]))  # (y, x, 3)
    p1, p99 = np.nanpercentile(rgb, (1, 99))
    rgb = np.clip((rgb - p1) / (p99 - p1), 0, 1)
    # rgb = np.clip(rgb, 0, 1)

    da_rgb = xr.DataArray(
        rgb,
        dims=('y','x','rgb'),
        coords={'y': da_ref.y, 'x': da_ref.x, 'rgb': ['R','G','B']},
        name='VRM_composite'
    )
    print(da_ref)
    da_ref.plot(robust=True)
    plt.show()
    print(da_ref.rio.crs)
    exit()

    da_rgb = da_rgb.rio.write_crs(da_ref.rio.crs)
    da_rgb = da_rgb.rio.write_transform(da_ref.rio.transform())
    return da_rgb

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python vrm_composite.py <siteid>")
        sys.exit(1)

    siteid = sys.argv[1]
    # user parameters
    baselines = [2, 4, 10, 20, 40, 80] # 120, 360]
    baselines = [int(5*b) for b in baselines]  # [10,20,50,...]
    palette = np.array([
        [255, 0,   0],
        [255,128,  0],
        [255,255,  0],
        [0,  255,255],
        [0,  128,255],
        [0,    0,255],
    ])/255.0
    palette = palette[::-1]

    # base directory where VRM rasters are stored
    base_dir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_{siteid}"


    # prepare figure
    fig, axs = plt.subplots(1, 2, figsize=(14, 7), constrained_layout=True, sharey=True, sharex=True)

    for ldem_flag, ax in zip([True, False], axs):
        if ldem_flag:
            title = "LDEM"
            vrm_pattern = os.path.join(base_dir, "vrm_{b}_2.tif")
        else:
            title = "SFSDEM"
            vrm_pattern = os.path.join(base_dir, "sfs5_sel0_0.1_1e-3", "vrm_{b}_3.tif")

        # load reference to get coords & CRS
        first_file = vrm_pattern.format(b=baselines[0])
        da_ref = xr.open_dataarray(first_file, engine="rasterio").squeeze()

        # build VRM stack
        vrm_stack = load_and_standardize(vrm_pattern, da_ref, baselines)

        # make false‐color composite
        da_rgb = make_falsecolor(vrm_stack, da_ref, palette)

        # plot
        da_rgb.plot.imshow(
            rgb='rgb',
            ax=ax,
            add_colorbar=False
        )
        ax.set_title(f"{title} VRM Composite — Site {siteid}", fontsize=14)
        # convert axis labels to kilometers
        xt = ax.get_xticks()
        yt = ax.get_yticks()
        ax.set_xticklabels([f"{x/1e3:.0f}" for x in xt])
        ax.set_yticklabels([f"{y/1e3:.0f}" for y in yt])
        ax.set_xlabel("kilometers")
        ax.set_ylabel("kilometers")

    # shared legend for baselines
    patches = [
        mpatches.Patch(color=palette[i], label=f"{b} px")
        for i, b in enumerate(baselines)
    ]
    fig.legend(
        handles=patches,
        title="Baseline (meters)",
        loc="lower center",
        ncol=len(baselines),
        frameon=False,
        fontsize=10
    )

    # save
    # out_png = os.path.join(base_dir, f"vrm_composite_{siteid}_wmask.png")
    # fig.savefig(out_png, dpi=300)
    # print(f"Saved composite figure to {out_png}")
    out_svg = os.path.join(base_dir, f"vrm_composite_{siteid}_wmask.svg")
    fig.savefig(out_svg, dpi=300)
    print(f"Saved composite figure to {out_svg}")
    # plt.show()
    plt.close(fig)




