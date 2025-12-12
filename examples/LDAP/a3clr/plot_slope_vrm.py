import os
import sys

import rasterio
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

tileid = sys.argv[1]
resolution = 5
tdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_{tileid}"

sfsdem_path = os.path.join(tdir, "sfs5_sel0_0.1_1e-3", "run-DEM-final.tif")
ldem_path = os.path.join(tdir, f"ldem_{tileid}_5mpp.tif")

# Window size (odd integer)
window_sizes = [2, 4, 10, 20, 40, 80, 160, 320]
window_sizes = [int(w*resolution) for w in window_sizes]
dem_paths  = [ldem_path, sfsdem_path]
dem_labels = ["LDEM","SFSDEM"]

mask_path = os.path.join(tdir, "sel_0", "products", f"A3{tileid:02}_GLDMASK_001.tif")
mask = xr.open_dataarray(mask_path).squeeze()
mask = mask > 1

for idx, dem in enumerate(dem_paths):
    base = os.path.dirname(dem)
    fig, axes = plt.subplots(len(window_sizes), 2, figsize=(12,4*len(window_sizes)))
    for i, w in tqdm(enumerate(window_sizes), total=len(window_sizes)):
        slope_da = xr.open_dataarray(os.path.join(base, f"slope_{w}_{idx}.tif")).squeeze()
        vrm_da   = xr.open_dataarray(os.path.join(base, f"vrm_{w}_{idx}.tif")).squeeze()

        slope_da = xr.where(mask > 0, slope_da, np.nan)
        vrm_da = xr.where(mask > 0, vrm_da, np.nan)

        ax_s, ax_r = axes[i]

        slope_da.plot(ax=ax_s, cmap="terrain", robust=True, add_colorbar=False)
        ax_s.set_title(f"Slope (baseline={w}px)")
        vrm_da.plot(ax=ax_r, cmap="inferno", robust=True, add_colorbar=False)
        ax_r.set_title(f"Roughness (baseline={w}px)")

    # Add shared colorbars
    cax1 = fig.add_axes([0.92, 0.11, 0.02, 0.35])
    fig.colorbar(plt.cm.ScalarMappable(cmap="terrain"), cax=cax1, label="slope (°)")
    cax2 = fig.add_axes([0.92, 0.57, 0.02, 0.35])
    fig.colorbar(plt.cm.ScalarMappable(cmap="inferno"), cax=cax2, label="VRM")

    fig.suptitle(f"{dem_labels[idx]}: Slope & Roughness", fontsize=16, y=0.92)
    plt.tight_layout(rect=[0,0,0.9,0.95])

    if idx == 0:
        out_path = os.path.join(tdir, f"ldem_{tileid}_slope_vrm.png")
    else:
        out_path = os.path.join(tdir, f"sfsdem_{tileid}_slope_vrm.png")
    plt.savefig(out_path)
    # plt.show()
