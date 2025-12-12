import sys

import xarray as xr
import matplotlib.pyplot as plt
import os
import rioxarray
import numpy as np

siteid = sys.argv[1]
ldem = True
baselines   = [2, 4, 10, 20, 40, 80, 160, 320]
baselines = [int(5 * b) for b in baselines]

# 1) Paths to your three baseline VRM maps
pdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_{siteid}"

out_path = os.path.join(pdir, f"slope_vrm_diff_{siteid}.png")
lp_slope_out_path = os.path.join(pdir, f"smooth_slope_lp_{siteid}.png")
lp_vrm_slope_diff_out_path = os.path.join(pdir, f"slope_vrm_diff_lp_{siteid}.png")

# Build two file lists:
files_ldem = [os.path.join(pdir, f"vrm_{b}_2.tif") for b in baselines]
# if your SFSDEM lives in a subfolder, update pdir accordingly:
# pdir_sfs = os.path.join(pdir, "sfs5_sel0_0.1_1e-3")
files_sfs  = [os.path.join(pdir, "sfs5_sel0_0.1_1e-3", f"vrm_{b}_3.tif") for b in baselines]

# ─── 1) OPEN ALL VRM MAPS INTO LISTS OF DataArrays ────────────────────────────
# engine="rasterio" requires you have imported rioxarray somewhere above.
da_ldem = [xr.open_dataarray(fp, engine="rasterio").squeeze() for fp in files_ldem]
da_sfs  = [xr.open_dataarray(fp, engine="rasterio").squeeze() for fp in files_sfs]

# ─── 2) STACK ALONG A NEW 'baseline' DIM ───────────────────────────────────────
vrm_ldem = xr.concat(da_ldem, dim="baseline")
vrm_sfs  = xr.concat(da_sfs,  dim="baseline")

# assign your actual baseline values
vrm_ldem = vrm_ldem.assign_coords(baseline=baselines)
vrm_sfs  = vrm_sfs .assign_coords(baseline=baselines)

# ─── 3) COMPUTE THE DIFFERENCE ─────────────────────────────────────────────────
diff_vrm = vrm_sfs - vrm_ldem

# assuming you have slope files slope_{b}_0.tif and slope_{b}_1.tif
files_ldem_sl = [os.path.join(pdir, f"slope_{b}_2.tif") for b in baselines]
files_sfs_sl  = [os.path.join(pdir, "sfs5_sel0_0.1_1e-3", f"slope_{b}_3.tif") for b in baselines]

da_ldem_sl = [xr.open_dataarray(fp, engine="rasterio").squeeze() for fp in files_ldem_sl]
da_sfs_sl  = [xr.open_dataarray(fp, engine="rasterio").squeeze() for fp in files_sfs_sl]

slope_ldem = xr.concat(da_ldem_sl, dim="baseline").assign_coords(baseline=baselines)
slope_sfs  = xr.concat(da_sfs_sl,  dim="baseline").assign_coords(baseline=baselines)

diff_slope = slope_sfs - slope_ldem


# ─── 1) RMS OF DIFFERENCES ─────────────────────────────────────────────────────
rms_vrm   = np.sqrt((diff_vrm ** 2).mean(dim=('y', 'x')))
rms_slope = np.sqrt((diff_slope ** 2).mean(dim=('y', 'x')))

# Plot RMS vs baseline
fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(rms_vrm.baseline, rms_vrm, '-o', label='VRM RMS', color='C0')
ax1.set_xscale('log')
ax1.set_xlabel('Baseline (meters)')
ax1.set_ylabel('RMS ΔVRM', color='C0')
ax1.tick_params(axis='y', labelcolor='C0')
ax1.grid(True, which='both', linestyle=':', linewidth=0.5)

ax2 = ax1.twinx()
ax2.plot(rms_slope.baseline, rms_slope, '-s', label='Slope RMS', color='C1')
ax2.set_ylabel('RMS ΔSlope (°)', color='C1')
ax2.tick_params(axis='y', labelcolor='C1')

fig.suptitle('RMS of VRM and Slope Differences vs. Baseline', fontsize=14)
fig.tight_layout()
plt.savefig(lp_vrm_slope_diff_out_path)
plt.show()

# ─── 2) AREA WITH SLOPE < 20° ────────────────────────────────────────────────────
# get pixel area from LDEM resolution (meters)
xres, yres = slope_ldem.rio.resolution()
pixel_area = abs(xres * yres)  # in m²

# compute area per baseline
areas_ldem = ((slope_ldem < 20).sum(dim=('y', 'x')) * pixel_area) / 1e6  # km²
areas_sfs  = ((slope_sfs  < 20).sum(dim=('y', 'x')) * pixel_area) / 1e6

# Plot area vs baseline
plt.figure(figsize=(8, 5))
plt.plot(areas_ldem.baseline, areas_ldem, '-o', label='LDEM', color='C2')
plt.plot(areas_sfs.baseline,  areas_sfs,  '-s', label='SFSDEM', color='C3')
plt.xscale('log')
plt.xlabel('Baseline (meters)')
plt.ylabel('Area with slope < 20° (km²)')
plt.title('Gentle-Slope Area vs. Baseline')
plt.grid(True, which='both', linestyle=':', linewidth=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(lp_slope_out_path)
plt.show()

# ─── Inputs ────────────────────────────────────────────────────────────────────
# diff_vrm : DataArray(baseline, y, x) = SFSDEM.vrm – LDEM.vrm
# diff_slope: DataArray(baseline, y, x) = SFSDEM.slope – LDEM.slope
# region_mask:  DataArray(y, x) boolean mask for the region of interest
baselines = diff_vrm.baseline.values

# ─── Mask to region ────────────────────────────────────────────────────────────
dv = diff_vrm
ds = diff_slope

# ─── Prepare figure ────────────────────────────────────────────────────────────
n = len(baselines)
fig, axes = plt.subplots(
    nrows=2, ncols=n,
    figsize=(3*n, 6),
    squeeze=False
)

# ─── Plot ΔVRM maps ────────────────────────────────────────────────────────────
for i, b in enumerate(baselines):
    ax = axes[0, i]
    im = dv.sel(baseline=b).plot.imshow(
        ax=ax,
        cmap="RdBu_r",
        center=0,
        add_colorbar=False,
        robust=True
    )
    ax.set_title(f"{int(b)} meters")
    ax.set_xticks([]); ax.set_yticks([])
    if i == 0:
        ax.set_ylabel("ΔVRM", rotation=90, labelpad=10, fontsize=12)

# ─── Plot ΔSlope maps ──────────────────────────────────────────────────────────
for i, b in enumerate(baselines):
    ax = axes[1, i]
    im2 = ds.sel(baseline=b).plot.imshow(
        ax=ax,
        cmap="RdBu_r",
        center=0,
        add_colorbar=False,
        robust=True
    )
    ax.set_xticks([]); ax.set_yticks([])
    if i == 0:
        ax.set_ylabel("ΔSlope (°)", rotation=90, labelpad=10, fontsize=12)

# ─── Shared colorbars ─────────────────────────────────────────────────────────
# one for VRM (top row), one for slope (bottom)
cax1 = fig.add_axes([0.10, 0.93, 0.8, 0.02])
fig.colorbar(im, cax=cax1, orientation="horizontal", label="ΔVRM")

cax2 = fig.add_axes([0.10, 0.45, 0.8, 0.02])
fig.colorbar(im2, cax=cax2, orientation="horizontal", label="ΔSlope (°)")

plt.tight_layout(rect=[0,0,1,0.92])
plt.savefig(out_path)
plt.show()
