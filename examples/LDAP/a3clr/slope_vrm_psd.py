import os
import sys

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from rasterio.enums import Resampling
from scipy.signal import detrend

def prepare_for_psd(arr, dx):
    # 1) Fill NaNs
    arr = np.nan_to_num(arr, nan=0.0)
    # 2) Detrend in X and Y (remove any plane)
    arr = detrend(arr, axis=0, type='linear')
    arr = detrend(arr, axis=1, type='linear')
    # 3) Taper edges with a 2D Hann window
    ny, nx = arr.shape
    win_y = np.hanning(ny)[:,None]
    win_x = np.hanning(nx)[None,:]
    arr = arr * (win_y * win_x)
    return arr

def radial_psd(data, dx):
    """
    Compute radially‐averaged 1D PSD from a 2D array.
    data : 2D np.ndarray
    dx   : pixel size (m)
    Returns:
      freqs : 1D array of spatial frequencies (cycles/m)
      psd1d : 1D array of radially‐averaged PSD
    """
    # 2D FFT and power
    F = np.fft.fftshift(np.fft.fft2(data - np.nanmean(data)))
    psd2d = np.abs(F) ** 2

    # radial distances
    ny, nx = data.shape
    y, x = np.indices((ny, nx))
    cx, cy = nx // 2, ny // 2
    r = np.hypot(x - cx, y - cy).astype(int)

    # bin by radius
    tbin = np.bincount(r.ravel(), psd2d.ravel())
    nr = np.bincount(r.ravel())
    radial = tbin / np.maximum(nr, 1)

    # frequency axis
    df = 1.0 / (nx * dx)
    freqs = np.arange(len(radial)) * df
    return freqs[1:], radial[1:]  # skip zero-frequency


# ─── PARAMETERS ────────────────────────────────────────────────────────────────
siteid = sys.argv[1]
baselines   = [2, 4, 10, 20, 40, 80, 160, 320]
baselines = [int(5 * b) for b in baselines]

pdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_{siteid}"

out_path = os.path.join(pdir, f"slope_vrm_psd_{siteid}.png")

vrm_ldem = [f"{pdir}/vrm_{b}_0.tif" for b in baselines]
slope_ldem = [f"{pdir}/slope_{b}_0.tif" for b in baselines]

pdir = os.path.join(pdir, "sfs5_sel0_0.1_1e-3")
vrm_sfs = [f"{pdir}/vrm_{b}_1.tif" for b in baselines]
slope_sfs = [f"{pdir}/slope_{b}_1.tif" for b in baselines]

mask_path = os.path.join(pdir, "sel_0", "products", f"A3{siteid:02}_GLDMASK_001.tif")
mask = xr.open_dataarray(mask_path).squeeze()
mask = mask > 1

# read first file to get pixel size in meters
da0 = xr.open_dataarray(vrm_ldem[0], engine="rasterio")
dx, dy = da0.rio.resolution()  # e.g. (m_per_pixel, m_per_pixel)

# placeholders
psd_v_ldem = []
psd_v_sfs = []
psd_s_ldem = []
psd_s_sfs = []

# loop
for b, fv0, fv1, fs0, fs1 in zip(baselines, vrm_ldem, vrm_sfs, slope_ldem, slope_sfs):
    # target frequency
    f0 = 1.0 / (b * dx)

    # mask flat areas (proxy for PSRs, to be replaced)
    da_slope = xr.open_dataarray(fs1, engine="rasterio").squeeze()
    # flat = (da_slope < 1.0)  # boolean flat-area mask
    da_slope = xr.where(mask > 0, da_slope, np.nan)

    # VRM LDEM
    arr = xr.open_dataarray(fv0, engine="rasterio").squeeze()
    arr = xr.where(mask > 0, arr, np.nan)
    # arr = arr.where(~flat).values
    arr = prepare_for_psd(arr, dx)
    freqs, psd = radial_psd(arr, dx)
    idx = np.argmin(np.abs(freqs - f0))
    psd_v_ldem.append(psd[idx])

    # VRM SFSDEM
    arr = xr.open_dataarray(fv1, engine="rasterio").squeeze()
    arr = xr.where(mask > 0, arr, np.nan)
    # arr = arr.where(~flat).values
    arr = prepare_for_psd(arr, dx)
    _, psd = radial_psd(arr, dx)
    psd_v_sfs.append(psd[idx])

    # Slope LDEM
    arr = xr.open_dataarray(fs0, engine="rasterio").squeeze()
    arr = xr.where(mask > 0, arr, np.nan)
    # arr = arr.where(~flat).values
    arr = prepare_for_psd(arr, dx)
    _, psd = radial_psd(arr, dx)
    psd_s_ldem.append(psd[idx])

    # Slope SFSDEM
    arr = xr.open_dataarray(fs1, engine="rasterio").squeeze()
    arr = xr.where(mask > 0, arr, np.nan)
    # arr = arr.where(~flat).values
    arr = prepare_for_psd(arr, dx)
    _, psd = radial_psd(arr, dx)
    psd_s_sfs.append(psd[idx])

# to numpy arrays
psd_v_ldem = np.array(psd_v_ldem)
psd_v_sfs = np.array(psd_v_sfs)
psd_s_ldem = np.array(psd_s_ldem)
psd_s_sfs = np.array(psd_s_sfs)

# ─── PLOT ──────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
ax1.loglog(baselines, psd_v_ldem, '-o', label='VRM LDEM')
ax1.loglog(baselines, psd_v_sfs, '-s', label='VRM SFSDEM')
ax1.set_xlabel("Baseline (meters)")
ax1.set_ylabel("PSD @ f=1/L")
ax1.set_title("VRM Power @ Analysis Scale")
ax1.grid(True, which='both', linestyle=':')
ax1.legend()

ax2.loglog(baselines, psd_s_ldem, '-o', label='Slope LDEM')
ax2.loglog(baselines, psd_s_sfs, '-s', label='Slope SFSDEM')
ax2.set_xlabel("Baseline (meters)")
ax2.set_ylabel("PSD @ f=1/L")
ax2.set_title("Slope Power @ Analysis Scale")
ax2.grid(True, which='both', linestyle=':')
ax2.legend()

plt.tight_layout()
plt.savefig(out_path)
# plt.show()
