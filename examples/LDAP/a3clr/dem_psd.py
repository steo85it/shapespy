import os
import sys

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from scipy.signal import detrend
from rasterio.enums import Resampling

def preprocess_for_psd(arr):
    """
    Preprocess a 2D array for PSD:
    - fill NaNs with zero
    - detrend in x and y
    - apply 2D Hann taper
    """
    # 1) Fill NaNs
    arr = np.nan_to_num(arr, nan=0.0)
    # 2) Detrend
    arr = detrend(arr, axis=0, type='linear')
    arr = detrend(arr, axis=1, type='linear')
    # 3) Hann window
    ny, nx = arr.shape
    wy = np.hanning(ny)[:, None]
    wx = np.hanning(nx)[None, :]
    arr = arr * (wy * wx)
    return arr

def radial_psd(data, dx):
    """
    Compute radially averaged 1D PSD from 2D input.
    data: 2D array
    dx: pixel size (meters)
    Returns:
        freqs: 1D array of spatial freq (cycles/m)
        psd1d: radially averaged PSD
    """
    # 2D FFT
    F = np.fft.fftshift(np.fft.fft2(data - np.nanmean(data)))
    psd2d = np.abs(F)**2
    # radial binning
    ny, nx = data.shape
    y, x = np.indices((ny, nx))
    cx, cy = nx//2, ny//2
    r = np.hypot(x-cx, y-cy).astype(int)
    tbin = np.bincount(r.ravel(), psd2d.ravel())
    nr   = np.bincount(r.ravel())
    radial = tbin / np.maximum(nr, 1)
    # frequency axis
    df = 1.0 / (nx * dx)
    freqs = np.arange(len(radial)) * df
    return freqs[1:], radial[1:]

# ─── Paths & Load DEMs ─────────────────────────────────────────────────────────
tileid = sys.argv[1]
tdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_{tileid}"

out_path = os.path.join(tdir, f"dem_psd_{tileid}.png")

sfsdem_path = os.path.join(tdir, "sfs5_sel0_0.1_1e-3", "run-DEM-final.tif")
ldem_path = os.path.join(tdir, f"ldem_{tileid}_5mpp.tif")
mask_path = os.path.join(tdir, "sel_0", "products", f"A3{tileid:02}_GLDMASK_001.tif")

dem_ldem = xr.open_dataarray(ldem_path, engine="rasterio").squeeze()
dem_sfs  = xr.open_dataarray(sfsdem_path, engine="rasterio").squeeze()
mask = xr.open_dataarray(mask_path).squeeze()
mask = mask > 1

dem_ldem = xr.where(mask > 0, dem_ldem, np.nan)
dem_sfs = xr.where(mask > 0, dem_sfs, np.nan)

# Get pixel size (assumes square pixels)
dx, dy = dem_ldem.rio.resolution()

# Extract numpy arrays
arr_ldem = dem_ldem.values
arr_sfs  = dem_sfs.values

# Preprocess
proc_ldem = preprocess_for_psd(arr_ldem)
proc_sfs  = preprocess_for_psd(arr_sfs)

# Compute PSDs
freqs_ldem, psd_ldem = radial_psd(proc_ldem, dx)
wavelengths_ldem = 1.0 / freqs_ldem    # now in meters
ix = np.argsort(wavelengths_ldem)
wl_ldem = wavelengths_ldem[ix]
psd_ldem = psd_ldem[ix]

freqs_sfs, psd_sfs  = radial_psd(proc_sfs,  dx)
wavelengths_sfs = 1.0 / freqs_sfs    # now in meters
ix = np.argsort(wavelengths_sfs)
wl_sfs = wavelengths_sfs[ix]
psd_sfs = psd_sfs[ix]

# ─── Plot ─────────────────────────────────────────────────────────────────────
plt.figure(figsize=(8,6))
plt.loglog(wl_ldem, psd_ldem, label="LDEM", linewidth=2)
plt.loglog(wl_sfs,  psd_sfs,  label="SFSDEM", linestyle="--", linewidth=2)
plt.xlabel("Wavelength (meters)")
plt.ylabel("Power Spectral Density")
plt.title("Power Spectra of Original DEMs")
plt.legend()
plt.grid(True, which='both', linestyle=':', linewidth=0.5)
plt.tight_layout()
plt.savefig(out_path)
# plt.show()
