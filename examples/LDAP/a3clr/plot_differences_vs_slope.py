#!/usr/bin/env python3
"""
plot_differences_vs_slope.py

For each tile_* subfolder under the given top‐level directory, this script:
  - Loads point‐cloud vs SDEM differences from CSV
  - Loads pixel‐wise (SDEM − LDEM) differences from TIFFs
  - Loads the site’s slope raster
  - Builds two 2D histograms:
       (A) PC_z − SDEM_z  vs. “slope at point locations”
       (B) (SDEM − LDEM) vs. “slope at each pixel”

Finally, it displays and saves two heatmap‐style plots showing how each difference correlates with slope.

Usage:
    python plot_differences_vs_slope.py /path/to/pdir
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
import xarray as xr
import rioxarray            # ensures the .rio accessor is available
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from rasterio.enums import Resampling

def hist2d_norm_by_column(x, y, bins, density=False):
    """
    Build a 2D histogram of (x, y) over bins [x_edges, y_edges],
    then normalize each row (x‐bin) so sum over y‐bins = 1.
    Returns H_norm with shape (len(x_edges)-1, len(y_edges)-1).
    """
    H, _, _ = np.histogram2d(x, y, bins=bins, density=density)
    # H[i,j] counts pairs in x_bin i & y_bin j.
    col_sums = H.sum(axis=1, keepdims=True)    # shape (n_xbins,1)
    with np.errstate(divide='ignore', invalid='ignore'):
        Hn = np.divide(H, col_sums, where=(col_sums > 0))
    return Hn

def read_tif_as_1d(da, mask_nan=True):
    """
    Given an xarray.DataArray `da`, flatten it to 1D and return a numpy array.
    If mask_nan=True, drop any NaN values. Otherwise, return all values.
    """
    arr = da.values.ravel()
    if mask_nan:
        return arr[~np.isnan(arr)]
    else:
        return arr

def sample_sla_at_points(da_raster, xs, ys):
    """
    Given a 2D DataArray `da_raster` (with dims ("y","x") and coordinate arrays
    da_raster.coords["x"], da_raster.coords["y"]), and two 1D numpy arrays xs, ys
    (length = Npoints) of coordinates in the same CRS/units, return a 1D numpy array
    of bilinear‐interpolated raster values at those (x,y) points.

    This function uses rioxarray’s .rio.sample(..., resampling=bilinear).
    """
    # Ensure x,y coords are ascending:
    if da_raster.coords["x"][1] < da_raster.coords["x"][0]:
        da_raster = da_raster.sortby("x")
    if da_raster.coords["y"][1] < da_raster.coords["y"][0]:
        da_raster = da_raster.sortby("y")

    # Now call sel with method="nearest". This returns a 1D DataArray of length = len(xs_m).
    da_samples = da_raster.sel(
        x = xr.DataArray(xs), #, dims="points"),
        y = xr.DataArray(ys), #, dims="points"),
        method = "nearest"
    )

    # da_samples is a DataArray with dims ("points",) and shape = (Npoints,).
    # Each element is the DEM’s (nearest‐neighbor) value at the given (x,y).
    vals = da_samples.values  # as a 1D NumPy array

    return vals


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python aggregate_all_sites.py /path/to/pdir")
        # sys.exit(1)
        pdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/"
    else:
        pdir = sys.argv[1]
    if not os.path.isdir(pdir):
        raise FileNotFoundError(f"Directory not found: {pdir}")

    # ─── File‐name patterns inside each tile folder ─────────────────────────────────
    csv_name       = "pointcloud_vs_sdem_diff.csv"
    diff_raw_name  = "sfsdem_minus_ldem.tif"
    diff_pos_name  = "sfsdem_minus_ldem_ldec_pos.tif"
    diff_zero_name = "sfsdem_minus_ldem_ldec_zero.tif"
    # ────────────────────────────────────────────────────────────────────────────────

    # 1) Find all tile_* subdirectories
    tile_dirs = sorted(glob.glob(os.path.join(pdir, "tile_*")))
    if not tile_dirs:
        raise RuntimeError(f"No folders matching 'tile_*' found under {pdir}")

    # Accumulators for all‐tiles data:
    all_pc_v_sdem_diff = []   # list of 1D arrays of (PC_z − SDEM_z)
    all_pc_slopes      = []   # list of 1D arrays of 'slope_at_PC_points'

    all_diff_raw_vals  = []   # list of 1D arrays of all pixel‐wise (SDEM − LDEM)
    all_slope_allpix   = []   # list of 1D arrays of slope alongside each pixel‐wise difference

    # Loop over each tile directory
    for tile_path in tile_dirs[:]:
        tile_id = os.path.basename(tile_path)
        print(f"--- Processing {tile_id} ---")

        try:
            slope_name = os.path.join(pdir, tile_id, "sel_0", "products", f"A3{int(tile_id.split('_')[-1]):02}_GLDSLOP_001.tif")
        except:
            print(f"Weird tile_id: {tile_id}. Skip.")
            continue

        # 2A) Read the CSV of pointcloud vs SDEM differences
        csv_path = os.path.join(tile_path, csv_name)
        if os.path.isfile(csv_path):
            df = pd.read_csv(csv_path)
            if not {"X","Y","Z","delta_z"}.issubset(df.columns):
                raise RuntimeError(f"CSV {csv_path} must contain columns: X,Y,Z,delta_z")

            # Extract point coordinates (already in meters) and delta_z
            xs = df["X"].values
            ys = df["Y"].values
            delta_pc = df["delta_z"].values   # length = N_points

            # 2B) Load this tile’s slope raster, so we can sample slope at (xs,ys)
            slope_path = os.path.join(tile_path, slope_name)
            if not os.path.isfile(slope_path):
                print(f"   × Missing slope TIFF: {slope_path}. Skipping PC‐vs‐SDEM for {tile_id}.")
            else:
                da_slope = rioxarray.open_rasterio(slope_path).squeeze()
                # The slope TIFF must be a 2D DataArray (dims = ("y","x")) with coordinates "x","y".
                slopes_at_pts = sample_sla_at_points(da_slope, xs, ys)
                # Append to accumulators
                all_pc_v_sdem_diff.append(delta_pc)
                all_pc_slopes.append(slopes_at_pts)
                print(f"   • Loaded {len(delta_pc)} PC‐vs‐SDEM differences and sampled slope at those points.")
        else:
            print(f"   × CSV not found: {csv_path} → skipping PC‐vs‐SDEM for {tile_id}.")

        # 2C) Read the pixel‐wise difference raster (SDEM − LDEM) for this tile
        diff_raw_path   = os.path.join(tile_path, diff_raw_name)
        diff_pos_path   = os.path.join(tile_path, diff_pos_name)
        diff_zero_path  = os.path.join(tile_path, diff_zero_name)
        slope_path      = os.path.join(tile_path, slope_name)

        if not os.path.isfile(diff_raw_path) or not os.path.isfile(slope_path):
            print(f"   × Missing either {diff_raw_name} or {slope_name}. Skipping pixel‐wise analysis.")
            continue

        # Load SDEM−LDEM raw
        da_diff_raw = rioxarray.open_rasterio(diff_zero_path).squeeze()

        # Load slope TIFF (again) so we can align its pixels to the diff raster
        da_slope2 = rioxarray.open_rasterio(slope_path).squeeze()

        # Reproject slope to exactly match the diff raster’s grid & CRS (if needed)
        if da_slope2.rio.crs != da_diff_raw.rio.crs or not np.allclose(
            da_slope2.rio.transform(), da_diff_raw.rio.transform()
        ):
            da_slope2 = da_slope2.rio.reproject_match(da_diff_raw, resampling=Resampling.nearest)

        # (A) Flatten raw‐diff & slope arrays (drop NaN)
        # diff_raw_vals = read_tif_as_1d(da_diff_raw, mask_nan=True)
        # slope_allpix  = read_tif_as_1d(da_slope2, mask_nan=True)

        # Build a single “valid” mask: True where BOTH are non‐NaN
        valid_mask = (~np.isnan(da_diff_raw.values)) & (~np.isnan(da_slope2.values))

        # Flatten and extract only those pixels
        diff_raw_vals = da_diff_raw.values[valid_mask]
        slope_allpix = da_slope2.values[valid_mask]

        all_diff_raw_vals.append(diff_raw_vals)
        all_slope_allpix.append(slope_allpix)
        print(f"   • Loaded {diff_raw_vals.size} pixel‐wise diff & slope pairs for {tile_id}.")

    # ─── 3) CONCATENATE ALL ARRAYS ─────────────────────────────────────────────────
    if all_pc_v_sdem_diff:
        pc_vs_sdem = np.concatenate(all_pc_v_sdem_diff)
        slope_at_pc = np.concatenate(all_pc_slopes)
    else:
        pc_vs_sdem = np.array([], dtype=float)
        slope_at_pc = np.array([], dtype=float)

    if all_diff_raw_vals:
        diff_raw_all = np.concatenate(all_diff_raw_vals)
        slope_pix_all = np.concatenate(all_slope_allpix)
    else:
        diff_raw_all = np.array([], dtype=float)
        slope_pix_all = np.array([], dtype=float)

    print("\n=== TOTAL DATA COUNTS ===")
    print(f"Point‐cloud deltas (all tiles):      {pc_vs_sdem.size}")
    print(f"Slope samples at those points:       {slope_at_pc.size}")
    print(f"Pixel‐wise (SDEM−LDEM) diffs:        {diff_raw_all.size}")
    print(f"Slope samples at those pixels:       {slope_pix_all.size}\n")

    # ─── 4) BUILD 2D HISTOGRAMS ────────────────────────────────────────────────────
    # (A) PC_z − SDEM_z  vs.  slope_at_pc
    # (B) (SDEM−LDEM) vs. slope_pix_all

    # Choose binning parameters:
    #   X axis = slope (degrees), maybe from 0° to 90° with 90 bins (1° each).
    #   Y axis = difference (meters), say from –10m to +10m with 60 bins.
    slope_min, slope_max = 0.0, 20.0
    diff_min,  diff_max  = 0, 2.5
    slope_bins = 50
    diff_bins  = 50

    slope_edges = np.linspace(slope_min, slope_max, slope_bins + 1)
    diff_edges  = np.linspace(diff_min, diff_max, diff_bins + 1)

    pc_vs_sdem = np.abs(pc_vs_sdem)
    # Histogram A (PC_z – SDEM_z vs. slope_at_pc):
    H_pc = hist2d_norm_by_column(
        slope_at_pc,    # “x” values for histogram
        pc_vs_sdem,     # “y” values
        bins=[slope_edges, diff_edges],
        density=False   # raw counts; set True if you want normalized frequencies
    )

    diff_raw_all = np.abs(diff_raw_all)
    # Histogram B (SDEM−LDEM vs. slope_pix_all):
    H_pix = hist2d_norm_by_column(
        slope_pix_all,
        diff_raw_all,
        bins=[slope_edges, diff_edges],
        density=False
    )

    # Convert bin‐edges to bin‐centers for plotting:
    slope_centers  = (slope_edges[:-1] + slope_edges[1:]) / 2.0
    diff_centers   = (diff_edges[:-1]  + diff_edges[1:]) / 2.0

    # ─── 4A) COMPUTE MEDIAN & IQR FOR EACH SLOPE‐BIN ───────────────────────────
    # For the PC_vs_SDEM case:
    #   We already have arrays slope_at_pc, pc_vs_sdem of equal length Npoints.
    #   Use np.digitize to assign each point to a slope‐bin index in [1..slope_bins].
    idx_pc = np.digitize(slope_at_pc, bins=slope_edges)  # length = Npoints
    med_pc = np.full(slope_bins, np.nan)
    q1_pc  = np.full(slope_bins, np.nan)
    q3_pc  = np.full(slope_bins, np.nan)

    for i in range(1, slope_bins + 1):
        mask = (idx_pc == i)
        if np.any(mask):
            diffs_in_bin = pc_vs_sdem[mask]
            med_pc[i-1] = np.nanpercentile(diffs_in_bin, 50)
            q1_pc[i-1]  = np.nanpercentile(diffs_in_bin, 25)
            q3_pc[i-1]  = np.nanpercentile(diffs_in_bin, 75)

    # For the pixel‐wise SDEM−LDEM case:
    idx_pix = np.digitize(slope_pix_all, bins=slope_edges)
    med_pix = np.full(slope_bins, np.nan)
    q1_pix  = np.full(slope_bins, np.nan)
    q3_pix  = np.full(slope_bins, np.nan)

    for i in range(1, slope_bins + 1):
        mask = (idx_pix == i)
        if np.any(mask):
            diffs_in_bin = diff_raw_all[mask]
            med_pix[i-1] = np.nanpercentile(diffs_in_bin, 50)
            q1_pix[i-1]  = np.nanpercentile(diffs_in_bin, 25)
            q3_pix[i-1]  = np.nanpercentile(diffs_in_bin, 75)

    # ─── 5) PLOT HEATMAPS ──────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    # (A) PC_vs_SDEM 2D histogram
    H_pc_positive = H_pc.copy()
    H_pc_positive[H_pc_positive == 0] = 1e-12 # mask out zeros
    im1 = ax1.imshow(
        H_pc_positive.T,  # transpose so x=slope, y=delta
        origin='lower',
        aspect='auto',
        extent=[slope_min, slope_max, diff_min, diff_max],
        cmap='viridis',
        norm=LogNorm(vmin=1e-3, vmax=H_pc_positive.max())
    )
    ax1.set_title("2D Histogram: (PC_z − SDEM_z) vs. Slope")
    ax1.set_xlabel("Slope (degrees)")
    ax1.set_ylabel("PC_z − SDEM_z (m)")
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label("Count", rotation=270, labelpad=15)

    # Overlay median (white line) and IQR (dashed for Q1 & Q3) on ax1:
    ax1.plot(slope_centers, med_pc, color='white', linewidth=2, label='Median')
    ax1.plot(slope_centers, q1_pc, color='white', linestyle='--', linewidth=1, label='25/75%')
    ax1.plot(slope_centers, q3_pc, color='white', linestyle='--', linewidth=1)

    # (B) Pixel‐wise SDEM−LDEM 2D histogram
    H_pix_positive = H_pix.copy()
    H_pix_positive[H_pix_positive == 0] = 1e-12
    im2 = ax2.imshow(
        H_pix_positive.T,
        origin='lower',
        aspect='auto',
        extent=[slope_min, slope_max, diff_min, diff_max],
        cmap='plasma',
        norm=LogNorm(vmin=1.e-3, vmax=H_pix_positive.max())
    )
    ax2.set_title("2D Histogram: (SDEM − LDEM) vs. Slope")
    ax2.set_xlabel("Slope (degrees)")
    # ax2.set_ylabel("…")  # shared y‐label so no need to set again
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label("Count", rotation=270, labelpad=15)

    # Overlay median & IQR on ax2:
    ax2.plot(slope_centers, med_pix, color='white', linewidth=2)
    ax2.plot(slope_centers, q1_pix, color='white', linestyle='--', linewidth=1)
    ax2.plot(slope_centers, q3_pix, color='white', linestyle='--', linewidth=1)

    # Add a legend for the first axes (ax1):
    ax1.legend(
        handles=[
            plt.Line2D([], [], color='white', linewidth=2, label='Median'),
            plt.Line2D([], [], color='white', linestyle='--', linewidth=1, label='25/75%')
        ],
        loc='upper left',
        fontsize=10,
        framealpha=0.7
    )

    plt.suptitle("Height‐Difference vs. Slope\n"
                 "– White = median; dashed = 25th/75th percentiles",
                 fontsize=14)
    plt.tight_layout(rect=[0,0,1,0.92])

    out_png = os.path.join(pdir, "all_sites_diff_vs_slope_with_quantiles.png")
    plt.savefig(out_png, dpi=300)
    print(f"Saved combined 2D histograms (+ quantiles) to {out_png}\n")

    plt.show()
