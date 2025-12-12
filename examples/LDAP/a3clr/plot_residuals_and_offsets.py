#!/usr/bin/env python3
"""
plot_residuals_and_offsets.py

For each tile under a given top‐level directory, this script:

1) Reads “run‐initial_residuals_stats.txt” and “run‐final_residuals_stats.txt”,
   extracts the per‐image median reprojection error, and accumulates all
   median‐errors (initial vs final) across tiles. Then it plots two overlaid
   histograms of those medians (initial vs final) so you can see how the
   distribution “tightened up” after bundle adjustment.

2) Reads “ba_iter0/run‐mapproj_match_offsets.txt” (pointwise offsets) for each
   tile, and samples a pre‐computed slope map (“slope.tif”) at each (lon,lat).
   Then it builds a 2D histogram of (mapproj_offset vs slope) across all tiles,
   and overlays the median and 25%/75%‐percentile curves on top.

Usage:
    python plot_residuals_and_offsets.py /path/to/pdir
"""
import io
import os
import sys
import glob

import numpy as np
import pandas as pd
import pyproj
import xarray as xr
import rioxarray
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from rasterio.enums import Resampling
import geopandas as gpd
from shapely.geometry import Point

lonlat_crs = "+proj=lonlat +units=m +a=1737.4e3 +b=1737.4e3 +no_defs"

def read_per_image_match_stats(txt_path):
    """
    Read the first (per‐image) block of a run-mapproj_match_offset_stats.txt file,
    stopping as soon as we hit the "# left_image" header of the second block.

    Returns a DataFrame with columns:
      ['image_name','p25','p50','p75','p85','p95','count']
    """
    cleaned = []
    with open(txt_path, 'r') as f:
        for raw in f:
            line = raw.strip()
            # Stop when we see the second‐block header
            if line.startswith('# left_image'):
                break

            # Skip comment lines or blank lines
            if not line or line.startswith('#'):
                continue

            # Handle line‐wrapping: each record starts with "/"
            if line.startswith('/'):
                cleaned.append(line)
            else:
                # continuation of the previous line
                cleaned[-1] += ' ' + line

    # Now `cleaned` holds one logical record per element:
    # "/path/to/image.cub 2.4608977 4.0136995 5.4911509 6.231801 7.4255605 68306"
    buf = io.StringIO("\n".join(cleaned))

    # Load into pandas: whitespace-delimited, no header, 7 columns
    df = pd.read_csv(
        buf,
        sep=r'\s+',
        header=None,
        names=['image_name','p25','p50','p75','p85','p95','count'],
        engine='python'
    )
    return df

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

def parse_residuals_stats(txt_path):
    """
    Given a path to run-*_residuals_stats.txt, read all lines that are
    not comments, split by comma, and extract the “median” column
    (third column is “mean”, fourth is “median”, fifth is “count”? Actually:
       # Image, mean, median, count
    So index 2 = median). Return a list of median values (floats), one per line.
    """
    medians = []
    with open(txt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = [p.strip() for p in line.split(',')]
            # parts = [ image_path, mean, median, count ]
            if len(parts) < 4:
                continue
            try:
                median_val = float(parts[2])
                medians.append(median_val)
            except ValueError:
                continue
    return medians


def read_mapproj_offsets(txt_path):
    """
    Given a path to ba_iter0/run-mapproj_match_offsets.txt, read the CSV‐style
    lines (skip comments). Each data line has:
      lon, lat, height, mapproj_ip_dist_meters

    Return four 1D numpy arrays: lons, lats, heights, offsets.
    """
    lons = []
    lats = []
    offsets = []
    with open(txt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = [p.strip() for p in line.split(',')]
            # parts = [lon, lat, height, offset]
            if len(parts) < 4:
                continue
            try:
                lon = float(parts[0])
                lat = float(parts[1])
                off = float(parts[3])
            except ValueError:
                continue
            lons.append(lon)
            lats.append(lat)
            offsets.append(off)
    return np.array(lons), np.array(lats), np.array(offsets)


def sample_slope_at_points(da_slope, xs, ys):
    if da_slope.coords["x"][1] < da_slope.coords["x"][0]:
        da_slope = da_slope.sortby("x")
    if da_slope.coords["y"][1] < da_slope.coords["y"][0]:
        da_slope = da_slope.sortby("y")
    da_x = xr.DataArray(xs, dims="points")
    da_y = xr.DataArray(ys, dims="points")
    da_samples = da_slope.sel(x=da_x, y=da_y, method="nearest")
    return da_samples.values


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python plot_residuals_and_offsets.py /path/to/pdir")
        # pdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/"
        pdir = "/home/sberton2/nobackup/RING/code/sfs_helper/examples/sfs/Mercury/MSP/proc/"
    else:
        pdir = sys.argv[1]

    if not os.path.isdir(pdir):
        raise FileNotFoundError(f"Directory not found: {pdir}")

    # ─── 1) Locate all tile_* subdirectories ─────────────────────────────────────
    tile_dirs = sorted(glob.glob(os.path.join(pdir, "tile_0")))
    if not tile_dirs:
        raise RuntimeError(f"No subfolders matching 'tile_*' under {pdir}")

    # Accumulators for residual‐stats:
    all_initial_medians = []
    all_final_medians   = []

    # Accumulators for mapproj_offset vs slope:
    all_offsets = []
    all_slopes  = []

    all_medians = []
    all_mapproj_offs = []

    # ─── 2) Loop over each tile ───────────────────────────────────────────────────
    for tile_path in tile_dirs[:]:
        tile_name = os.path.basename(tile_path)
        print(f"Processing {tile_name} ...")

        # 2A) Read initial residuals stats
        init_txt = os.path.join(tile_path, "ba_iter0", "run-initial_residuals_stats.txt")
        if os.path.isfile(init_txt):
            init_meds = parse_residuals_stats(init_txt)
            all_initial_medians.extend(init_meds)
            print(f"  • Found {len(init_meds)} initial medians")
        else:
            print(f"  × Missing {init_txt}")

        # 2B) Read final residuals stats
        final_txt = os.path.join(tile_path, "ba_iter0", "run-final_residuals_stats.txt")
        if os.path.isfile(final_txt):
            final_meds = parse_residuals_stats(final_txt)
            all_final_medians.extend(final_meds)
            print(f"  • Found {len(final_meds)} final medians")
        else:
            print(f"  × Missing {final_txt}")

        # 2C) Read mapproj offsets (pointwise) and sample slope
        offsets_txt = os.path.join(tile_path, "ba_iter0", "run-mapproj_match_offsets.txt")

        try:
            slope_tif = os.path.join(tile_path, "sel_0", "products", f"A3{int(tile_name.split('_')[-1]):02}_GLDSLOP_001.tif")
        except:
            print(f"Weird tile_id: {tile_name}. Skip.")
            continue

        if False and os.path.isfile(offsets_txt) and os.path.isfile(slope_tif):
            # 1) Read the offsets file
            df = pd.read_csv(offsets_txt, comment='#')
            df.columns = ['lons', 'lats', 'height_above_datum', 'offs']
            # lons, lats, offs = read_mapproj_offsets(offsets_txt)

            # 3) Open slope map
            da_slope = xr.open_dataarray(slope_tif).squeeze()
            slope_crs = da_slope.rio.crs

            # 3) Build a pyproj Transformer
            transformer = pyproj.Transformer.from_crs(lonlat_crs, slope_crs, always_xy=True)

            # 4) Reproject all 22 million points at once into (x_reproj, y_reproj):
            xs_reproj, ys_reproj = transformer.transform(df.lons.values, df.lats.values)

            # 6) Sample slope at those (x_reproj, y_reproj)
            sampled_slopes = sample_slope_at_points(da_slope, xs_reproj, ys_reproj)

            # Append only those offsets/slopes that are finite
            mask = np.isfinite(df.offs) & np.isfinite(sampled_slopes)
            all_offsets.extend(df.offs[mask])
            all_slopes.extend(sampled_slopes[mask])
            print(f"  • Processed {mask.sum()} offsets/slopes")
        else:
            print(f"  × Missing offsets TXT or slope TIFF for {tile_name}")

        # 2D)
        offsets_txt = os.path.join(tile_path, "ba_iter0", "run-triangulation_offsets.txt")
        if not os.path.isfile(offsets_txt):
            print(f"  × Missing {offsets_txt}")
            continue

        # 1) Read the offsets file
        df = pd.read_csv(offsets_txt, comment='#', sep='\s+')
        df.columns = ['Image', 'mean', 'median', 'count']
        triang_median = df['median'].median()
        print(f"  • Processed {len(df)} triangulated offsets: median = {triang_median}")
        all_medians.append(df['median'].values - triang_median) # could weight by count

        # 2E)
        mapproj_stats_path = os.path.join(tile_path, "ba_iter0", "run-mapproj_match_offset_stats.txt")
        df = read_per_image_match_stats(mapproj_stats_path)
        df['tile'] = int(tile_name.split('_')[-1])
        all_mapproj_offs.append(df)

    # Convert to numpy arrays
    rmin, rmax = np.nanpercentile(all_initial_medians, [2, 98])
    all_initial_medians = np.clip(all_initial_medians, rmin, rmax)
    rmin, rmax = np.nanpercentile(all_final_medians, [2, 98])
    all_final_medians   = np.clip(all_final_medians, rmin, rmax)
    all_offsets         = np.array(all_offsets)
    all_slopes          = np.array(all_slopes)

    print("\n=== Total counts across all tiles ===")
    print(f"Initial‐residual medians: {all_initial_medians.size}")
    print(f"Final‐residual medians:   {all_final_medians.size}")
    print(f"Mapproj‐offset points:    {all_offsets.size}\n")

    # ─── 3) PLOT OVERLAID HISTOGRAM OF INITIAL vs FINAL MEDIANS ───────────────────
    fig, ax1 = plt.subplots(figsize=(7, 5))

    # 1) Plot the INITIAL medians on the *bottom* x‐axis
    bins_init = np.linspace(0, 30, 40)
    ax1.hist(
        all_initial_medians,
        bins=bins_init,
        color="C1",
        alpha=0.5,
        label=f"Initial (N={all_initial_medians.size})"
    )
    ax1.set_xlim(0, 30)
    ax1.set_xlabel("Initial median reprojection error (pixels)")
    ax1.set_ylabel("Count")

    median_i, std_i = np.nanmedian(all_initial_medians), np.nanstd(all_initial_medians)
    ax1.axvline(median_i, color="C1", linestyle="--",
                label=f"Init μ={median_i:.2f}, σ={std_i:.2f}")

    # Color the bottom spine and ticks orange
    ax1.spines["bottom"].set_color("C1")
    ax1.xaxis.set_tick_params(color="C1", labelcolor="C1")
    # ax1.yaxis.set_tick_params(color="C1")  # counts axis – optional

    # 2) Create a second x‐axis on *top* for the FINAL medians
    ax2 = ax1.twiny()

    bins_final = np.linspace(0, 1, 40)
    ax2.hist(
        all_final_medians,
        bins=bins_final,
        color="C2",
        alpha=0.5,
        label=f"Final   (N={all_final_medians.size})"
    )
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("Final median reprojection error (pixels)")

    median_f, std_f = np.nanmedian(all_final_medians), np.nanstd(all_final_medians)
    # Note: for ax2, vlines must be drawn in ax2’s coordinate system
    ax2.axvline(median_f, color="C2", linestyle="--",
                label=f"Final μ={median_f:.2f}, σ={std_f:.2f}")

    # Color the top spine and ticks green
    ax2.spines["top"].set_color("C2")
    ax2.xaxis.set_tick_params(color="C2", labelcolor="C2")

    # 3) Combine legends from both axes
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               loc="upper right", fontsize=9, framealpha=0.7)

    plt.title("Initial vs Final Median Reprojection Errors")
    plt.tight_layout()
    plt.show()

    # ─── 4) PLOT 2D HISTOGRAM OF (Offset vs Slope) WITH QUANTILES ───────────────
    if all_offsets.size == 0:
        print("No offset‐vs‐slope data to plot.")
        # sys.exit(0)
    else:
        # Define bins
        slope_min, slope_max = np.nanmin(all_slopes), np.nanmax(all_slopes)
        off_min, off_max     = np.nanmin(all_offsets), 10 # np.nanmax(all_offsets)

        # Clamp slope from 0° to 90° if necessary:
        slope_min, slope_max = max(0.0, slope_min), min(30.0, slope_max)

        # Choose 50 bins in each dimension (adjust as needed)
        N_slope_bins = 50
        N_off_bins   = 50

        slope_edges = np.linspace(slope_min, slope_max, N_slope_bins + 1)
        off_edges   = np.linspace(off_min, off_max, N_off_bins + 1)

        # Build 2D histogram (counts)
        H = hist2d_norm_by_column(
            all_slopes,
            all_offsets,
            bins=[slope_edges, off_edges],
            density=False
        )

        # Convert edges→centers
        off_centers = (off_edges[:-1] + off_edges[1:]) / 2.0
        slope_centers = (slope_edges[:-1] + slope_edges[1:]) / 2.0

        # 4A) Compute median & IQR of offset for each slope‐bin:
        idx_s = np.digitize(all_slopes, bins=slope_edges)  # each slope into bin index [1..N_slope_bins]

        med_offset = np.full(N_slope_bins, np.nan)
        q1_offset  = np.full(N_slope_bins, np.nan)
        q3_offset  = np.full(N_slope_bins, np.nan)

        for i in range(1, N_slope_bins + 1):
            mask_i = (idx_s == i)
            if np.any(mask_i):
                vals = all_offsets[mask_i]
                med_offset[i-1] = np.nanpercentile(vals, 50)
                q1_offset[i-1]  = np.nanpercentile(vals, 25)
                q3_offset[i-1]  = np.nanpercentile(vals, 75)

        # 4B) Mask zero‐count bins & set up LogNorm
        H_masked = np.ma.masked_less_equal(H, 0)
        if H_masked.count() > 0:
            vmin = H_masked.min()
            vmax = H_masked.max()
            norm = LogNorm(vmin=vmin, vmax=vmax)
        else:
            norm = None

        # 4C) Plot
        fig, ax = plt.subplots(figsize=(8, 6))

        im = ax.imshow(
            H_masked.T,
            origin='lower',
            aspect='auto',
            extent=[slope_min, slope_max, off_min, off_max],
            cmap='viridis',
            norm=norm
        )
        ax.set_title("2D Histogram: Mapproj Offset vs. Slope (All Tiles)")
        ax.set_ylabel("Mapproj Offset (meters)")
        ax.set_xlabel("Slope (degrees)")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Count", rotation=270, labelpad=15)

        # Overlay median (white solid) and IQR (white dashed) on top
        ax.plot(slope_centers, med_offset, color='white', linewidth=2, label='Median')
        ax.plot(slope_centers, q1_offset, color='white', linestyle='--', linewidth=1, label='25/75%')
        ax.plot(slope_centers, q3_offset, color='white', linestyle='--', linewidth=1)

        ax.legend(loc='upper right', fontsize=9, framealpha=0.7)
        plt.tight_layout()
        out2 = os.path.join(pdir, "offset_vs_slope_2d_hist.png")
        plt.savefig(out2, dpi=300)
        print(f"Saved 2D histogram to {out2}")
        plt.show()

    # 4d)
    all_medians = np.concatenate(all_medians)
    print(all_medians)
    all_medians = all_medians.ravel()
    rmin, rmax = np.nanpercentile(all_medians, [2, 98])
    all_medians = np.clip(all_medians, rmin, rmax)

    print(f"\nTotal images processed: {all_medians.size}")
    print(f"Median of medians = {np.nanmedian(all_medians):.2f} m,  std = {np.nanstd(all_medians):.2f} m")

    # 2) Plot histogram of all median offsets
    plt.figure(figsize=(7,5))
    n_bins =  30  # adjust as desired
    bins = np.linspace(all_medians.min(), all_medians.max(), n_bins + 1)

    plt.hist(
        all_medians,
        bins=n_bins,
        density=False,
        color="C3",
        alpha=0.7,
        edgecolor="k"
    )

    # Add vertical lines at 25th, 50th, 75th percentiles
    p25 = np.nanpercentile(all_medians, 25)
    p50 = np.nanpercentile(all_medians, 50)
    p75 = np.nanpercentile(all_medians, 75)

    plt.axvline(p25, color="white", linestyle="--", linewidth=1.5, label=f"25% = {p25:.1f} m")
    plt.axvline(p50, color="white", linestyle="-",  linewidth=2,   label=f"50% = {p50:.1f} m")
    plt.axvline(p75, color="white", linestyle="--", linewidth=1.5, label=f"75% = {p75:.1f} m")

    plt.xlabel("Per‐image median offset (meters)")
    plt.ylabel("Count of images")
    plt.title("Histogram of Triangulated Offsets Across All Tiles")
    plt.legend(loc="upper right", fontsize=9, framealpha=0.7)
    plt.tight_layout()

    out_png = os.path.join(pdir, "triangulated_offsets_median_hist.png")
    plt.savefig(out_png, dpi=300)
    print(f"Saved histogram to {out_png}")
    plt.show()

    #     2E)
    df_all = pd.concat(all_mapproj_offs, ignore_index=True)

    # Now df_all has columns: image_name, p25, p50, p75, p85, p95, count, tile

    # Print median of the 85th percentile for each tile:
    med85 = df_all.groupby('tile')['p85'].median()
    print("Tile   median(85%)")
    print(med85.to_string())

    # Plot the distribution of, say, the 50th‐percentile distances across all images:
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.hist(df_all['p50'], bins=50, color='C0', alpha=0.7, label='p50') #, range=[0,2])
    ax.hist(df_all['p85'], bins=50, color='C1', alpha=0.7, label='p85') #, range=[0,3])
    ax.hist(df_all['p95'], bins=50, color='C2', alpha=0.7, label='p95') #, range=[0,4])
    plt.xlabel("median percentile match distance (meters)")
    plt.ylabel("Number of images")
    plt.title("Distribution of mapprojected residuals (per image)")

    # plt.axvline(1.8, color="C1", linestyle="--", linewidth=1.5, label=f"threshold = {1.8:.1f} m")

    plt.legend()
    plt.tight_layout()
    plt.show()
