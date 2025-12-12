#!/usr/bin/env python3
import os
import glob
import numpy as np
import pandas as pd
import xarray as xr
import rioxarray
import matplotlib.pyplot as plt

def read_1d_from_tif(tif_path):
    """
    Open a single‐band GeoTIFF as an xarray.DataArray, flatten out all non‐NaN values,
    and return as a 1D NumPy array. If the file is missing, return an empty array.
    """
    if not os.path.isfile(tif_path):
        return np.array([], dtype=float)
    da = xr.open_dataarray(tif_path, engine="rasterio").squeeze()
    arr = da.values.ravel()
    return arr[~np.isnan(arr)]

def stats(arr):
    if arr.size == 0:
        return (np.nan, np.nan, np.nan)
    return (
        float(np.nanmean(arr)),
        float(np.nanmedian(arr)),
        float(np.nanstd(arr))
    )

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python aggregate_all_sites.py /path/to/pdir")
        # sys.exit(1)
        pdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/"
    else:
        pdir = sys.argv[1]
    if not os.path.isdir(pdir):
        raise FileNotFoundError(f"Directory not found: {pdir}")

    # ─── 1) FIND ALL tile_* SUBFOLDERS ─────────────────────────────────────────────
    tile_dirs = sorted(glob.glob(os.path.join(pdir, "tile_*")))
    if not tile_dirs:
        raise RuntimeError(f"No folders matching 'tile_*' found under {pdir}")

    # Prepare accumulators
    all_delta      = []
    all_diff_raw   = []
    all_diff_pos   = []
    all_diff_zero  = []

    # ─── 2) LOOP OVER EACH TILE_xxx ────────────────────────────────────────────────
    for tile_path in tile_dirs[:]:
        tile_id = os.path.basename(tile_path)
        print(f"Processing {tile_id} ...")

        # 2A) Read the per‐tile CSV (pointcloud_vs_sdem_diff.csv)
        csv_path = os.path.join(tile_path, "pointcloud_vs_sdem_diff.csv")
        if os.path.isfile(csv_path):
            df = pd.read_csv(csv_path)
            if "delta_z" not in df.columns:
                raise RuntimeError(f"   ➔ 'delta_z' column not in {csv_path}")
            tile_delta = df["delta_z"].values
            all_delta.append(tile_delta)
            print(f"   - Loaded {tile_delta.size} point‐cloud deltas")
        else:
            print(f"   × Missing CSV: {csv_path}. Skipping PC‐vs‐SDEM for this tile.")
            continue
            # we simply append nothing

        # 2B) Read the three difference rasters if they exist:
        tif_raw   = os.path.join(tile_path, "sfsdem_minus_ldem.tif")
        tif_pos   = os.path.join(tile_path, "sfsdem_minus_ldem_ldec_pos.tif")
        tif_zero  = os.path.join(tile_path, "sfsdem_minus_ldem_ldec_zero.tif")

        tile_diff_raw   = read_1d_from_tif(tif_raw)
        tile_diff_pos   = read_1d_from_tif(tif_pos)
        tile_diff_zero  = read_1d_from_tif(tif_zero)

        mean_d, median_d, std_d = stats(np.abs(tile_delta))
        mean_r, median_r, std_r = stats(np.abs(tile_diff_raw))
        mean_p, median_p, std_p = stats(np.abs(tile_diff_pos))
        mean_z, median_z, std_z = stats(np.abs(tile_diff_zero))
        print(f"\n###### STATISTICS FOR REGION#{tile_id}######")
        print(f"PC‐vs‐SDEM:       mean={mean_d:.3f}, median={median_d:.3f}, std={std_d:.3f}")
        print(f"SDEM−LDEM (raw)   mean={mean_r:.3f}, median={median_r:.3f}, std={std_r:.3f}")
        print(f"SDEM−LDEM (LDEC>0) mean={mean_p:.3f}, median={median_p:.3f}, std={std_p:.3f}")
        print(f"SDEM−LDEM (LDEC=0) mean={mean_z:.3f}, median={median_z:.3f}, std={std_z:.3f}\n")

        all_diff_raw.append(tile_diff_raw)
        all_diff_pos.append(tile_diff_pos)
        all_diff_zero.append(tile_diff_zero)

        print(f"   - Loaded {tile_diff_raw.size} raw‐pixel diffs")
        print(f"   - Loaded {tile_diff_pos.size} diffs inside LDEC>0")
        print(f"   - Loaded {tile_diff_zero.size} diffs where LDEC=0")

    # ─── 3) CONCATENATE INTO SINGLE 1D ARRAYS ───────────────────────────────────────
    if all_delta:
        all_delta = np.abs(np.concatenate(all_delta))
    else:
        all_delta = np.array([], dtype=float)

    if all_diff_raw:
        all_diff_raw = np.abs(np.concatenate(all_diff_raw))
    else:
        all_diff_raw = np.array([], dtype=float)

    if all_diff_pos:
        all_diff_pos = np.abs(np.concatenate(all_diff_pos))
    else:
        all_diff_pos = np.array([], dtype=float)

    if all_diff_zero:
        all_diff_zero = np.abs(np.concatenate(all_diff_zero))
    else:
        all_diff_zero = np.array([], dtype=float)

    print("\n###### AGGREGATED COUNTS ######")
    print(f"PC‐vs‐SDEM deltas:        {all_delta.size}")
    print(f"SDEM−LDEM (all pixels): {all_diff_raw.size}")
    print(f"SDEM−LDEM (inside LDEC>0): {all_diff_pos.size}")
    print(f"SDEM−LDEM (LDEC=0):       {all_diff_zero.size}\n")

    # ─── 4) COMPUTE GLOBAL SUMMARY STATISTICS ─────────────────────────────────────
    mean_d, median_d, std_d       = stats(all_delta)
    mean_r, median_r, std_r       = stats(all_diff_raw)
    mean_p, median_p, std_p       = stats(all_diff_pos)
    mean_z, median_z, std_z       = stats(all_diff_zero)

    print("#### GLOBAL STATISTICS ####")
    print(f"PC‐vs‐SDEM:       mean={mean_d:.3f}, median={median_d:.3f}, std={std_d:.3f}")
    print(f"SDEM−LDEM (raw)   mean={mean_r:.3f}, median={median_r:.3f}, std={std_r:.3f}")
    print(f"SDEM−LDEM (LDEC>0) mean={mean_p:.3f}, median={median_p:.3f}, std={std_p:.3f}")
    print(f"SDEM−LDEM (LDEC=0) mean={mean_z:.3f}, median={median_z:.3f}, std={std_z:.3f}\n")

    # ─── 5) PLOT AGGREGATED HISTOGRAMS ─────────────────────────────────────────────
    plt.figure(figsize=(8, 5))

    # Choose an x‐axis window that covers ± a few sigma.
    # You could also compute combined min/max, but here we pick ±10 m for clarity
    x_min, x_max = 0, 4
    n_bins       = 60
    bin_edges    = np.linspace(x_min, x_max, n_bins + 1)

    # (B) SDEM − LDEM (raw pixels)
    plt.hist(
        all_diff_raw,
        bins=bin_edges,
        density=True,
        alpha=1,
        color="C1",
        label=f"SDEM − LDEM (all)\n(μ={mean_r:.2f}, σ={std_r:.2f})"
    )

    # (A) PC_z − SDEM_z
    plt.hist(
        all_delta,
        bins=bin_edges,
        density=True,
        alpha=0.86,
        color="C0",
        label=f"PC_z − SDEM_z\n(μ={mean_d:.2f}, σ={std_d:.2f})"
    )

    #
    # # (C) SDEM − LDEM (inside LDEC>0)
    # plt.hist(
    #     all_diff_pos,
    #     bins=bin_edges,
    #     density=True,
    #     alpha=0.5,
    #     color="C2",
    #     label=f"SDEM − LDEM (LDEC>0)\n(μ={mean_p:.2f}, σ={std_p:.2f})"
    # )

    # # (D) SDEM − LDEM (LDEC=0)
    # plt.hist(
    #     all_diff_zero,
    #     bins=bin_edges,
    #     density=True,
    #     alpha=0.5,
    #     color="C3",
    #     label=f"SDEM − LDEM (LDEC=0)\n(μ={mean_z:.2f}, σ={std_z:.2f})"
    # )

    # Draw vertical lines at each mean
    if not np.isnan(mean_d):
        plt.axvline(mean_d, color="C0", linestyle="--", linewidth=1)
    if not np.isnan(mean_r):
        plt.axvline(mean_r, color="C1", linestyle="--", linewidth=1)
    # if not np.isnan(mean_p):
    #     plt.axvline(mean_p, color="C2", linestyle="--", linewidth=1)
    # if not np.isnan(mean_z):
    #     plt.axvline(mean_z, color="C3", linestyle="--", linewidth=1)

    plt.xlim(x_min, x_max)
    plt.xlabel("Elevation difference (meters)")
    plt.ylabel("Density")
    # plt.title("Aggregated Histogram — ALL TILES\n"
    #           "PC_z–SDEM_z; SDEM–LDEM (raw/inside LDEC/outside LDEC)")

    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.xlabel("Elevation difference (meters)", fontsize=12)
    plt.ylabel("Density", fontsize=12)

    plt.legend(loc="upper right", fontsize=9, framealpha=0.7)
    plt.tight_layout()

    # Save the figure
    out_png = os.path.join(pdir, "ALL_sites_aggregated_histogram.png")
    plt.savefig(out_png, dpi=300)
    out_svg = os.path.join(pdir, "ALL_sites_aggregated_histogram.svg")
    plt.savefig(out_svg)
    print(f"Saved combined histogram to {out_png}")

    plt.show()
