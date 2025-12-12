import os
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
import rioxarray
from rasterio.enums import Resampling
import matplotlib.pyplot as plt

for tileid in np.arange(0, 13):

    # ─── 1) PATHS ───────────────────────────────────────────────────────────────────
    pdir            = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/"
    psr_path       = os.path.join(pdir, f"tile_{tileid}", "sel_0", "products", f"A3{tileid:02}_GLDMASK_001.tif")
    sdem_path       = os.path.join(pdir, f"tile_{tileid}", "sel_0", "products", f"A3{tileid:02}_GLDELEV_001.tif")
    pointcloud_csv  = os.path.join(pdir, f"tile_{tileid}", "LDEM_80S_ADJ_XYZI_crop.parquet")
    ldem_path = os.path.join(pdir, f"tile_{tileid}", f"ldem_{tileid}_5mpp.tif")
    ldec_path = os.path.join(pdir, "LDEC_83S_10MPP_ADJ.TIF")

    # ─── 2) OPEN SDEM AND MASK FOR PSRs ──────────────────────────────────────────────────
    da_sdem = xr.open_dataarray(sdem_path).squeeze()
    crs = da_sdem.rio.crs
    da_psr = xr.open_dataarray(psr_path).squeeze()
    mask = da_psr > 1
    da_sdem = xr.where(mask > 0, da_sdem, np.nan)
    da_sdem.rio.write_crs(crs, inplace=True)

    # ─── 3) LOAD POINT‐CLOUD CSV ────────────────────────────────────────────────────
    df = pd.read_parquet(pointcloud_csv)
    if not {"X","Y","Z"}.issubset(df.columns):
        raise RuntimeError("pointcloud.csv must contain columns: x_km, y_km, z")

    # exit()

    # ─── 4) CONVERT POINT‐CLOUD (km → m) ─────────────────────────────────────────────
    # Multiply x_km, y_km by 1000 to get meters in the same stereo CRS
    xs_m = df["X"].values
    ys_m = df["Y"].values
    zs   = df["Z"].values           # assume z is already in meters or consistent units

    # Build coordinate tuples for sampling
    coords = list(zip(xs_m, ys_m))

    # ─── 5) SAMPLE SDEM AT (x_m, y_m) ────────────────────────────────────────────────
    # Use bilinear so we get a smooth interpolation if points fall between pixels
    # Check coordinate ordering; if “x” or “y” is descending, reorder:
    if da_sdem.coords["x"][1] < da_sdem.coords["x"][0]:
        da_sdem = da_sdem.sortby("x")
    if da_sdem.coords["y"][1] < da_sdem.coords["y"][0]:
        da_sdem = da_sdem.sortby("y")

    # Now call sel with method="nearest". This returns a 1D DataArray of length = len(xs_m).
    da_samples = da_sdem.sel(
        x = xr.DataArray(xs_m), #, dims="points"),
        y = xr.DataArray(ys_m), #, dims="points"),
        method = "nearest"
    )

    # da_samples is a DataArray with dims ("points",) and shape = (Npoints,).
    # Each element is the DEM’s (nearest‐neighbor) value at the given (x,y).
    sdem_vals = da_samples.values  # as a 1D NumPy array

    # ─── 6) COMPUTE DIFFERENCE point_z – SDEM_z ─────────────────────────────────────
    delta = zs - sdem_vals

    # Attach back to DataFrame (optional)
    df["sdem_interp_z"] = sdem_vals
    df["delta_z"]       = delta
    out_csv = os.path.join(pdir, f"tile_{tileid}", "pointcloud_vs_sdem_diff.csv")
    df.to_csv(out_csv, index=False)
    print(f"Wrote differences for tile #{tileid} to {out_csv}")

    # ─── 7) QUICK STATS & HISTOGRAM ─────────────────────────────────────────────────
    count = sum(~np.isnan(delta))
    mean_diff = np.nanmean(delta)
    median_diff = np.nanmedian(delta)
    std_diff  = np.nanstd(delta)
    print(f"SDEM vs PC (z_pc − z_sdem, {count}): mean={mean_diff:.3f}, median={median_diff:.3f}, std={std_diff:.3f}")

    # ─── A) LOAD/VERIFY LDEM & LDEC ────────────────────────────────────────────────
    # 1) Open LDEM (must be same CRS/grid as SDEM) and MASK with PSRs
    da_ldem = xr.open_dataarray(ldem_path).squeeze()
    crs = da_ldem.rio.crs
    da_ldem = xr.where(mask > 0, da_ldem, np.nan)
    da_ldem.rio.write_crs(crs, inplace=True)

    # 2) Open LDEC mask (same CRS/grid as SDEM too)
    da_ldec = xr.open_dataarray(ldec_path).squeeze()
    minx, miny, maxx, maxy = da_ldem.rio.bounds()
    da_ldec = da_ldec.rio.clip_box(minx, miny, maxx, maxy)
    da_ldec = da_ldec.rio.reproject_match(da_ldem, resampling=Resampling.nearest)

    # ─── B) COMPUTE RAW DIFFERENCE (SDEM − LDEM) ────────────────────────────────────
    da_diff = da_sdem - da_ldem
    # Now da_diff is an xarray.DataArray (“y”×“x”) of the raw elevation difference.
    count = sum(~np.isnan(da_diff.values.ravel()))
    mean_diff = np.nanmean(da_diff)
    median_diff = np.nanmedian(da_diff)
    std_diff  = np.nanstd(da_diff)
    print(f"SDEM vs LDEM ({count}): mean={mean_diff:.3f}, median={median_diff:.3f}, std={std_diff:.3f}")

    # ─── C) MASK THAT DIFFERENCE BY (LDEC > 0) ───────────────────────────────────────
    mask_pos = (da_ldec > 0)   # True wherever ldec>0
    da_diff_masked = da_diff.where(mask_pos)

    count = sum(~np.isnan(da_diff_masked.values.ravel()))
    mean_diff = np.nanmean(da_diff_masked)
    median_diff = np.nanmedian(da_diff_masked)
    std_diff  = np.nanstd(da_diff_masked)
    print(f"SDEM vs LDEM (ldec > 0, {count}): mean={mean_diff:.3f}, median={median_diff:.3f}, std={std_diff:.3f}")

    # Optionally, you could also look at “where ldec == 0”:
    da_diff_outside = da_diff.where(np.isnan(da_ldec))

    count = sum(~np.isnan(da_diff_outside.values.ravel()))
    mean_diff = np.nanmean(da_diff_outside)
    median_diff = np.nanmedian(da_diff_outside)
    std_diff  = np.nanstd(da_diff_outside)
    print(f"SDEM vs LDEM (ldec = 0, {count}) : mean={mean_diff:.3f}, median={median_diff:.3f}, std={std_diff:.3f}")

    # Flatten each into 1D NumPy arrays, dropping NaNs
    diff_raw_vals = da_diff.values.ravel()
    diff_raw_vals = diff_raw_vals[~np.isnan(diff_raw_vals)]

    diff_pos_vals = da_diff_masked.values.ravel()
    diff_pos_vals = diff_pos_vals[~np.isnan(diff_pos_vals)]

    diff_outside_vals = da_diff_outside.values.ravel()
    diff_outside_vals = diff_outside_vals[~np.isnan(diff_outside_vals)]

    # 1) Compute summary stats
    count_delta, mean_delta, std_delta = sum(~np.isnan(delta)), np.nanmean(delta), np.nanstd(delta)
    count_raw, mean_raw, std_raw = sum(~np.isnan(diff_raw_vals)), np.nanmean(diff_raw_vals), np.nanstd(diff_raw_vals)
    count_pos, mean_pos, std_pos = sum(~np.isnan(diff_pos_vals)), np.nanmean(diff_pos_vals), np.nanstd(diff_pos_vals)
    count_out, mean_out, std_out = sum(~np.isnan(diff_outside_vals)), np.nanmean(diff_outside_vals), np.nanstd(diff_outside_vals)

    # 2) Define a common bin range and edges
    #    We choose ±X meters around zero, based on combined min/max or a fixed window.
    #    For instance, let’s say we want to show differences from –10 m to +10 m:
    x_min, x_max = 0, 5
    n_bins = 100
    bin_edges = np.linspace(x_min, x_max, n_bins + 1)

    # ─── 3) PLOT OVER‐LAID HISTOGRAMS ────────────────────────────────────────────────
    plt.figure(figsize=(7, 5))

    # (A) PC_z – SDEM_z
    plt.hist(
        np.abs(delta),
        bins=bin_edges,
        density=True,
        alpha=0.5,
        color="C0",
        label=f"PC_z − SDEM_z\n {count_delta}\n(μ={mean_delta:.2f}, σ={std_delta:.2f})"
    )

    # (B) SDEM − LDEM (raw)
    plt.hist(
        np.abs(diff_raw_vals),
        bins=bin_edges,
        density=True,
        alpha=0.3,
        color="C1",
        label=f"SDEM − LDEM\n (raw, {count_raw})\n(μ={mean_raw:.2f}, σ={std_raw:.2f})"
    )

    # (C) SDEM − LDEM (LDEC > 0)
    plt.hist(
        np.abs(diff_pos_vals),
        bins=bin_edges,
        density=True,
        alpha=0.5,
        color="C2",
        label=f"SDEM − LDEM\n (LDEC > 0, {count_pos})\n(μ={mean_pos:.2f}, σ={std_pos:.2f})"
    )

    # (D) SDEM − LDEM (LDEC = 0)
    plt.hist(
        np.abs(diff_outside_vals),
        bins=bin_edges,
        density=True,
        alpha=0.5,
        color="C3",
        label=f"SDEM − LDEM\n (LDEC = 0, {count_out})\n(μ={mean_out:.2f}, σ={std_out:.2f})"
    )

    # 4) Draw vertical lines at each mean (optional, but helpful)
    plt.axvline(mean_delta, color="C0", linestyle="--", linewidth=1)
    plt.axvline(mean_raw, color="C1", linestyle="--", linewidth=1)
    plt.axvline(mean_pos, color="C2", linestyle="--", linewidth=1)
    plt.axvline(mean_out, color="C3", linestyle="--", linewidth=1)

    # 5) Set axis limits, labels, legend
    plt.xlim(x_min, x_max)
    plt.xlabel("Elevation difference (meters)")
    plt.ylabel("Density")
    plt.title(f"Histogram of Differences (#{tileid})\n"
              "PC_z–SDEM_z; SDEM–LDEM (raw/inside LDEC/outside LDEC)")

    # Increase font size for readability
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.xlabel("Elevation difference (meters)", fontsize=12)
    plt.ylabel("Density", fontsize=12)

    plt.legend(loc="upper right", fontsize=9, framealpha=0.7)
    plt.tight_layout()
    plt.show()

    # ─── D) SAVE THE RESULTS TO DISK (OPTIONAL) ─────────────────────────────────────
    da_diff.rio.to_raster(os.path.join(pdir, f"tile_{tileid}", "sfsdem_minus_ldem.tif"))
    da_diff_masked.rio.to_raster(os.path.join(pdir, f"tile_{tileid}", "sfsdem_minus_ldem_ldec_pos.tif"))
    da_diff_outside.rio.to_raster(os.path.join(pdir, f"tile_{tileid}", "sfsdem_minus_ldem_ldec_zero.tif"))

    # # ─── E) PLOT BOTH RAW & MASKED DIFFERENCES ─────────────────────────────────────
    #
    # fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 5))
    #
    # # (1) Raw difference
    # im1 = ax1.imshow(
    #     da_diff.values,
    #     origin="lower",
    #     cmap="RdBu_r",
    #     vmin=-np.nanpercentile(np.abs(da_diff), 95),
    #     vmax=np.nanpercentile(np.abs(da_diff), 95)
    # )
    # ax1.set_title("SDEM − LDEM (raw)")
    # ax1.set_xlabel("x (pixels)")
    # ax1.set_ylabel("y (pixels)")
    # plt.colorbar(im1, ax=ax1, shrink=0.7)
    #
    # # (2) Masked difference (only where ldec > 0)
    # #    Everything else is plotted as transparent
    # cmap2 = plt.cm.RdBu_r
    # cmap2.set_bad(color="lightgray")  # cells outside mask will be gray
    # im2 = ax2.imshow(
    #     da_diff_masked.values,
    #     origin="lower",
    #     cmap=cmap2,
    #     vmin=-np.nanpercentile(np.abs(da_diff_masked), 95),
    #     vmax=np.nanpercentile(np.abs(da_diff_masked), 95)
    # )
    # ax2.set_title("SDEM − LDEM (masked: ldec>0)")
    # ax2.set_xlabel("x (pixels)")
    # ax2.set_ylabel("y (pixels)")
    # plt.colorbar(im2, ax=ax2, shrink=0.7)
    #
    # # (1) Raw difference
    # im3 = ax3.imshow(
    #     da_diff_outside.values,
    #     origin="lower",
    #     cmap="RdBu_r",
    #     vmin=-np.nanpercentile(np.abs(da_diff), 95),
    #     vmax=np.nanpercentile(np.abs(da_diff), 95)
    # )
    # ax3.set_title("SDEM − LDEM (masked: ldec==0)")
    # ax3.set_xlabel("x (pixels)")
    # ax3.set_ylabel("y (pixels)")
    # plt.colorbar(im3, ax=ax3, shrink=0.7)
    #
    # plt.suptitle(f"Tile #{tileid}")
    #
    # plt.tight_layout()
    # plt.show()
