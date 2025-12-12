import math
import matplotlib.pyplot as plt
import rioxarray as rxr
import pyproj
import numpy as np
import os
import glob
import xarray as xr
import matplotlib.ticker as mticker
from rasterio._io import Resampling

lonlat_crs = "+proj=lonlat +units=m +a=1737.4e3 +b=1737.4e3 +no_defs"

pdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/"
dem_paths = []
sbc_path = []
for tileid in [3,5]: #np.arange(0, 1):
    sdem = glob.glob(os.path.join(pdir, f"tile_{tileid}", "sel_0", "coverage*", f"A3{tileid:02}_GLDOMOS_001.tif"))[0]
    dem_paths.append(sdem)
    solar_bin_count = glob.glob(os.path.join(pdir, f"tile_{tileid}", "sel_0", "coverage*", f"A3{tileid:02}_GLDSBCT_001.tif"))[0]
    sbc_path.append(solar_bin_count)

# 2) Decide on tiling layout
n = len(dem_paths)
cols = 2
rows = math.ceil(n / cols)

# 3) Prepare the figure and axes (no projection here—just plain XY)
fig, axes = plt.subplots(
    rows, cols,
    figsize=(4*cols, 4*rows),
    sharex=False, sharey=False
)
axes = axes.flat  # flatten the grid

# ────────────────────────────────────────────────────────────────────────────────
for ax, dem_path, sbc_path in zip(axes, dem_paths, sbc_path):
    # 4) Load the DEM (georeferenced) and grab its CRS
    da = xr.open_dataarray(dem_path).squeeze()
    dem_crs = da.rio.crs
    solar_bin_count = xr.open_dataarray(sbc_path).squeeze()
    da = da.rio.reproject_match(solar_bin_count, resampling=Resampling.nearest)

    # 5) Get the DEM’s bounds in its own CRS
    print(da.rio.bounds())
    x_min, y_min, x_max, y_max = da.rio.bounds()

    # # 6) Plot the DEM as an image in XY—extent is in projection meters
    # im = ax.imshow(
    #     da.values,
    #     extent=[x_min, x_max, y_min, y_max],
    #     origin="upper",
    #     cmap="Greys_r" #"terrain"
    # )
    # ax.set_title(dem_path.split("/")[-1], fontsize=9)

    # --- 1) Prepare base palette for count categories 0,1,2,3+ ---
    # RGB in [0,1]
    palette = np.array([
        [0.0, 0.0, 0.0],  # 0 bins → black
        [1.0, 0.0, 0.0],  # 1 bin  → red
        [1.0, 0.65, 0.0],  # 2 bins → orange
        [1.0, 1.0, 1.0],  # 3+ bins → green
    ])

    # --- 2) Load or compute ---
    # maxlit_da : DataArray(y,x) with your illumination metric
    # solar_bin_count : DataArray(y,x) with values 0,1,2,3+  (clip >3 to 3)
    count = solar_bin_count.clip(max=3).values.astype('int')  # shape (H,W)
    ml = da.values  # shape (H,W)

    # --- 3) Normalize the maxlit metric to [0.2..1.0] for alpha ---
    #   so you still see the DEM under very dark pixels
    ml_min, ml_max = np.nanpercentile(ml, [5, 95])
    ml_norm = np.clip((ml - ml_min) / (ml_max - ml_min), 0, 1)
    alpha = 0.2 + 0.8 * ml_norm  # now in [0.2..1]

    # --- 4) Build the RGBA image ---
    H, W = count.shape
    rgba = np.zeros((H, W, 4), dtype=float)
    rgba[..., :3] = palette[count]  # broadcast: each pixel gets its RGB
    rgba[..., 3] = alpha  # per‐pixel alpha

    # --- 5) Plot underlay (maxlit) then overlay RGBA ---
    #   Assume you have x_min,y_min,x_max,y_max from da.rio.bounds()
    ax.imshow(
        da.values,
        extent=[x_min, x_max, y_min, y_max],
        origin="upper",
        cmap="Greys_r"
    )
    ax.imshow(
        rgba,
        extent=[x_min, x_max, y_min, y_max],
        origin="upper",
        interpolation="none"
    )

    # ─────────────────────────────────────────────────────────────────────────────
    # 7) Build transformers: geographic <-> DEM CRS
    to_dem = pyproj.Transformer.from_crs(
        lonlat_crs, dem_crs, always_xy=True
    )
    to_geo = pyproj.Transformer.from_crs(
        dem_crs, lonlat_crs, always_xy=True
    )

    # 8) Compute the geographic bounds by inverting the DEM corners
    lons_c, lats_c = to_geo.transform(
        [x_min, x_min, x_max, x_max],
        [y_min, y_max, y_min, y_max]
    )
    lon_min, lon_max = min(lons_c), max(lons_c)
    lat_min, lat_max = min(lats_c), max(lats_c)

    # 9) Choose sensible grid‐line intervals:
    lon_lines = np.arange(
        math.floor(lon_min/10)*10,
        math.ceil(lon_max/10)*10 + 1e-6,
        10
    )
    lat_lines = np.arange(
        math.floor(lat_min) ,
        math.ceil(lat_max) + 1e-6,
        1
    )

    # 10) Overlay each constant‐longitude line:
    for lon in lon_lines:
        # sample a bunch of lat points along that lon
        lat_vals = np.linspace(lat_min, lat_max, 200)
        lon_vals = np.full_like(lat_vals, lon)
        xs, ys   = to_dem.transform(lon_vals, lat_vals)
        ax.plot(xs, ys, color="white", lw=0.5, linestyle="--")

    # 11) Overlay each constant‐latitude line:
    for lat in lat_lines:
        lon_vals = np.linspace(lon_min, lon_max, 200)
        lat_vals = np.full_like(lon_vals, lat)
        xs, ys   = to_dem.transform(lon_vals, lat_vals)
        ax.plot(xs, ys, color="white", lw=0.5, linestyle="--")

    # … after you’ve already plotted your DEM tile and then drawn
    #     all the longitude‐ and latitude‐lines with ax.plot() …

    # Pre‐compute one “mid‐latitude” and one “mid‐longitude” for the label positions:
    mid_lat = 0.5 * (lat_min + lat_max)
    mid_lon = 0.5 * (lon_min + lon_max)

    # 10a) Overlay each constant‐longitude line AND LABEL IT:
    for lon in lon_lines:
        # sample the line in stereo coords as before
        lat_vals = np.linspace(lat_min, lat_max, 200)
        lon_vals = np.full_like(lat_vals, lon)
        xs, ys = to_dem.transform(lon_vals, lat_vals)
        ax.plot(xs, ys, color="white", lw=0.5, linestyle="--")

        # now compute one label position at (lon, mid_lat)
        x_lbl, y_lbl = to_dem.transform(lon, mid_lat)
        ax.text(
            x_lbl, y_lbl,
            f"{lon:.0f}°",  # e.g. “-85°” or “10°”
            color="black",
            fontsize=7,
            ha="center", va="center",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8)
        )

    # 11a) Overlay each constant‐latitude line AND LABEL IT:
    for lat in lat_lines:
        lon_vals = np.linspace(lon_min, lon_max, 200)
        lat_vals = np.full_like(lon_vals, lat)
        xs, ys = to_dem.transform(lon_vals, lat_vals)
        ax.plot(xs, ys, color="white", lw=0.5, linestyle="--")

        # label at (mid_lon, lat)
        x_lbl, y_lbl = to_dem.transform(mid_lon, lat)
        ax.text(
            x_lbl, y_lbl,
            f"{lat:.0f}°",
            color="black",
            fontsize=7,
            ha="center", va="center",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8)
        )

    # Finally, re‐clamp the view to the DEM bounds so nothing bleeds out:
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_max, y_min)

    # 1) Create a formatter that divides by 1000 and formats as “<value>”
    km_formatter = mticker.FuncFormatter(lambda x, pos: f"{int(x / 1000):d}")

    # 2) Apply to both axes
    ax.xaxis.set_major_formatter(km_formatter)
    ax.yaxis.set_major_formatter(km_formatter)

    # 3) Optionally tighten the number of ticks
    ax.xaxis.set_major_locator(mticker.MaxNLocator(5))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(5))

    # 4) Relabel the axes
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Y (km)")

# ────────────────────────────────────────────────────────────────────────────────
# 13) Turn off any empty subplots
for ax in axes[n:]:
    ax.axis("off")

# 14) Add a single colorbar:
# fig.colorbar(im, ax=axes[:n], orientation="horizontal", pad=0.05, label="Elevation (m)")

plt.tight_layout()
# plt.show()
plt.savefig(os.path.join(pdir, "maxlit_sunbins.svg")) #, dpi=300)

