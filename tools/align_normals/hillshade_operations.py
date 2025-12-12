# hillshade_operations.py

import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from rasterio.enums import Resampling

from tools.align_normals.config import extraction_images, validation_images
from tools.sun_angles import calculate_sun_angles
from tools.photometry.helpers import simulate_hillshade

def generate_hillshade_comparison(Nx_est, Ny_est, Nz_est, csv_path, pdir, lima_align_dir):
    selection_df = pd.read_csv(csv_path)
    not_aligned = selection_df.loc[~selection_df.img_name.isin(extraction_images + validation_images)]
    os.makedirs(lima_align_dir, exist_ok=True)

    for image_id in not_aligned.img_name.values[:5]:
        image_info = selection_df[selection_df['img_name'] == image_id]
        if image_info.empty:
            print(f"No Sun angle info for {image_id}. Skipping...")
            continue

        sun_elevation, sun_azimuth = calculate_sun_angles(image_info.iloc[0])
        image_path = os.path.join(pdir, 'prj', 'ba_iter0', f"{image_id}_map.tif")
        if not os.path.exists(image_path):
            continue

        not_aligned_img = xr.open_dataarray(image_path).squeeze()
        hillshade_est = simulate_hillshade(Nx_est, Ny_est, Nz_est, sun_azimuth, sun_elevation)
        hillshade_est = hillshade_est.rio.reproject_match(not_aligned_img, resampling=Resampling.cubic_spline)
        hillshade_est.rio.to_raster(f"{lima_align_dir}{image_id}_hs.tif")
        plot_comparison(image_id, not_aligned_img, hillshade_est)

def plot_comparison(image_id, not_aligned_img, hillshade_est):
    fig, axes = plt.subplots(1, 2, sharey=True)
    vmin, vmax = 0., np.nanpercentile(hillshade_est, 98)
    im1 = not_aligned_img.plot(robust=True, ax=axes[0], add_colorbar=False, cmap="Greys", vmin=vmin, vmax=vmax)
    im2 = hillshade_est.plot(robust=True, ax=axes[1], add_colorbar=False, cmap="Greys", vmin=vmin, vmax=vmax)
    fig.colorbar(im1, ax=axes, orientation='horizontal', fraction=0.05, pad=0.1)
    fig.suptitle(f"Comparison of {image_id} and Estimated Hillshade")
    plt.show()
