import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xarray as xr
from tqdm import tqdm

# -----------------------------
# 1. Collect Residuals from All Images
# -----------------------------
# Folder with your processed files (adjust as needed)
# pdir = "/explore/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_12/lima_ba_1/iteration_0/excluded_images/"
pdir = "/explore/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_0/lima_ba_1/iteration_0/used_images/"

# Build a list of image base names from the file names (e.g., "M1....E")
imgs = []
for img_new in glob.glob(f"{pdir}bin_*/M1*E/M1*E_new.tif"):
    base = os.path.basename(img_new).split('_new.tif')[0]
    imgs.append(base)

# Initialize list to hold per-image DataFrames.
df_x_list = []
df_y_list = []

# Loop over each image and load corresponding residuals.
for img in imgs:
    # Construct pattern for the image folder.
    imgdir_pattern = os.path.join(pdir, "bin_*", img)

    # Look for the coordinate and residual files.
    coords1_files = glob.glob(os.path.join(imgdir_pattern, "run-M1*E_hs.npy"))
    points_files = glob.glob(os.path.join(imgdir_pattern, "run-M1*E_res.npy"))

    if len(coords1_files) == 0 or len(points_files) == 0:
        print(f"Missing files for {img}. Skipping.")
        continue

    coords1 = np.load(coords1_files[0])  # Expecting shape (N, 2)
    points = np.load(points_files[0])  # Expecting shape (N, 2); col0: X residual, col1: Y residual

    # Create a DataFrame for this image using both X and Y residuals.
    # We'll create two rows per image, one for each residual component.
    df_x = pd.DataFrame({
        'x': coords1[:, 0],
        'y': coords1[:, 1],
        'res': points[:, 0],
        'component': 'x',
        'img': img
    })
    df_y = pd.DataFrame({
        'x': coords1[:, 0],
        'y': coords1[:, 1],
        'res': points[:, 1],
        'component': 'y',
        'img': img
    })

    df_x_list.append(df_x)
    df_y_list.append(df_y)

# Concatenate all per-image DataFrames.
df_x_all = pd.concat(df_x_list, ignore_index=True)
df_y_all = pd.concat(df_y_list, ignore_index=True)
print("Total number of residuals combined:", df_x_all.shape[0])

# x plots
df_x_all = df_x_all.set_index(['y', 'x', 'img'])
print(df_x_all)
df_x_all = df_x_all.loc[~df_x_all.index.duplicated(keep='first')]
print(df_x_all)
da = xr.Dataset.from_dataframe(df_x_all.drop('component', axis=1))
da = da.coarsen(x=50, boundary='trim').mean(skipna=True).coarsen(y=50, boundary='trim').mean(skipna=True)
mean_x = da.mean(dim='img')
std_x = da.std(dim='img')
rms_x = np.sqrt((da**2).mean(dim="img"))

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, sharey=True, figsize=(15, 5))
mean_x.res.plot(robust=True, ax=ax1, vmin=-5, vmax=5, cmap='coolwarm') #, s=10)
std_x.res.plot(robust=True, ax=ax2) #, s=10)
rms_x.res.plot(robust=True, ax=ax3) #, s=10)
ax1.set_title('mean')
ax2.set_title('std')
ax3.set_title('rms')
plt.suptitle('X residuals')
plt.show()


# y plots
df_y_all = df_y_all.set_index(['y', 'x', 'img'])
print(df_y_all)
df_y_all = df_y_all.loc[~df_y_all.index.duplicated(keep='first')]
print(df_y_all)
da = xr.Dataset.from_dataframe(df_y_all.drop('component', axis=1))
da = da.coarsen(x=50, boundary='trim').mean(skipna=True).coarsen(y=50, boundary='trim').mean(skipna=True)
mean_y = da.mean(dim='img')
std_y = da.std(dim='img')
rms_y = np.sqrt((da**2).mean(dim="img"))

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, sharey=True, figsize=(15, 5))
mean_y.res.plot(robust=True, ax=ax1, vmin=-5, vmax=5, cmap='coolwarm') #, s=10)
std_y.res.plot(robust=True, ax=ax2) #, s=10)
rms_y.res.plot(robust=True, ax=ax3) #, s=10)
ax1.set_title('mean')
ax2.set_title('std')
ax3.set_title('rms')
plt.suptitle('Y residuals')
plt.show()
