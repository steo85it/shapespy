import glob
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

local = False
siteid = 'A3BA' # sys.argv[1] # 'A3CLS'
tileid = 0 #sys.argv[2] # 0
add_imgs_per_frame = 3 #int(sys.argv[3]) #3
sel = 0
# crs_stereo = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=km +a=1737.4e3 ' \
#                          '+b=1737.4e3 +no_defs'

# Assuming you have a list of file paths
if not local:
    # /home/sberton2/nobackup/RING/code/sfs_helper/examples/Lunar_SP/S103/proc/tile_2/products_all/
    #procdir = f"../examples/LDAP/{siteid}/proc/"
    procdir = "/home/tmckenna/nobackup/sfs_helper/examples/HLS/A3BA/proc/"
    imgroot = f"{procdir}tile_{tileid}/prj/ba/"
    file_paths = glob.glob(f"{imgroot}*_map.tif")
    # dem_path = f'{imgroot}../../products_all/{siteid[:3]}{tileid}_GLDOMOS_001.tif'
    dem_path = f'{procdir}tile_{tileid}/max_lit_ba_{tileid}.tif'
    # selindex = f"{procdir}../root/lnac_{siteid[:2]}{tileid}.in"
    selindex = f"{procdir}tile_{tileid}/final_selection_0_sel{sel}_run3.csv"
    df_paths = pd.DataFrame(file_paths, index=[f.split('/')[-1].split('_map')[0] for f in file_paths])
else:
    procdir = f"/home/sberton2/Lavoro/projects/HLS/{siteid}/proc/"
    imgroot = f"{procdir}tile_{tileid}/prj/ba_align/"
    file_paths = glob.glob(f"{imgroot}*_map.tif")
    dem_path = f'{imgroot}../../products/{siteid[:3]}{tileid}_GLDOMOS_001.tif'
    selindex = f"{procdir}../root/lnac_{siteid[:2]}{tileid}.in"
    df_paths = pd.DataFrame(file_paths, index=[f.split('/')[-1].split('_map')[0] for f in file_paths])

badimg_path = f"{imgroot}bad/"
os.makedirs(badimg_path, exist_ok=True)
output_name = f'{procdir}sel_{sel}/animation_{siteid}_{tileid}.mp4'

selindex = pd.read_csv(selindex, sep=',')[['img_name', 'SUB_SOLAR_LONGITUDE']].set_index('img_name')
df_paths.columns = ['img_path']
selindex = selindex.merge(df_paths, left_index=True, right_index=True)
# Sort the DataFrame by solar_longitude for ease of processing
selindex = selindex.sort_values(by='SUB_SOLAR_LONGITUDE').reset_index(drop=True)
print(selindex)

maxlit = xr.load_dataarray(dem_path)
dem_bounds = maxlit.rio.bounds()
left_limit, bottom_limit, right_limit, top_limit = dem_bounds

def read_and_downsample(file_path, coarse_factor=5):

    # Convert the NumPy array to an xarray DataArray
    ds = xr.load_dataarray(file_path)

    # Downsample or process your data
    ds = ds.coarsen(x=coarse_factor, boundary="trim").mean(). \
        coarsen(y=coarse_factor, boundary="trim").mean()
    ds = ds.where(ds > 0.005)
    # ds = ds.fillna(0)

    return ds[0, :, :]

# Create a figure for plotting
fig, ax = plt.subplots(figsize=(200, 200))
fig.patch.set_facecolor('black')  # Set the figure background to black
ax.set_facecolor('black')  # Set the axes background to black
vmin, vmax = 0, 0.6*maxlit.max(skipna=True).values
ax.set_axis_off()


def custom_flatten(combined):
    # Initialize 'flattened' with the central image
    central_index = len(combined.solar_longitude) // 2
    flattened = combined.isel(solar_longitude=central_index)

    # Iterate over the stack, prioritizing closer solar longitudes to the central image
    for offset in range(len(combined.solar_longitude)):
        # Generate indices for layers to check, starting from closest to farthest
        indices = sorted([central_index - offset, central_index + offset], key=lambda x: abs(x - central_index))
        for idx in indices:
            if idx < 0 or idx >= len(combined.solar_longitude):
                continue  # Avoid indices outside the valid range

            # Get the layer for this index
            layer = combined.isel(solar_longitude=idx)

            # Replace 'NaN' in 'flattened' with values from 'layer', if available
            flattened = flattened.where(~flattened.isnull(), layer)

    return flattened


def read_and_combine_images(center_index, df_sorted, N):
    # Determine the indices of images to be read
    start_index = max(center_index - N, 0)
    end_index = min(center_index + N + 1, len(df_sorted))

    da_ref = read_and_downsample(dem_path, coarse_factor=2)

    # Initialize a list to hold the DataArrays
    stacked_arrays = []
    for i in range(start_index, end_index):
        # Read each image as a DataArray
        img_path = df_sorted.iloc[i]['img_path']
        if not os.path.exists(img_path):
            print(f"{img_path} does not exist. Relaunch.")
            exit()
        da = read_and_downsample(img_path)
        da = da.rio.reproject_match(da_ref)
        da = da.where((da > 0) & (da < 10.*da_ref.max()))
        # check if illuminated pixels exist
        check = da.data.ravel()
        check = check[check>0]
        # print(len(check))
        # else skip
        if len(check) < 500: # should be % of product(shape(OMOS)), evt downsampled
            print(f"- Skipping {df_sorted.iloc[i]['img_path']}. It only has {len(check)} data pixels. Removing.")
            shutil.move(img_path, f"{badimg_path}{img_path.split('/')[-1]}")

        # da = xr.load_dataarray(img_path).isel(band=0)

        # You may want to align/resize them to have matching shapes and coordinates
        stacked_arrays.append(da)

    if len(stacked_arrays) == 0:
        print(f"- Remove images and retry. Dummy frame at {center_index}.")
        return da

    # Combine the DataArrays into a single Dataset
    combined = xr.concat(stacked_arrays, dim='solar_longitude') #, compat='no_conflicts', coords='different')
    combined_flattened = custom_flatten(combined)

    return combined_flattened


def update(frame_number):
    ax.clear()
    ax.set_facecolor('black')

    file_path = selindex.iloc[frame_number].img_path
    solar_lon = round(selindex.iloc[frame_number].SUB_SOLAR_LONGITUDE, 0)
    imgnam = file_path.split('/')[-1].split('.')[0]
    print(f"- Adding {imgnam} to the video...")
    
    da = read_and_combine_images(frame_number, selindex, add_imgs_per_frame)

    da.plot(cmap='gray', ax=ax, add_colorbar=False, vmin=vmin, vmax=vmax, )

    # Reapply the color settings after clearing the axes
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')
    ax.tick_params(axis='x', colors='white')
    ax.tick_params(axis='y', colors='white')
    ax.set_title(imgnam, color='white')
    ax.set_xlabel("x, km", color='white')
    ax.set_ylabel("y, km", color='white')

    ax.text(0.5, 0.1, f"{solar_lon}, {imgnam.split('_map')[0]}", transform=ax.transAxes, color='red')  # Print file name
    # Set fixed axes limits
    ax.set_xlim([left_limit, right_limit])  # Replace left_limit and right_limit with your desired values
    ax.set_ylim([bottom_limit, top_limit])  # Replace bottom_limit and top_limit with your desired values
    plt.title(imgnam)
    # Set the aspect ratio to be equal, ensuring equal steps in x and y axes
    ax.set_aspect('equal', 'box')
    ax.set_axis_off()

# Create an animation
start = time.time()
print(start)
ani = FuncAnimation(fig, update, frames=len(file_paths[:]))

# Save the animation using the Pillow writer
if output_name.split('.')[-1] == 'gif':
    ani.save(output_name, writer='pillow', fps=1)  # Adjust fps as necessary
elif output_name.split('.')[-1] == 'mp4':
    ani.save(output_name, writer='ffmpeg', codec='mpeg4', fps=1, dpi=30)  # Adjust fps as necessary
else:
    print("- Only supported extensions are gif and mp4.")
    exit()

print(f"- Completed after {round(time.time()-start, 2)} seconds.")
print(time.time())

