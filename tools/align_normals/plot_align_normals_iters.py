import glob
import os.path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.cm import get_cmap
from scipy.stats import gaussian_kde

from asp.functions import dem_mosaic, set_asp
from sfs.processing.sfs_pipeline_tools import mad

aspdir = "/explore/nobackup/people/sberton2/.local/opt/StereoPipeline-3.4.0-2024-06-19-x86_64-Linux/"
set_asp(aspdir)
pd.set_option('display.max_columns', None)

tileid = 0
coarsen = 1
last_iter = 1  # Adjust based on the maximum iteration

# pdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Moon/CH3v2/proc/tile_0/"
pdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_{tileid}/"

# Define a function to compute MAD (Median Absolute Deviation)
def mad(arr):
    return np.median(np.abs(arr - np.median(arr)))

colormap = get_cmap("tab10")  # Define a colormap for iterations

# Create subplots
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# Initialize combined_df for MAD and RMS tracking
combined_df = pd.DataFrame(columns=['Iteration', 'MAD_2D_Shift', 'RMS_2D_Shift', 'MAD_Residuals', 'RMS_Residuals'])

# Baseline (iter -1) using iter0-pre values
baseline_dir = f"{pdir}lima_ba_{coarsen}/iteration_0/"
baseline_df = pd.read_parquet(f"{baseline_dir}residuals_data.parquet")
baseline_df['2d_shift'] = baseline_df[['x_shift', 'y_shift']].apply(np.linalg.norm, axis=1)

# print extreme cases
robust_min, robust_max = np.nanpercentile(baseline_df.percentile_85_residuals_post, [2, 98])
robust_max = 20
print(baseline_df.loc[baseline_df.percentile_85_residuals_post > robust_max][["image", "percentile_85_residuals_post", "2d_shift"]])

robust_min, robust_max = np.nanpercentile(baseline_df['2d_shift'], [2, 95])
print(baseline_df.loc[baseline_df['2d_shift'] > robust_max][["image", "percentile_85_residuals_post", "2d_shift"]])
print(baseline_df[['x_shift', 'y_shift','2d_shift']].mean(),
      baseline_df[['x_shift', 'y_shift', '2d_shift']].std())

# robust plots
robust_min, robust_max = np.nanpercentile(baseline_df.percentile_85_residuals_post, [2, 95])
print("-1", robust_min, robust_max)
baseline_df = baseline_df.loc[(baseline_df.percentile_85_residuals_post > robust_min) & (baseline_df.percentile_85_residuals_post < robust_max)]


# Add baseline statistics to combined_df
combined_df = pd.concat([
    combined_df,
    pd.DataFrame({
        'Iteration': [-1],
        'MAD_2D_Shift': [mad(baseline_df['2d_shift'])],
        'RMS_2D_Shift': [np.sqrt((baseline_df['2d_shift'] ** 2).mean())],
        'MAD_Residuals': [baseline_df['percentile_85_residuals_pre'].mean()],
        'RMS_Residuals': [np.sqrt((baseline_df['percentile_85_residuals_pre'] ** 2).mean())],
    })
])

# Define scatter plots for all iterations
scatter_and_fit_params = [
    ('percentile_85_residuals_pre', '2d_shift', axes[0][0], "Pre Residuals vs 2D Shift"),
    ('mad_residuals_pre', '2d_shift', axes[0][1], "Pre MAD vs 2D Shift"),
    ('mad_residuals_post', 'percentile_85_residuals_post', axes[1][1], "Post MAD vs Post 85th Percentile"),
]

# Plot baseline (iter -1)
for x_col, y_col, ax, title in scatter_and_fit_params:
    baseline_df.plot.scatter(x=x_col, y=y_col, ax=ax, color='gray', alpha=0.5, label="Baseline (-1)")
    ax.set_title(title)

# Loop through iterations
for iteration in range(last_iter + 1):
    lima_align_dir = f"{pdir}lima_ba_{coarsen}/iteration_{iteration}/"

    # Load data
    df = pd.read_parquet(f"{lima_align_dir}residuals_data.parquet")
    df['2d_shift'] = df[['x_shift', 'y_shift']].apply(np.linalg.norm, axis=1)

    print(f"- Values at iteration {iteration}:")
    # print extreme cases
    robust_min, robust_max = np.nanpercentile(df.percentile_85_residuals_post, [2, 98])
    print(df.loc[df.percentile_85_residuals_post > robust_max][["image", "percentile_85_residuals_post", "2d_shift"]])

    robust_min, robust_max = np.nanpercentile(df['2d_shift'], [2, 95])
    print(df.loc[df['2d_shift'] > robust_max][[
        "image", "percentile_85_residuals_post","2d_shift"]])
    print(baseline_df[['x_shift', 'y_shift', '2d_shift']].mean(),
          baseline_df[['x_shift', 'y_shift', '2d_shift']].std())

    # robust plots
    robust_min, robust_max = np.nanpercentile(df.percentile_85_residuals_post, [2, 95])
    print(iteration, robust_min, robust_max)
    df = df.loc[(df.percentile_85_residuals_post > robust_min) & (
                df.percentile_85_residuals_post < robust_max)]

    # Assign color for this iteration
    color = colormap(iteration % 10)

    # Add all scatter plots for this iteration
    for x_col, y_col, ax, title in scatter_and_fit_params:
        df.plot.scatter(x=x_col, y=y_col, ax=ax, color=color, alpha=0.8, label=f"Iteration {iteration}")

        # Compute and plot best-fit line
        x = df[x_col].values
        y = df[y_col].values
        mask = ~np.isnan(x) & ~np.isnan(y)
        if mask.sum() > 1:
            fit = np.polyfit(x[mask], y[mask], 1)
            fit_fn = np.poly1d(fit)
            x_sorted = np.sort(x[mask])
            ax.plot(x_sorted, fit_fn(x_sorted), color=color, linestyle='--')

    # Update MAD and RMS DataFrame
    combined_df = pd.concat([
        combined_df,
        pd.DataFrame({
            'Image': [df['image']],
            'Iteration': [iteration],
            'MAD_2D_Shift': [mad(df['2d_shift'])],
            'RMS_2D_Shift': [np.sqrt((df['2d_shift'] ** 2).mean())],
            'MAD_Residuals': [df['percentile_85_residuals_pre'].mean()],
            'RMS_Residuals': [np.sqrt((df['percentile_85_residuals_pre'] ** 2).mean())],
        })
    ])

print(combined_df.loc[combined_df.Iteration == 0].drop(
    ["MAD_2D_Shift","RMS_2D_Shift"], axis=1).sort_values(by='MAD_Residuals'))

# Plot MAD and RMS in subplot [1,0]
ax = axes[1][0]
ax.plot(combined_df['Iteration'], combined_df['MAD_2D_Shift'], label='MAD 2D Shift', marker='o', linestyle='-')
ax.plot(combined_df['Iteration'], combined_df['RMS_2D_Shift'], label='RMS 2D Shift', marker='o', linestyle='--')
ax.plot(combined_df['Iteration'], combined_df['MAD_Residuals'], label='MAD Residuals', marker='x', linestyle='-')
ax.plot(combined_df['Iteration'], combined_df['RMS_Residuals'], label='RMS Residuals', marker='x', linestyle='--')

# Add labels, legend, and title for the new plot
ax.set_xlabel("Iteration")
ax.set_ylabel("Value")
ax.set_title("MAD and RMS Across Iterations")
ax.legend()
ax.grid(True)

# Final layout adjustments
plt.tight_layout()
plt.show()

exit()

iteration = last_iter
lima_align_dir0 = f"{pdir}lima_ba/iteration_0/"
lima_align_dir = f"{pdir}lima_ba/iteration_{iteration}/"

# Load data
df = pd.read_parquet(f"{lima_align_dir}residuals_data.parquet")
df['2d_shift'] = df[['x_shift', 'y_shift']].apply(np.linalg.norm, axis=1)

df = df.loc[(df.mad_residuals_post >= 0.) & (df.mad_residuals_post <= 1.) &
            (df.percentile_85_residuals_post >= 0.) & (df.percentile_85_residuals_post <= 2)]
print(df.sort_values(by=['mad_residuals_post', 'percentile_85_residuals_post']).reset_index(drop=True))
best_imgs = df.loc[:, 'image'].values

meas_list = [f"{lima_align_dir0}{img}_map.tif" for img in best_imgs if os.path.exists(f"{lima_align_dir0}{img}_map.tif")]
meas_aligned_list = [glob.glob(f"{lima_align_dir}excluded_images/bin_*/*/{img}_new.tif")[0] for img in best_imgs]
meas_aligned_list = [x for x in meas_aligned_list if os.path.exists(x)]
comp_list = [glob.glob(f"{lima_align_dir}excluded_images/bin_*/*/{img}_hs.tif")[0] for img in best_imgs]
comp_list = [x for x in comp_list if os.path.exists(x)]

print(best_imgs)

# generate mosaic of meas_aligned
dem_mosaic(imgs=meas_aligned_list,
           dirnam=pdir, tr=1,
           max=None, output_prefix=f"{lima_align_dir}max_lit_best_meas_aligned_{iteration}.tif",
           tif_compress='Deflate')

# # generate mosaic of meas
# dem_mosaic(imgs=meas_list,
#            dirnam=pdir, tr=1,
#            max=None, output_prefix=f"{lima_align_dir0}max_lit_best_meas.tif",
#            tif_compress='Deflate')

# generate mosaics of comp
# dem_mosaic(imgs=comp_list,
#            dirnam=pdir, tr=1,
#            max=None, output_prefix=f"{lima_align_dir}max_lit_best_comp.tif",
#            tif_compress='Deflate')