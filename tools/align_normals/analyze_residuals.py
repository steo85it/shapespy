import glob
import os.path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr
from tqdm import tqdm

import libpysal
from esda.moran import Moran

def get_metrics(pdir, imgs, outcsv):

    stats = []
    for img in tqdm(imgs[:]):

        imgdir = os.path.join(pdir, "bin_*", img)
        # imgdir = os.path.join(pdir, img)
        try:
            image1_path = glob.glob(os.path.join(imgdir, "M1*E_hs.tif"))[0]  # Geotiff image 1
            image2_path = glob.glob(os.path.join(imgdir, "M1*E_orig.tif"))[0]  # Geotiff image 2
        except:
            print(f"- No orig or hs for {img}. Skip.")
            continue

        # set path
        match_img_path = f"{image1_path.split('_hs.tif')[0]}_match.png"

        # get residuals data
        try:
            coords1_path = glob.glob(os.path.join(imgdir, "run-M1*E_hs.npy"))[0]
            coords2_path = glob.glob(os.path.join(imgdir, "run-M1*E_map.npy"))[0]
            points_path = glob.glob(os.path.join(imgdir, "run-M1*E_res.npy"))[0]
            # post_path = glob.glob(os.path.join(imgdir, "run-M1*E_res_post.npy")[0]
        except:
            print(f"- Issue finding residuals files for {img}. Skip.")
            continue

        if not os.path.exists(coords1_path):
            print(f"- No residuals file for {img}. Skip.")
            continue

        coords1 = np.load(coords1_path)
        coords2 = np.load(coords2_path)
        points = np.load(points_path)
        # post = np.load(post_path)
        # combine all residuals from all images, compute avg, std, rms at each pixel

        def compute_moran(coords1, points):

            # Set the number of nearest neighbors: k = min(8, n_points-1)
            k_val = min(8, len(coords1) - 1)
            w = libpysal.weights.KNN.from_array(coords1, k=k_val)

            # Try to apply built-in row-standardization.
            try:
                w.transform = 'r'
            except Exception as e:
                print("Built-in transformation not supported; manually standardizing weights.")
                for i in w.neighbors:
                    tot = np.sum(w.weights[i])
                    if tot > 0:
                        w.weights[i] = [wt / tot for wt in w.weights[i]]
                    else:
                        w.weights[i] = w.weights[i]  # leave unchanged if sum is zero

            # Calculate Moran's I.
            mi = Moran(points, w)
            # print(f"Moran's I: {mi.I:.4f}")
            # print(f"p-value: {mi.p_sim:.4f}")

            # Interpretation:
            if mi.p_sim < 0.05:
                if mi.I > 0:
                    # print("Residuals show significant positive spatial autocorrelation (clustering).")
                    corr = 1
                else:
                    # print("Residuals show significant negative spatial autocorrelation (dispersion).")
                    corr = -1
            else:
                # print("No significant spatial autocorrelation detected (random distribution).")
                corr = 0

            return corr, mi.I, mi.p_sim, np.abs(mi.z_norm)
        # exit()

        if len(points) > 10:
            corr_x, mi_I_x, mi_p_x, mi_z_norm_x = compute_moran(coords1, points[:,0])
            corr_y, mi_I_y, mi_p_y, mi_z_norm_y = compute_moran(coords1, points[:,1])
        else:
            corr_x, mi_I_x, mi_p_x, mi_z_norm_x = (np.nan, np.nan, np.nan, np.nan)
            corr_y, mi_I_y, mi_p_y, mi_z_norm_y = (np.nan, np.nan, np.nan, np.nan)

        # Load the images as DataArrays (assuming they include georeferencing information).
        img1 = xr.open_dataarray(image1_path).squeeze()  # dimensions: (y,x)
        img2 = xr.open_dataarray(image2_path).squeeze()

        transform_path = glob.glob(os.path.join(imgdir, f"run-{img}-transform.txt"))[0]
        df = pd.read_csv(transform_path, header=None, index_col=None)
        df = df[0].str.split('\s+', expand=True)
        pixel_transformation = np.round(df.astype('float').values, 2)

        if len(points) & ((mi_z_norm_x > 5) | (mi_z_norm_y > 5)):
            # --- Plotting ---
            fig, axes = plt.subplots(1, 2, figsize=(14, 7))
            ax1, ax2 = axes.flatten()

            # Plot the first geotiff image.
            im1 = ax1.imshow(img1, cmap='gray', extent=(float(img1.x.min()), float(img1.x.max()),
                                                          float(img1.y.min()), float(img1.y.max())))
            # Overlay points with residuals.
            vmin, vmax = np.nanpercentile(points[:, 0], [2, 98])
            sc1 = ax1.scatter(coords1[:, 0], coords1[:, 1], c=points[:, 0], cmap='jet', edgecolor='k',
                              s=10, vmin=vmin, vmax=vmax)
            ax1.set_title(f"hs with X Residuals \\ {round(np.median(points[:, 0]),2)}, {round(np.std(points[:, 0]),2)}, "
                          f"{corr_x != 0} ({round(mi_I_x,2)}, {round(mi_p_x,3)}, {round(mi_z_norm_x,2)})")
            ax1.set_xlabel("X")
            ax1.set_ylabel("Y")
            cbar1 = plt.colorbar(sc1, ax=ax1)
            cbar1.set_label("Residual")

            # Plot the second geotiff image.
            im2 = ax2.imshow(img2, cmap='gray', extent=(float(img2.x.min()), float(img2.x.max()),
                                                          float(img2.y.min()), float(img2.y.max())))
            # Overlay points with residuals.
            vmin, vmax = np.nanpercentile(points[:, 1], [2, 98])
            sc2 = ax2.scatter(coords2[:, 0], coords2[:, 1], c=points[:, 1], cmap='jet', edgecolor='k',
                              s=10, vmin=vmin, vmax=vmax)
            ax2.set_title(f"NAC with Y Residuals \\ {round(np.median(points[:, 1]),2)}, {round(np.std(points[:, 1]),2)}, "
                          f"{corr_y != 0} ({round(mi_I_y,2)}, {round(mi_p_y,3)}, {round(mi_z_norm_y,2)})")
            ax2.set_xlabel("X")
            ax2.set_ylabel("Y")
            cbar2 = plt.colorbar(sc2, ax=ax2)
            cbar2.set_label("Residual")

            ###
            plt.suptitle(f"{img}, {len(points)} matches, est_off x,y={pixel_transformation[:2,-1]*5.}")
            plt.tight_layout()
            plt.savefig(match_img_path)
            plt.show()

        ###
        stats.append([img, len(points), np.median(points[:, 0]), np.median(points[:, 1]),
                      np.std(points[:, 0]), np.std(points[:, 1]),
                      corr_x, mi_I_x, mi_p_x, mi_z_norm_x,
                      corr_y, mi_I_y, mi_p_y, mi_z_norm_y,
                      pixel_transformation[0,-1]*5., pixel_transformation[1,-1]*5.])

        # exit()

    df = pd.DataFrame(stats)
    print(df)
    df.columns = ['img', 'n_matches', 'x_median', 'y_median', 'x_std', 'y_std',
                  'corr_x', 'mi_I_x', 'mi_p_x', 'mi_z_norm_x',
                  'corr_y', 'mi_I_y', 'mi_p_y', 'mi_z_norm_y',
                  'x_offset', 'y_offset']
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', None)
    df = df.sort_values(by='n_matches')
    print(df)

    df.to_csv(outcsv)

    return outcsv

if __name__ == '__main__':

    # --- Simulated Data for Demonstration ---
    # Replace these with your actual file paths.
    pdir = "/explore/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_3/lima_ba_1/iteration_1/excluded_images/"
    # pdir = "/explore/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_12/lima_ba_1/iteration_0/used_images/"

    imgs = []
    for img_new in glob.glob(f"{pdir}bin_*/M1*E/M1*E_hs.tif"):
        imgs.append(img_new.split('/')[-1].split('_hs.tif')[0])

    outcsv = f'{pdir}res_stats.csv'

    outcsv = get_metrics(pdir, imgs, outcsv)



