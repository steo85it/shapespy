import itertools
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rioxarray as rxr
from tqdm import tqdm
import seaborn as sns

cwd = f'/home/sberton2/Lavoro/projects/mercury_SP/paper/dem/non_aligned_tiles/'
out = f"{cwd}stats/"
if not os.path.exists(out):
    os.makedirs(out)

def compute():
    diff_ta_df = []
    diff_df = []
    diff_tot = []
    for ta in tqdm(range(25)[:]):
        raster1_path = f"{cwd}trans_t{ta}-DEM.tif"
        raster1_ds = rxr.open_rasterio(raster1_path, masked=True)

        diff_ta = []
        for tb in range(25)[:]:
            raster2_path = f"{cwd}trans_t{tb}-DEM.tif"
            # psr_mask_path = "aux/LPSR_85S_060M_201608.tif"
            # psr_index = 20000

            raster2_ds = rxr.open_rasterio(raster2_path, masked=True)
            # print("- modeled dataset has been loaded")

            raster2_ds = raster2_ds.rio.reproject_match(raster1_ds)
            # print("- both xarrays have been matched to same resolution and grid")

            diff = raster2_ds - raster1_ds
            # print("- differences computed")

            # # plot diffs
            # diff.plot(robust=True, cmap=cc.cm.coolwarm)  # , robust=True)
            # plt.show()

            # compute stats
            diff = diff.data.squeeze().ravel()
            diff = diff[~(np.isnan(diff))&(diff!=0)]
            # diff = np.abs(diff)
            if len(diff) == 0:
                continue
            diff_ta.append(diff)
            diff_tot.append(diff)

            rms = np.linalg.norm(diff) / np.sqrt(len(diff))
            # print(f"ta={ta}|tb={tb}, diff mean/std/rms: {diff.mean()}, {diff.std()}, {rms}")
            diff_df.append({'ta': ta, 'tb': tb, 'mean': diff.mean(), 'median': np.median(diff), 'std': diff.std(), 'rms': rms})

        diff_ta = np.concatenate(diff_ta,axis=0)
        rms = np.linalg.norm(diff_ta) / np.sqrt(len(diff_ta))
        # print(f"ta={ta}, diff mean/std/rms: {diff_ta.mean()}, {diff_ta.std()}, {rms}")
        diff_ta_df.append({'ta':ta, 'mean': diff_ta.mean(), 'median': np.median(diff_ta), 'std': diff_ta.std(), 'rms': rms})
        # print("################################")

    # get stats per pair of tiles or for each tile with all others
    diff_df = pd.DataFrame.from_dict(diff_df)
    diff_ta_df = pd.DataFrame.from_dict(diff_ta_df)
    print(diff_df)
    print(diff_ta_df)

    # get total stats
    diff_tot = np.concatenate(diff_tot, axis=0)
    rms = np.linalg.norm(diff_tot) / np.sqrt(len(diff_tot))
    print(f"Total, diff median/std/rms: {np.median(diff_tot)}, {diff_tot.std()}, {rms}")

    diff_df.to_pickle(f"{out}diff_df.pkl")
    diff_ta_df.to_pickle(f"{out}diff_ta_df.pkl")

    with open(f"{out}diff_df.pkl", 'wb') as file:
        pickle.dump(diff_tot, file)

def retrieve():
    diff_df = pd.read_pickle(f"{out}diff_df.pkl")
    diff_ta_df = pd.read_pickle(f"{out}diff_ta_df.pkl")
    print(diff_df)
    print(diff_ta_df)

    with open(f"{out}diff_df.pkl", 'rb') as file:
        diff_tot = pickle.load(file)
    print(diff_tot)

    df = pd.DataFrame(itertools.product(range(5),range(5)))

    for var, center in {'rms':250, 'median':0, 'std':250}.items():
        df.loc[:,var] = diff_ta_df[var].values
        pdf = df.pivot_table(index=0, columns=1).astype('int')[var]
        print(pdf)
        sns.heatmap(pdf.loc[::-1,:], cmap='cividis', linewidths=0.30,
                    annot=True, fmt=".0f", center=center, square=True,
                    cbar_kws={"label": f"z overlap {var} error (m)", 'location':'bottom',
                              'fraction':0.045, 'pad':0.05},
                    xticklabels=False, yticklabels=False)
        plt.title('')
        plt.xlabel('')
        plt.ylabel('')
        plt.savefig(f"{out}diff_ta_{var}.png")
        plt.savefig(f"{out}diff_ta_{var}.pdf")
        plt.show()


if __name__ == '__main__':

    # compute()
    retrieve()