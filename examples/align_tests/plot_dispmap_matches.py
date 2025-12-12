import glob
import logging

from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns

from isis.functions import set_isis
from asp import set_asp
from sfs.config import SfsOpt

#from sfs_pipeline.sfs_pipeline_tools import get_tile_bounds

logging.basicConfig(level=logging.INFO)

aspdir = SfsOpt.get("aspdir")
isisdir = SfsOpt.get("isisdir")
isisdata = SfsOpt.get("isisdata")
local = SfsOpt.get("local")
targetmpp = int(SfsOpt.get("targetmpp"))
ba_reduction_factor = SfsOpt.get("ba_reduction_factor")
debug = SfsOpt.get("debug")
procroot = SfsOpt.get("procroot")
datadir = SfsOpt.get("datadir") 
input_shp = SfsOpt.get("input_shp")
input_tif = SfsOpt.get("input_tif")
prioridem_full = SfsOpt.get("prioridem_full")

set_asp(aspdir)
set_isis(isisdir, isisdata)

def get_stats(procdir, img_sublist, csvfil, outpng, maxc):

    df_list = []
    for filin in tqdm(glob.glob(csvfil)):
        df_list.append(pd.read_csv(filin, index_col=0))

    df = pd.concat(df_list)
    print(df.columns)
    # exit()

    dfred = df.loc[:, ['img1', 'img2', 'median_x', 'median_y', 'nb_matches', 'nb_ba_matches']]
    print(dfred)

    if img_sublist != None:
        print(f"- Reducing matches to sublist of images {img_sublist}.")
        subl_imgs = pd.read_csv(img_sublist).PRODUCT_ID.str.strip().values
    
        # only select rows with imgs contained in list
        dfred = dfred.loc[(dfred.img1.isin(subl_imgs)) & (dfred.img2.isin(subl_imgs))]

    # collect list of images
    imgs = np.unique(dfred.img1.tolist()+dfred.img2.tolist())

    ########################
    # print(imgs)
    cumindex = pd.read_pickle(f"{procdir}../../root/CUMINDEX_LROC.pkl")
    # cumindex = pd.read_csv(f"{procdir}CUMINDEX.csv")
    cumindex = cumindex.loc[cumindex.PRODUCT_ID.str.strip().isin(imgs)]
    # cumindex.to_csv(f"{procdir}CUMINDEX_small.csv", index=None)
    imgs = cumindex.sort_values(by='SUB_SOLAR_LONGITUDE').PRODUCT_ID.str.strip().values
    # print(sorted_imgs.loc[:, ['PRODUCT_ID', 'SUB_SOLAR_LONGITUDE']])
    # exit()
    print(len(imgs))
    print(imgs)
    # exit()
    template = pd.DataFrame(np.zeros((len(imgs), len(imgs))), index=imgs, columns=imgs)
    # print(template)
    # exit()

    piv_x = dfred.pivot_table(index='img1', columns='img2', values='median_x')
    piv_x = template+piv_x
    # sns.heatmap(piv_x, annot=True, fmt="5.1f", linewidths=.5, cmap='bwr',
    #             vmin=-20, vmax=20)
    # plt.show()
    # exit()
    # put all x corrections to the low triangle
    pivxl = np.tril(piv_x.values)
    pivxu = np.triu(piv_x.values)
    cmb_xl = np.nan_to_num(pivxl) - np.nan_to_num(pivxu.T)
    cmb_xu = cmb_xl.T
    cmb_x = cmb_xl - cmb_xu
    piv_x[:] = np.where(cmb_x != 0., cmb_x, np.nan)
    piv_x = piv_x.loc[imgs, imgs]
    piv_x.index = np.vstack([piv_x.index, piv_x.median(axis=1).round(2).values,
                             abs(piv_x - piv_x.median(axis=1)).mean(axis=1).round(2).values]).T


    piv_y = dfred.pivot_table(index='img1', columns='img2', values='median_y')
    piv_y = template+piv_y

    # put all x corrections to the low triangle
    pivyl = np.tril(piv_y.values)
    pivyu = np.triu(piv_y.values)
    cmb_yu = np.nan_to_num(pivyu) - np.nan_to_num(pivyl.T)
    cmb_yl = cmb_yu.T
    cmb_y = cmb_yu - cmb_yl
    piv_y[:] = np.where(cmb_y != 0., cmb_y, np.nan)
    piv_y = piv_y.loc[imgs, imgs]
    piv_y.index = np.vstack([piv_y.index, piv_y.median(axis=1).round(2).values,
                             abs(piv_y - piv_y.median(axis=1)).mean(axis=1).round(2).values]).T[:, 1:]
    # # combine the 2
    # cmb = cmb_x + cmb_y
    # template[:] = np.where(cmb != 0., cmb, np.nan)

    # print(pd.concat([piv_x.median(axis=0), piv_x.std(axis=0)], axis=1))
    # print(pd.concat([piv_y.median(axis=0), piv_y.std(axis=0)], axis=1))

    piv_nbmatches = dfred.pivot_table(index='img1', columns='img2', values='nb_ba_matches')
    piv_nbmatches = template+piv_nbmatches
    # put all x corrections to the low triangle
    piv_nbmatchesl = np.tril(piv_nbmatches.values)
    piv_nbmatchesu = np.triu(piv_nbmatches.values)
    cmb_nbmatchesu = np.nan_to_num(piv_nbmatchesu) + np.nan_to_num(piv_nbmatchesl.T)
    cmb_nbmatchesl = cmb_nbmatchesu.T
    cmb_nbmatches = cmb_nbmatchesu + cmb_nbmatchesl
    piv_nbmatches[:] = np.where(cmb_nbmatches != 0., cmb_nbmatches, np.nan)
    piv_nbmatches = piv_nbmatches.loc[imgs, imgs]

    return piv_x, piv_y, piv_nbmatches


def plot_match_stats(tileid, img_list, csvfil, outpng, maxc, pdir=None):
    #
    if pdir == None:
        pdir = f"{procroot}tile_{tileid}/"
    
    piv_x, piv_y, piv_nbmatches = get_stats(pdir, img_list, csvfil, outpng, maxc)

    if False:
        f, axes = plt.subplots(1, 3) #, figsize=(40, 15))
        piv_x.hist(ax=axes[0])
        axes[0].set_xlim(-5,5)
        piv_y.hist(ax=axes[1])
        axes[1].set_xlim(-5,5)
        piv_nbmatches.hist(ax=axes[2])
        #axes[0].set_xlim(-,5)
        plt.savefig(f"{procdir}stats/ba/res_matches_hist.png")
        plt.show()
        plt.clf()

    # plot
    f, axes = plt.subplots(1, 3, figsize=(40, 15))
    sns.heatmap(piv_x, annot=True, fmt="5.1f", linewidths=.5, ax=axes[0], cmap='bwr',
                vmin=-maxc, vmax=maxc, cbar=False)
    axes[0].set_title('dx (meters)')
    # secondary_axis(location='right', functions=(lambda x: x[0], lambda x: x[0]))
    sns.heatmap(piv_y, annot=True, fmt="5.1f", linewidths=.5, ax=axes[1], cmap='bwr',
                vmin=-maxc, vmax=maxc, cbar=False)
    axes[1].set_title('dy (meters)')
    sns.heatmap(piv_nbmatches, annot=True, fmt="3.0f", linewidths=.5, ax=axes[2], cmap='viridis_r',
                vmin=0, vmax=500, cbar=False, yticklabels=False)
    axes[2].set_title('nb_matches')
    plt.suptitle("Median residuals value per NAC pair")
    plt.savefig(outpng)
    plt.show()

if __name__ == '__main__':

    sol = 'ba2/'
    #procdir = "/home/sberton2/Lavoro/projects/Lunar_SP/DM2/proc_test/tile_4/"
    procdir = "/explore/nobackup/people/sberton2/RING/code/sfs_helper/examples/Lunar_SP/CH3/proc/tile_0/"
    img_list = f"{procdir}../tile_0/final_selection_0.csv"
    csvfil = f"{procdir}stats/{sol}*match*.csv"
    outpng = f"{procdir}stats/{sol}res_matches_.png"
    maxc = 1
    # M1098567811LE, M1146576313LE
    
    plot_match_stats(None, img_list, csvfil, outpng, maxc, pdir=procdir)
    
    exit()

# -------------------------------------

# av_imgs = np.unique(np.hstack([df.img1.unique(), df.img2.unique()]))
# 
# means = {}
# medians = {}
# stds = {}
# nb_matches = {}
# 
# print(len(av_imgs))
# for img in av_imgs:
#     # print(img)
#     tmpdf = df[(df["img1"] == img) | (df["img2"] == img)]
#     tmpdf = tmpdf.sort_values(by='median')[['median', 'mean', 'std', 'nb_matches', 'nb_ba_matches']]
#     # y = [y.split() for x in tmpdf for y in re.sub('[\[\]\\n]', '', x).split("\s+")]
#     # print([float(x) for yi in y for x in yi if x != "..."])
#     # tmpdf[['median', 'mean']].hist()
#     means[img] = tmpdf.loc[:, 'mean'].mean()
#     medians[img] = tmpdf.loc[:, 'median'].mean()
#     stds[img] = tmpdf.loc[:, 'std'].mean()
#     nb_matches[img] = tmpdf.loc[:, 'nb_matches'].mean()
# 
# # only works because dicts are aligned, I think... warning!!
# df = pd.DataFrame([medians, means, stds, nb_matches]).T
# df.columns = ['median', 'mean', 'std', 'nb_matches']
# # print(df)
# 
# print(df.sort_values(by="mean", ascending=False).head())
# print(df.sort_values(by="median", ascending=False).head())
# print(df.sort_values(by="std", ascending=False).head())
# print(df.sort_values(by="nb_matches", ascending=True).head())
# 
# df.hist()
# plt.show()
# 
# cdf = df.loc[df['median'] < 5]
# print(len(cdf))
# cdf.hist()
# plt.show()
# # df = cdf.copy()
# 
# df.plot.scatter(x='nb_matches', y='median')
# plt.show()
# 
# df.plot.scatter(x='median', y='mean')
# plt.show()
# 
# df.plot.scatter(x='median', y='std')
# plt.show()
# 
# 
# # print(df)
# 
