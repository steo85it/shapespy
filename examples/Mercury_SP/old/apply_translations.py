import os
from itertools import combinations

import numpy as np

from examples.Mercury_SP.optimal_translations import minimize_transl, apply_transform
import pandas as pd

cwd = "/home/ste/NASA/TG21/SP75/211109/align4/" # "/home/sberton2/tmp/SP75/211109/"

if __name__ == '__main__':

    niter = 3
    ntiles = 25

    tiles = range(ntiles)
    tile_combs=combinations(tiles,2)
    # tile_combs = combinations(tiles, 2)



    #check amplitude of corrections
    trans_list=[]
    for iter in range(niter):
        if iter == 0: # hack for stupid mistake
            ntiles = 24
            tiles = range(ntiles)
        else:
            ntiles = 25
            tiles = range(ntiles)
        df_transl = pd.read_pickle(f'{cwd}df_transl_{iter}.pkl')
        df_transl.index = [f'{comb}' for comb in
                           combinations(tiles, 2)]  # WARNING: if tile_combs is used before this, it results in [] here
        df_transl.columns = ['dx', 'dy', 'dz']
        df_transl = df_transl[df_transl.any(axis=1)]
        tmp = minimize_transl(df_transl,ntiles)
        if iter == 0: # hack for stupid mistake
            tmp.loc[24,:] = [0 , 0 , 0]
        trans_list.append(tmp)
        # print(trans_list)

    # print(trans_list)
    # print(len(trans_list))
    total = 0
    for ele in range(0, len(trans_list)):
        print(f"{ele} xyz.abs_sum: {trans_list[ele].abs().sum(axis=0).values}")
        total = total + trans_list[ele]
    # since z is not updated among iters, here we take just the last iter's solution
    total.loc[:,'dz'] = trans_list[-1].values[:,-1]
    print(total)
    min_transl = total.values

    transf_mat = np.identity(4)
    for i in range(len(min_transl)):
        transf_mat[:-1,-1] = min_transl[i,:]
        print(transf_mat)
        print(f"{cwd}transform.txt")
        np.savetxt(f'{cwd}transform.txt',transf_mat)
        if not os.path.exists(f'{cwd}transZ{niter}'):
            os.makedirs(f'{cwd}transZ{niter}')
        apply_transform(cwd, f'sfs_to_usgs/t{i}-align-DEM.tif',out=f'{cwd}transZ{niter}/trans_t{i}-DEM.tif')

    print(f"Done! Now open `stereo_gui trans{niter}/trans_t*-DEM.tif` to generate `sub2` version for next iter.")