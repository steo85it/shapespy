import os
import shutil
import time
from itertools import combinations

import numpy as np

from utils.slurm_tools import call_script
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr

cwd = "/home/ste/NASA/TG21/SP75/211109/align4/" # "/home/sberton2/tmp/SP75/211109/"
asp_bin = "/home/ste/.local/opt/StereoPipeline-3.0.0-2021-12-01-x86_64-Linux/bin/"

def pcalign_pairs(input,tile_combs):
    translation_list=[]
    for comb in tile_combs:
        # these ifs only apply to a 25-tiles map
        if (comb[0] not in [4,9,14,19,24]) & (abs(comb[1] - comb[0]) not in [1, 5, 6]):
            print(f"Imposed! No intersection btw {comb}")
            translation_list.append(np.zeros(3))
        elif (comb[0] in [4,9,14,19,24]) & (abs(comb[1] - comb[0]) != 5):
            print(f"Imposed! No intersection btw {comb}")
            translation_list.append(np.zeros(3))
        else:
            try:
                call_script(dirnam=f'{cwd}', script=f'{asp_bin}pc_align',
                          # args=[f'{input}{comb[0]}-align-DEM_sub2.tif',f'{input}{comb[1]}-align-DEM_sub2.tif',
                          args = [f'{input}{comb[0]}-DEM_sub2.tif', f'{input}{comb[1]}-DEM_sub2.tif',
                                  #'--initial-transform-from-hillshading', 'translation',
                                  '--max-displacement', '2000', '--highest-accuracy','--compute-translation-only'])
                translation_list.append(pd.read_csv(f"{cwd}run/run-transform.txt", header=None, sep="\s+").loc[:2,3].values)
            except:
                print(f"Issue or no intersection btw {comb}")
                translation_list.append(np.zeros(3))

    df_transl=pd.DataFrame(translation_list)

    print(df_transl)
    df_transl.to_pickle(f'{cwd}df_transl_{niter}.pkl')


def apply_transform(cwd, path,out=""):
        call_script(dirnam=f'{cwd}', script=f'{asp_bin}pc_align', args=[path, path, '--save-transformed-source-points', '--max-displacement', '-1',
                                                              '--initial-transform','transform.txt','--num-iterations','0',
                                                              '-o','trans/run'])
        call_script(dirnam=f'{cwd}', script=f'{asp_bin}point2dem', args=['--tr', '250', '--search-radius-factor', '2',
                                                              'trans/run-trans_source.tif'])
        shutil.move(f'{cwd}trans/run-trans_source-DEM.tif', f'{out}')

def minimize_transl(df_transl,ntiles):

    row = []
    col = []
    val = []
    for idx, comb in enumerate(df_transl.index):

        for i in range(3):
            t0 = int(comb.split(',')[0][1:])
            t1 = int(comb.split(',')[1][:-1])

            row.append(i*len(df_transl)+idx)
            col.append(i*ntiles+t0)
            val.append(-1)

            row.append(i*len(df_transl)+idx)
            col.append(i*ntiles+t1)
            val.append(1)

    print(np.array(row))
    print(np.array(col))
    print(np.array(val))

    Amat = csr_matrix((val, (row, col)), dtype=np.float32, shape=(3*len(df_transl), 3*ntiles))
    print(Amat)

    bmat = np.hstack([df_transl.dx.values,df_transl.dy.values,df_transl.dz.values])
    print(bmat)

    obs_weights = np.ones((3*len(df_transl),3*len(df_transl)))

    # N = (Amat.transpose() * obs_weights * Amat) # .todense()  # ATPA
    # print(N)
    #
    # # project arc par on global pars
    # ATA = csr_matrix(N[:, :])
    # print(ATA.shape)
    # ATB = bmat

    # tmp = np.linalg.pinv(ATA.todense()) * ATB
    # tmp = np.linalg.pinv(ATA.todense()) * ATB
    # print(tmp)
    sol = lsqr(Amat, bmat, damp=0, show=True, iter_lim=100000,
               # atol=1.e-8 / AccOpt.get("sigma_0"), btol=1.e-8 / AccOpt.get("sigma_0"),
               calc_var=True)
    print(sol)

    sol = sol[0].reshape(3,-1).T
    min_transl = pd.DataFrame(sol,columns=['dx','dy','dz'])
    return min_transl

if __name__ == '__main__':

    new_pc_align = True
    niter = 4
    ntiles = 25

    start = time.time()

    tiles = range(ntiles)
    tile_combs=combinations(tiles,2)
    # tile_combs = combinations(tiles, 2)

    if new_pc_align:
        if niter == 0:
            pcalign_pairs(input="sfs_to_usgs/t",tile_combs=tile_combs)
        else:
            pcalign_pairs(input=f"trans{niter-1}/trans_t",tile_combs=tile_combs)

    df_transl = pd.read_pickle(f'{cwd}df_transl_{niter}.pkl')

    #check amplitude of corrections
    for iter in range(niter):
        print(iter, pd.read_pickle(f'{cwd}df_transl_{iter}.pkl').sum())

    df_transl.index=[f'{comb}' for comb in combinations(tiles,2)] # WARNING: if tile_combs is used before this, it results in [] here
    df_transl.columns=['dx','dy','dz']
    print(df_transl)
    df_transl = df_transl[df_transl.any(axis=1)]

    min_transl = minimize_transl(df_transl, ntiles)
    print(min_transl)

    transf_mat = np.identity(4)
    for i in range(len(min_transl)):
        transf_mat[:-2,-1] = min_transl.values[i,:-1]  # no z applied
        print(transf_mat)
        print(f"{cwd}transform.txt")
        np.savetxt(f'{cwd}transform.txt',transf_mat)
        if not os.path.exists(f'{cwd}trans{niter}'):
            os.makedirs(f'{cwd}trans{niter}')
        if niter == 0:
            apply_transform(cwd, f'sfs_to_usgs/t{i}-align-DEM.tif',out=f'{cwd}trans{niter}/trans_t{i}-DEM.tif')
        else:
            apply_transform(cwd, f'trans{niter-1}/trans_t{i}-DEM.tif', out=f'{cwd}trans{niter}/trans_t{i}-DEM.tif')

    end = time.time()
    print(f"Done after {end-start} sec! Now open `stereo_gui trans{niter}/trans_t*-DEM.tif` to generate `sub2` version for next iter.")


