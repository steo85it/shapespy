import pandas as pd
import glob
import numpy as np
import geopandas as gpd
from tqdm import tqdm
from examples.EUROLIB.icrf2pbf import icrf2pbf
from examples.EUROLIB.libration_tools import get_centroid, add_librations_from_file, bf_to_j2000, get_angle2, \
    define_iau_frame
from utils.coord_tools import sph2cart

if __name__ == '__main__':

    local = True

    if local:
        rootdir = '/home/sberton2/Lavoro/projects/EUROLIB/'
    else:
        rootdir = "/explore/nobackup/people/sberton2/EUROLIB/"

    procdir = f"{rootdir}proc_vger/"
    dfout = f"{procdir}angdist_voy"

    crs_europa_lonlat = "+proj=lonlat +units=m +a=1560800 +b=1560800 +no_defs"
    crs_europa_meters = "+proj=eqc +lat_ts=0 +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +a=1560800 +b=1560800 +units=m"

    dfs = []
    for vers in ['pds', 'smith']:

        centroids = {}

        if vers == 'pds':
            gtiffs = glob.glob(f"{procdir}*/prj_pds/*pds_map.tif")[:]
        else:
            gtiffs = glob.glob(f"{procdir}*/prj_smithed/*smith_map.tif")[:]

        # read images and compute centroids
        for tif in tqdm(gtiffs):
            try:
                imgid = tif.split('/')[-1].split(f'_{vers}_map.')[0]
                centroids[imgid] = get_centroid(tif)
            except:
                continue

        # rearrange centroids and convert to lonlat
        df = pd.DataFrame.from_dict(centroids, orient='index', columns=['point'])
        ip_gpd = gpd.GeoDataFrame(df, geometry='point')
        ip_gpd.set_crs(crs_europa_meters, inplace=True)
        # print(ip_pds_gpd.crs)
        df_lonlat = ip_gpd.to_crs(crs_europa_lonlat).reset_index(names=['imgid'])
        df_lonlat = np.vstack([(id, x, y) for id, x, y in zip(df_lonlat.imgid, df_lonlat.point.x, df_lonlat.point.y)])
        df_lonlat = pd.DataFrame(df_lonlat, columns=['imgid', f'{vers}_lon', f'{vers}_lat'])
        df_lonlat = df_lonlat.set_index('imgid', inplace=False).astype(
            dtype={f"{vers}_lon": "float", f"{vers}_lat": "float"})
        dfs.append(df_lonlat)

    # combine pds and smithed centroids in single table/df
    df_lonlat = dfs[0].merge(dfs[1], left_index=True, right_index=True)

    # read s/c position and epo
    lml = []
    for lm in tqdm(glob.glob(f"{procdir}*/landmarks_xy_*.txt")):
        lml.append(pd.read_csv(lm, nrows=1))
    df = pd.concat(lml)
    df = df.set_index('imgid')
    df = df.loc[:, ["et_sec_j2000", "sc_eur_j2000_x", "sc_eur_j2000_y", "sc_eur_j2000_z"]]

    # add sc state and epochs to centroids df
    df_lonlat = df_lonlat.merge(df, left_index=True, right_index=True)

    # compute rotation to inertial frame --> lonlat --> xyz
    df_lonlat['r'] = 1560.8  # km

    # compute inertial position for pds and smith
    for vers in ['pds', 'smith']:

        if vers == 'smith':
            rotpar = define_iau_frame(smithed=True)
        else:
            rotpar = define_iau_frame(smithed=False)

        xyz_bf_iau = np.vstack(
            sph2cart(df_lonlat.r.values, df_lonlat[f'{vers}_lat'].values, df_lonlat[f'{vers}_lon'].values)).T
        j2000_to_bf = icrf2pbf(df_lonlat.et_sec_j2000.values, rotpar)[0]
        xyz_j2000 = np.einsum('jk, lk', j2000_to_bf.T, xyz_bf_iau).T

        df_lonlat.loc[:, [f"{vers}_eur_j2000_x", f"{vers}_eur_j2000_y", f"{vers}_eur_j2000_z"]] = xyz_j2000

    # compute inertial position for each mcmc (starting from smithed frame)
    modelsdir = f"{rootdir}sample_outputs/"
    rotpar = define_iau_frame(smithed=True)
    for libmfil in glob.glob(f"{modelsdir}frame_*.out")[:]:
        idx = libmfil.split('frame_')[-1].split('.')[0]
        rlatlon = np.vstack([df_lonlat.r.values, df_lonlat[f'smith_lat'].values, df_lonlat[f'smith_lon'].values]).T
        xyz_smith_mcmc_j2000 = bf_to_j2000(rotpar=add_librations_from_file(rotpar, libmfil),
                                           rlatlon=rlatlon,
                                           epoch=df_lonlat.et_sec_j2000.values)
        df_lonlat.loc[:, [f"{idx}_eur_j2000_x", f"{idx}_eur_j2000_y", f"{idx}_eur_j2000_z"]] = xyz_smith_mcmc_j2000

    df_lonlat['angdist_smith_pds'] = df_lonlat.apply(lambda x: get_angle2(x, 'smith', 'pds'), axis=1)

    angdist_mcmc = {}
    for i in range(100):
        angdist_mcmc[f'angdist_fr{i}_pds'] = df_lonlat.apply(lambda x: get_angle2(x, i, 'pds'), axis=1)

    print(df_lonlat)

    print(angdist_mcmc)
    print(pd.DataFrame.from_dict(angdist_mcmc))
    df_lonlat = pd.concat([df_lonlat, pd.DataFrame.from_dict(angdist_mcmc)], axis=1)
    print(df_lonlat)
    df_lonlat.to_pickle(f"{dfout}.pkl")
    df_lonlat.to_parquet(f"{dfout}.parquet")
