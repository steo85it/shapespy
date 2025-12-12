import glob

import numpy as np
import pandas as pd
import geopandas as gpd
from tqdm import tqdm

from examples.EUROLIB.libration_tools import get_centroid, add_librations_from_file, bf_to_j2000, j2000_to_bf, \
    get_angle3, define_iau_frame


def get_dangle(centfil, libmfil=None, base_model='IAU'):

    return_dict = {}

    # centfil contains centroids lonlat pds, centroids lonlat smithed, epochs, sc_pos
    cent_df = pd.read_csv(centfil, sep=',')

    # retrieve sc position and distance from surface
    sc_eur_j2000 = cent_df.loc[:, ['sc_eur_j2000_x', 'sc_eur_j2000_y', 'sc_eur_j2000_z']].values
    # sc_eur_dist = np.linalg.norm(sc_eur_j2000, axis=1)

    # get base_model
    if base_model == 'IAU':
        rotpar_base = define_iau_frame(smithed=False)
    else:
        print("* Only base_model = 'IAU' currently implemented.")
        exit()

    # rotate pds to xyz inertial j2000
    rlatlon_pds = np.vstack([cent_df.r.values, cent_df[f'pds_lat'].values, cent_df[f'pds_lon'].values]).T
    xyz_pds_j2000 = bf_to_j2000(rotpar=rotpar_base,
                                       rlatlon=rlatlon_pds,
                                       epoch=cent_df.et_sec_j2000.values)

    if libmfil != None:
        # rotate pds_j2000 with rotmat to new bf --> lonlat --> compare to smithed --> dlon, dlat
        rotpar_libm = add_librations_from_file(rotpar_base, libmfil)
        rho, lat, lon = j2000_to_bf(rotpar_libm, xyz_pds_j2000, cent_df.et_sec_j2000.values)
        return_dict['dlat_libm_smithed'] = lat - cent_df[f'pds_lat'].values
        return_dict['dlon_libm_smithed'] = lon - cent_df[f'pds_lon'].values
    else:
        rho, lat, lon = j2000_to_bf(rotpar_base, xyz_pds_j2000, cent_df.et_sec_j2000.values)
        return_dict['dlat_pds_smithed'] = lat - cent_df[f'pds_lat'].values
        return_dict['dlon_pds_smithed'] = lon - cent_df[f'pds_lon'].values

    # define rotmat_libm from framefil (frame + base_model=iau/bills)
    if base_model == 'IAU':
        rotpar_iau_smithed = define_iau_frame(smithed=True)
    else:
        print("* Only base_model = 'IAU' currently implemented.")
        exit()

    # rotate smithed to xyz inertial j2000 with base_model (W0*) and/or with rotmat_libm (W0*)
    rlatlon_smithed = np.vstack([cent_df.r.values, cent_df[f'smith_lat'].values, cent_df[f'smith_lon'].values]).T

    if libmfil != None:
        rotpar_libm_smithed = add_librations_from_file(rotpar_iau_smithed, libmfil)

        xyz_smith_libm_j2000 = bf_to_j2000(rotpar=rotpar_libm_smithed,
                                           rlatlon=rlatlon_smithed,
                                           epoch=cent_df.et_sec_j2000.values)

        # get angular distance from sc
        return_dict['angdist_libm_pds'] = get_angle3(sc_eur_j2000, xyz_smith_libm_j2000, xyz_pds_j2000)

    else:
        xyz_smithed_j2000 = bf_to_j2000(rotpar=rotpar_iau_smithed,
                                           rlatlon=rlatlon_smithed,
                                           epoch=cent_df.et_sec_j2000.values)
        return_dict['angdist_smith_pds'] = get_angle3(sc_eur_j2000, xyz_smithed_j2000, xyz_pds_j2000)

    return pd.DataFrame.from_dict(return_dict)

if __name__ == '__main__':

    local = True

    if local:
        rootdir = '/home/sberton2/Lavoro/projects/EUROLIB/'
    else:
        rootdir = "/explore/nobackup/people/sberton2/EUROLIB/"

    modelsdir = f"{rootdir}sample_outputs/"
    procdir = f"{rootdir}proc/"

    crs_europa_lonlat = "+proj=lonlat +units=m +a=1560800 +b=1560800 +no_defs"
    crs_europa_meters = "+proj=eqc +lat_ts=0 +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +a=1560800 +b=1560800 +units=m"

    dfs = []
    for vers in ['pds', 'smith']:

        centroids = {}

        if vers == 'pds':
            gtiffs = glob.glob(f"{rootdir}proc/E4ESGLOMAP01/prj_pds/*pds_map.tif")
        else:
            gtiffs = glob.glob(f"{rootdir}proc/E4ESGLOMAP01/prj_smithed/*smith_map.tif")

        # read images and compute centroids
        for tif in gtiffs:
            imgid = tif.split('/')[-1].split(f'_{vers}_map.')[0]
            centroids[imgid] = get_centroid(tif)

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
    centfil = dfs[0].merge(dfs[1], left_index=True, right_index=True)

    # read s/c position and epo
    lml = []
    for lm in tqdm(glob.glob(f"{rootdir}proc_pgda/landmarks_out/landmarks_xy_*.txt")):
        lml.append(pd.read_csv(lm, nrows=1))
    df = pd.concat(lml)
    df = df.set_index('imgid')
    df = df.loc[:, ["et_sec_j2000", "sc_eur_j2000_x", "sc_eur_j2000_y", "sc_eur_j2000_z"]]

    # add sc state and epochs to centroids df
    centfil = centfil.merge(df, left_index=True, right_index=True)

    centfil['r'] = 1560.8  # km

    centfil.to_csv(f"{procdir}test.csv")

    libmfil = f"{modelsdir}frame_20.out"

    print(get_dangle(centfil=f"{procdir}test.csv"))
    print(get_dangle(centfil=f"{procdir}test.csv", libmfil=libmfil))