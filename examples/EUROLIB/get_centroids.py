import copy

import pandas as pd
import xarray as xr
import glob
import numpy as np
import geopandas as gpd
from tqdm import tqdm
from examples.EUROLIB.icrf2pbf import icrf2pbf
from utils.coord_tools import sph2cart

local = False

if local:
    rootdir = '/home/sberton2/Lavoro/projects/EUROLIB/'
else:
    rootdir = "/explore/nobackup/people/sberton2/EUROLIB/"

crs_europa_lonlat = "+proj=lonlat +units=m +a=1560800 +b=1560800 +no_defs"
crs_europa_meters = "+proj=eqc +lat_ts=0 +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +a=1560800 +b=1560800 +units=m"


def get_centroid(tif):
    ds = xr.load_dataset(tif)

    # raster outer shape to polygon
    ds = (ds.coarsen(x=100, boundary="trim").mean(skipna=True).
          coarsen(y=100, boundary="trim").mean(skipna=True))
    df = ds.to_dataframe().reset_index().loc[:, ['x', 'y']] * 1e-3

    meas_outer_poly = gpd.GeoDataFrame(geometry=gpd.points_from_xy(df.x, df.y)).dissolve().convex_hull
    meas_outer_poly = gpd.GeoDataFrame({'geometry': meas_outer_poly})
    return meas_outer_poly.centroid.values[0]


dfs = []
for vers in ['pds', 'smith']:

    centroids = {}

    if vers == 'pds':
        gtiffs = glob.glob(f"{rootdir}proc/*/prj_pds/*pds_map.tif")
    else:
        gtiffs = glob.glob(f"{rootdir}proc/*/prj_smithed/*smith_map.tif")

    # read images and compute centroids
    for tif in tqdm(gtiffs):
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

df_lonlat = dfs[0].merge(dfs[1], left_index=True, right_index=True)

# read s/c position and epo
lml = []
for lm in tqdm(glob.glob(f"{rootdir}proc/*/landmarks_xy_*.txt")):
    lml.append(pd.read_csv(lm, nrows=1))
df = pd.concat(lml)
df = df.set_index('imgid')
df = df.loc[:, ["et_sec_j2000", "sc_eur_j2000_x", "sc_eur_j2000_y", "sc_eur_j2000_z"]]

df_lonlat = df_lonlat.merge(df, left_index=True, right_index=True)

# set RA, DEC, W from IAU conventions
rotpar = {}
rotpar['ORIENT'] = {'ra': [268.08, 0.009, 0.], 'dec': [64.51, 0.003, 0.], 'w': [36.022, 101.3747235, 0.]}
# ampl, freq
rotpar['RA_ANGLES'] = {'freq': [], 'phase': [], 'ampl': np.array([0, 0, 0, 1.086, 0.060, 0.015, 0.009, 0.])}
rotpar['DEC_ANGLES'] = {'freq': [], 'phase': [], 'ampl': np.array([0, 0, 0, 0.468, 0.026, 0.007, 0.002, 0])}
rotpar['W_ANGLES'] = {'freq': [], 'phase': [], 'ampl': []}

# read iau librations and nutprec frequencies
iaurfil = f"aux/frame_iau.out"
iaurot_df = pd.read_csv(iaurfil, comment='#', header=None)
iaurot_df.columns = ['Frequency [deg/cent]', 'Phase [deg]', 'Amplitude [deg]']

# set IAU periodic terms
for ang in ['RA_ANGLES', 'DEC_ANGLES', 'W_ANGLES']:
    rotpar[ang]['freq'] = iaurot_df['Frequency [deg/cent]'].values
    rotpar[ang]['phase'] = iaurot_df['Phase [deg]'].values

rotpar['W_ANGLES']['ampl'] = iaurot_df['Amplitude [deg]'].values

# compute rotation to inertial frame --> lonlat --> xyz
df_lonlat['r'] = 1560.8  # km

# compute inertial position for pds and smith
for vers in ['pds', 'smith']:

    if vers == 'smith':
        rotpar['ORIENT'] = {'ra': [268.08, 0.009, 0.], 'dec': [64.51, 0.003, 0.], 'w': [36.054, 101.3747235, 0.]}

    xyz_bf_iau = np.vstack(
        sph2cart(df_lonlat.r.values, df_lonlat[f'{vers}_lat'].values, df_lonlat[f'{vers}_lon'].values)).T
    j2000_to_bf = icrf2pbf(df_lonlat.et_sec_j2000.values, rotpar)[0]
    xyz_j2000 = np.einsum('jk, lk', j2000_to_bf.T, xyz_bf_iau).T

    df_lonlat.loc[:, [f"{vers}_eur_j2000_x", f"{vers}_eur_j2000_y", f"{vers}_eur_j2000_z"]] = xyz_j2000

# compute inertial position for each mcmc
modelsdir = f"{rootdir}sample_outputs/"
for libmfil in glob.glob(f"{modelsdir}frame_*.out"):

    # reset rotpar to iau
    rotpar_libm = copy.deepcopy(rotpar)

    idx = libmfil.split('frame_')[-1].split('.')[0]

    libmod_df = pd.read_csv(libmfil, comment='#',
                            header=None)
    libmod_df.columns = ["Frequency [rad/s]", "Phase [rad]", "Amplitude [rad]"]
    libmod_df = libmod_df.applymap(np.rad2deg)
    libmod_df.loc[:, "Frequency [rad/s]"] = libmod_df.loc[:, "Frequency [rad/s]"].values * 86400. * 365.25 * 100.
    libmod_df.columns = ['Frequency [deg/cent]', 'Phase [deg]', 'Amplitude [deg]']

    # sum libration from PM perturbations to IAU terms
    for ang in ['W_ANGLES']:
        rotpar_libm[ang]['freq'] = rotpar_libm[ang]['freq'].tolist() + libmod_df['Frequency [deg/cent]'].values.tolist()
        rotpar_libm[ang]['freq'] = np.array(rotpar_libm[ang]['freq'])
        rotpar_libm[ang]['phase'] = rotpar_libm[ang]['phase'].tolist() + libmod_df['Phase [deg]'].values.tolist()
        rotpar_libm[ang]['phase'] = np.array(rotpar_libm[ang]['phase'])
        rotpar_libm[ang]['ampl'] = rotpar_libm[ang]['ampl'].tolist() + libmod_df['Amplitude [deg]'].values.tolist()
        rotpar_libm[ang]['ampl'] = np.array(rotpar_libm[ang]['ampl'])

    # compute rotation to xyz bf
    xyz_bf_smithed = np.vstack(
        sph2cart(df_lonlat.r.values, df_lonlat[f'smith_lat'].values, df_lonlat[f'smith_lon'].values)).T
    j2000_to_bf = icrf2pbf(df_lonlat.et_sec_j2000.values, rotpar_libm)[0]
    # apply rotation to coordinates --> xyz bf smithed --> xyz inertial (via mcmc, to measure residual angle "pointing-related")
    xyz_smith_mcmc_j2000 = np.einsum('jk, lk', j2000_to_bf.T, xyz_bf_smithed).T
    df_lonlat.loc[:, [f"{idx}_eur_j2000_x", f"{idx}_eur_j2000_y", f"{idx}_eur_j2000_z"]] = xyz_smith_mcmc_j2000

print(df_lonlat)


def get_distance(df, a, b):
    return np.linalg.norm([df[f'{a}_eur_j2000_x'] - df[f'{b}_eur_j2000_x'],
                           df[f'{a}_eur_j2000_y'] - df[f'{b}_eur_j2000_y'],
                           df[f'{a}_eur_j2000_z'] - df[f'{b}_eur_j2000_z']])

def get_angle2(df, a, b):

    veca = [df[f'{a}_eur_j2000_x'] - df[f'sc_eur_j2000_x'],
                    df[f'{a}_eur_j2000_y'] - df[f'sc_eur_j2000_y'],
                    df[f'{a}_eur_j2000_z'] - df[f'sc_eur_j2000_z']]

    vecb = [df[f'{b}_eur_j2000_x'] - df[f'sc_eur_j2000_x'],
                    df[f'{b}_eur_j2000_y'] - df[f'sc_eur_j2000_y'],
                    df[f'{b}_eur_j2000_z'] - df[f'sc_eur_j2000_z']]

    # print(veca/np.linalg.norm(veca)[:, np.newaxis])
    # print(veca)
    # exit()

    return np.rad2deg(np.arccos(np.dot(veca/np.linalg.norm(veca), vecb/np.linalg.norm(vecb))))*3600.

def get_angle(df, a, b):

    dist_sc_a = np.linalg.norm([df[f'{a}_eur_j2000_x'] - df[f'sc_eur_j2000_x'],
                           df[f'{a}_eur_j2000_y'] - df[f'sc_eur_j2000_y'],
                           df[f'{a}_eur_j2000_z'] - df[f'sc_eur_j2000_z']])

    return np.rad2deg(np.arcsin(get_distance(df, a, b)/ dist_sc_a))*3600.

df_lonlat['angdist_smith_pds'] = df_lonlat.apply(lambda x: get_angle2(x, 'smith', 'pds'), axis=1)

angdist_mcmc = {}
for i in range(100): # len(glob.glob(f"{modelsdir}frame_*.out"))): (iau, b22, i09 shouldn't count)
    angdist_mcmc[f'angdist_fr{i}_pds'] = df_lonlat.apply(lambda x: get_angle2(x, i, 'pds'), axis=1)

df_lonlat = pd.concat([df_lonlat, pd.DataFrame.from_dict(angdist_mcmc)], axis=1)
print(df_lonlat)

df_lonlat.to_pickle(f"{rootdir}proc/angular_distances.pkl")
df_lonlat.to_pickle(f"{rootdir}proc/angular_distances.parquet")