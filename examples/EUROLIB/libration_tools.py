import copy

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from examples.EUROLIB.icrf2pbf import icrf2pbf
from utils.coord_tools import sph2cart, cart2sph


def get_centroid(tif):
    ds = xr.load_dataset(tif)

    # raster outer shape to polygon
    ds = (ds.coarsen(x=100, boundary="trim").mean(skipna=True).
          coarsen(y=100, boundary="trim").mean(skipna=True))
    df = ds.to_dataframe().reset_index().loc[:, ['x', 'y']] * 1e-3

    meas_outer_poly = gpd.GeoDataFrame(geometry=gpd.points_from_xy(df.x, df.y)).dissolve().convex_hull
    meas_outer_poly = gpd.GeoDataFrame({'geometry': meas_outer_poly})
    return meas_outer_poly.centroid.values[0]


def add_librations_from_file(rotpar_in, libmfil):

    # reset rotpar to iau
    rotpar_libm = copy.deepcopy(rotpar_in)

    libmod_df = pd.read_csv(libmfil, comment='#',
                            header=None)
    libmod_df.columns = ["Frequency [rad/s]", "Phase [rad]", "Amplitude [rad]"]
    libmod_df = libmod_df.applymap(np.rad2deg)
    libmod_df.loc[:, "Frequency [rad/s]"] = libmod_df.loc[:, "Frequency [rad/s]"].values * 86400. * 365.25 * 100.
    libmod_df.columns = ['Frequency [deg/cent]', 'Phase [deg]', 'Amplitude [deg]']

    # sum libration from PM perturbations to IAU terms
    for ang in ['W_ANGLES']:
        rotpar_libm[ang]['freq'] = rotpar_libm[ang]['freq'].tolist() + libmod_df[
            'Frequency [deg/cent]'].values.tolist()
        rotpar_libm[ang]['freq'] = np.array(rotpar_libm[ang]['freq'])
        rotpar_libm[ang]['phase'] = rotpar_libm[ang]['phase'].tolist() + libmod_df['Phase [deg]'].values.tolist()
        rotpar_libm[ang]['phase'] = np.array(rotpar_libm[ang]['phase'])
        rotpar_libm[ang]['ampl'] = rotpar_libm[ang]['ampl'].tolist() + libmod_df['Amplitude [deg]'].values.tolist()
        rotpar_libm[ang]['ampl'] = np.array(rotpar_libm[ang]['ampl'])

    return rotpar_libm


def bf_to_j2000(rotpar, rlatlon, epoch):

    # compute rotation to xyz bf
    xyz_bf = np.vstack(sph2cart(rlatlon[:, 0], rlatlon[:, 1], rlatlon[:, 2])).T
    j2000_to_bf = icrf2pbf(epoch, rotpar)[0]
    # apply rotation to coordinates --> xyz bf smithed --> xyz inertial (via mcmc, to measure residual angle "pointing-related")
    xyz_smith_mcmc_j2000 = np.einsum('jk, lk', j2000_to_bf.T, xyz_bf).T

    return xyz_smith_mcmc_j2000


def j2000_to_bf(rotpar, xyz_j2000, epoch):
    """
    Rotate vector from inertial J2000 cartesian coordinates to r, lat, lon body fixed given a frame

    Parameters
    ----------
    rotpar: dict, rotation parameters
    xyz_j2000: array, Nx3
    epoch: array, N

    Returns rho, lat, lon
    -------

    """
    # compute rotation to xyz bf
    j2000_to_bf = icrf2pbf(epoch, rotpar)[0]
    # apply rotation to coordinates --> xyz bf smithed --> xyz inertial (via mcmc, to measure residual angle "pointing-related")
    xyz_bf = np.einsum('jk, lk', j2000_to_bf, xyz_j2000).T
    return cart2sph(xyz_bf)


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

    return np.rad2deg(np.arccos(np.dot(veca / np.linalg.norm(veca), vecb / np.linalg.norm(vecb)))) * 3600.


def get_angle3(sc_eur_j2000, a_eur_j2000_x, b_eur_j2000_x):

    veca = a_eur_j2000_x - sc_eur_j2000
    vecb = b_eur_j2000_x - sc_eur_j2000

    return np.rad2deg(np.arccos(np.einsum('ij, ij -> i',
                                            veca / np.linalg.norm(veca, axis=1)[:, np.newaxis],
                                       vecb / np.linalg.norm(vecb, axis=1)[:, np.newaxis]))) * 3600.


def get_angle(df, a, b):
    dist_sc_a = np.linalg.norm([df[f'{a}_eur_j2000_x'] - df[f'sc_eur_j2000_x'],
                                df[f'{a}_eur_j2000_y'] - df[f'sc_eur_j2000_y'],
                                df[f'{a}_eur_j2000_z'] - df[f'sc_eur_j2000_z']])

    return np.rad2deg(np.arcsin(get_distance(df, a, b) / dist_sc_a)) * 3600.


def define_iau_frame(smithed=False):
    # set RA, DEC, W from IAU conventions
    rotpar = {}
    if smithed:
        rotpar['ORIENT'] = {'ra': [268.08, 0.009, 0.], 'dec': [64.51, 0.003, 0.], 'w': [36.054, 101.3747235, 0.]}
    else:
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

    return rotpar
