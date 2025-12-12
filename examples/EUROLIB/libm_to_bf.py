import glob
import json
import os
import copy

import numpy as np
import pandas as pd
from tqdm import tqdm

from examples.EUROLIB.icrf2pbf import icrf2pbf
from utils.coord_tools import sph2cart, cart2sph

local = False
if local:
    rootdir = "/home/sberton2/Lavoro/projects/EUROLIB/"
    lmdir = f"{rootdir}proc_pgda/landmarks_out/"
else:
    rootdir = "/explore/nobackup/people/sberton2/EUROLIB/"
    lmdir = f"{rootdir}proc/*/"

modelsdir = f"{rootdir}tight_sample_outputs/"
outdir = f"{rootdir}tight_out/"
os.makedirs(outdir, exist_ok=True)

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

# cycle on list of images
imgs_to_process = glob.glob(f"{lmdir}landmarks_xy_*.txt")[:]
for lmfil in (pbar := tqdm(imgs_to_process, total=len(imgs_to_process))):

    img = lmfil.split('/landmarks_xy_')[-1].split('.')[0]
    pbar.set_description(img)

    # check if image already processed
    if os.path.exists(f"{outdir}{img}.json"):
        continue

    results_dict = {}

    df = pd.read_csv(lmfil)
    epoch = df.loc[0, 'et_sec_j2000']

    # read set of coordinates --> lonlat
    # lon in [-180,180), lat in [-90, 90)
    pds_lonlat = df.loc[:, ['pds_lon', 'pds_lat']]
    smithed_lonlat = df.loc[:, ['smithed_lon', 'smithed_lat']]
    results_dict['smithed'] = {'lon': smithed_lonlat.smithed_lon.values.tolist(),
                               'lat': smithed_lonlat.smithed_lat.values.tolist()}
    results_dict['pds'] = {'lon': pds_lonlat.pds_lon.values.tolist(), 'lat': pds_lonlat.pds_lat.values.tolist()}

    # compute rotation to inertial frame --> lonlat --> xyz
    pds_lonlat['r'] = 1560.8  # km
    xyz_bf_iau = np.vstack(sph2cart(pds_lonlat.r, pds_lonlat.pds_lat, pds_lonlat.pds_lon)).T
    j2000_to_bf = icrf2pbf(np.array([epoch]), rotpar)[0]
    xyz_j2000 = np.einsum('jk, lk', j2000_to_bf.T, xyz_bf_iau).T

    # read rotation from mcmc libration scenario
    results_dict['mcmc'] = {}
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
        j2000_to_bf = icrf2pbf(np.array([epoch]), rotpar_libm)[0]
        # apply rotation to coordinates --> xyz inertial --> xyz bf --> new lonlat (make sure about ranges)
        xyz_mcmc_df = np.einsum('jk, lk', j2000_to_bf, xyz_j2000).T
        rho, mcmc_lat, mcmc_lon = cart2sph(xyz_mcmc_df)

        results_dict['mcmc'][idx] = {'lon': np.rad2deg(mcmc_lon).tolist(), 'lat': np.rad2deg(mcmc_lat).tolist()}

    # save to json
    with open(f"{outdir}{img}.json", "w") as outfile:
        json.dump(results_dict, outfile, indent=4, sort_keys=False)
