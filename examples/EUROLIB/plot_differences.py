import glob
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from sfs.processing import rms

local = False
if local:
    rootdir = "/home/sberton2/Lavoro/projects/EUROLIB/"
else:
    rootdir = "/explore/nobackup/people/sberton2/EUROLIB/"

outdir = f"{rootdir}tight_out/"


def smallest_angle_difference(angle1, angle2):
    # Ensure both angles are between 0 and 360 degrees
    angle1 = angle1 % 360
    angle2 = angle2 % 360

    # Calculate the absolute difference between the angles
    diff = np.abs(angle1 - angle2)
    # Calculate the smaller difference considering the circular nature of angles
    return np.min(np.vstack([diff, 360 - diff]).T, axis=1)


imgs_to_process = glob.glob(f"{outdir}*.json")
for lmfil in (pbar := tqdm(imgs_to_process, total=len(imgs_to_process))):
    img = lmfil.split('/')[-1].split('.')[0]
    # read json
    with open(lmfil, "r") as infile:
        json_data = json.load(infile)

    pds_lonlat = pd.DataFrame(np.vstack(list(json_data['pds'].values())).T, columns=json_data['pds'].keys())
    pds_lonlat.index.name = 'pds'
    smithed_lonlat = pd.DataFrame(np.vstack(list(json_data['smithed'].values())).T, columns=json_data['smithed'].keys())
    smithed_lonlat.index.name = 'smithed'
    # get differences in reference case (PDS - SMITHED)
    pds_smith_diff = pds_lonlat.subtract(smithed_lonlat, fill_value=0)
    pds_smith_diff.lon = smallest_angle_difference(pds_lonlat.lon.values, smithed_lonlat.lon.values)
    # print("rms pds-smithed:", pds_smith_diff.apply(rms).to_dict())

    # get differences in other cases
    mcmc_smith_diff = {}
    for scen, data in json_data['mcmc'].items():
        try:
            scen = int(scen)
        except:
            continue
        if scen > 99:
            continue
        mcmc_lonlat = pd.DataFrame(np.vstack(list(data.values())).T, columns=data.keys())
        mcmc_lonlat.index.name = scen
        tmp = mcmc_lonlat.subtract(smithed_lonlat, fill_value=0)
        tmp.lon = smallest_angle_difference(mcmc_lonlat.lon.values, smithed_lonlat.lon.values)
        mcmc_smith_diff[scen] = tmp
        # print(f"rms mcmc_{scen}-smithed:", mcmc_smith_diff[scen].apply(rms).to_dict())

        # fig, axes = plt.subplots(1, 2)
        # im = axes[0].scatter(x=smithed_lonlat.lon, y=smithed_lonlat.lat, c=pds_smith_diff.lon)
        # cbar = fig.colorbar(im, ax=axes[0])
        # axes[0].set_title("pds-smithed")
        # im = axes[1].scatter(x=smithed_lonlat.lon, y=smithed_lonlat.lat, c=tmp.lon)
        # cbar = fig.colorbar(im, ax=axes[1])
        # axes[1].set_title(f"mcmc#{scen}-smithed")
        # plt.show()

    # compute rms of each case's diffs
    rms_diffs = pd.concat(mcmc_smith_diff, axis=1).apply(rms)
    max_diffs = pd.concat(mcmc_smith_diff, axis=1).apply(abs).apply(max)
    min_diffs = pd.concat(mcmc_smith_diff, axis=1).apply(abs).apply(min)
    # plot latlon differences (100 == pds)
    rms_diffs.loc[:, 'lon'].sort_index().plot(yerr=[min_diffs.loc[:, 'lon'].sort_index(), max_diffs.loc[:, 'lon'].sort_index()], label='lon')
    # rms_diffs.loc[:, 'lat'].sort_index().plot(yerr=[min_diffs.loc[:, 'lat'].sort_index(), max_diffs.loc[:, 'lat'].sort_index()], label='lat')
    rms_diffs.loc[:, 'lat'].sort_index().plot(label='lat')

    plt.axhline(y=pds_smith_diff.apply(rms).lat, color='orange', linestyle='-')
    plt.axhline(y=pds_smith_diff.apply(abs).apply(min).lat, color='orange', linestyle='--')
    plt.axhline(y=pds_smith_diff.apply(abs).apply(max).lat, color='orange', linestyle='--')

    plt.axhline(y=pds_smith_diff.apply(rms).lon, color='b', linestyle='-')
    plt.axhline(y=pds_smith_diff.apply(abs).apply(min).lon, color='b', linestyle='--')
    plt.axhline(y=pds_smith_diff.apply(abs).apply(max).lon, color='b', linestyle='--')

    plt.title(f'MCMC lib - Smithed ({img})')
    plt.xlabel('mcmc scenario')
    plt.ylabel('rms of differences (deg)')
    plt.legend()
    plt.savefig(f"{outdir}{img}.png")
    # plt.show()
    plt.clf()
    # exit()
