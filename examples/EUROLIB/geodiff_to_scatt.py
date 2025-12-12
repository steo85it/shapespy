import glob

import geopandas as gpd
import numpy as np
import pandas as pd
from tqdm import tqdm

from examples.EUROLIB.icrf2pbf import icrf2pbf
from utils.coord_tools import sph2cart
from utils.util import angle_btw

local = False
if local:
    rootdir = "/home/sberton2/Lavoro/projects/EUROLIB/"
else:
    rootdir = "/explore/nobackup/people/sberton2/EUROLIB/"

crs_europa_lonlat = "+proj=lonlat +units=m +a=1560800 +b=1560800 +no_defs"
crs_europa_meters = "+proj=eqc +lat_ts=0 +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +a=1560800 +b=1560800 +units=m"

outdir = f"{rootdir}tight_out/"


def smallest_angle_difference(angle1, angle2):
    # Ensure both angles are between 0 and 360 degrees
    angle1 = angle1 % 360
    angle2 = angle2 % 360

    # Calculate the absolute difference between the angles
    diff = np.abs(angle1 - angle2)
    # Calculate the smaller difference considering the circular nature of angles
    return np.min(np.vstack([diff, 360 - diff]).T, axis=1)

def quaternion_multiply(quaternion1, quaternion0):
    """Return multiplication of two quaternions.

    >>> q = quaternion_multiply([1, -2, 3, 4], [-5, 6, 7, 8])
    >>> numpy.allclose(q, [-44, -14, 48, 28])
    True

    """
    x0, y0, z0, w0 = quaternion0
    x1, y1, z1, w1 = quaternion1
    return np.array((
         x1*w0 + y1*z0 - z1*y0 + w1*x0,
        -x1*z0 + y1*w0 + z1*x0 + w1*y0,
         x1*y0 - y1*x0 + z1*w0 + w1*z0,
        -x1*x0 - y1*y0 - z1*z0 + w1*w0), dtype=np.float64)


imgs_to_process = glob.glob(f"{rootdir}proc/*/landmarks_xy_*.txt")[:20]
centroids_df = {}
for lmfil in (pbar := tqdm(imgs_to_process, total=len(imgs_to_process))):
    img = lmfil.split('/landmarks_xy_')[-1].split('.')[0]
    # read landmarks
    df = pd.read_csv(lmfil)
    cols = ['et_sec_j2000', 'res_smithed_mpp', 'sc_eur_j2000_x',
                                   'sc_eur_j2000_y', 'sc_eur_j2000_z', 'quat_pds_0', 'quat_pds_1', 'quat_pds_2',
                                   'quat_pds_3', 'quat_smithed_0', 'quat_smithed_1', 'quat_smithed_2',
                                   'quat_smithed_3']
    centroids_df[img] = df.loc[0, cols].values.tolist()

    for v in ['pds', 'smithed']:
        lonlat = df.loc[:, [f"{v}_lon", f"{v}_lat"]].values
        meas_outer_poly = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lonlat[:, 0], lonlat[:, 1]),
                                           crs=crs_europa_lonlat
                                           ).dissolve().convex_hull
        meas_outer_poly = gpd.GeoDataFrame({'geometry': meas_outer_poly})
        centroid = meas_outer_poly.to_crs(crs_europa_meters).centroid.to_crs(crs_europa_lonlat)
        centroids_df[img].extend([centroid[0].x, centroid[0].y])

df = pd.DataFrame(centroids_df).T
cols.extend(['centroid_pds_lon', 'centroid_pds_lat', 'centroid_smithed_lon', 'centroid_smithed_lat'])
df.columns = cols
df['R'] = 1560.8e0  # km
for v in ['pds', 'smithed']:
    xyz_bf_iau = np.vstack(sph2cart(df.R.values.astype(float), df.loc[:, f'centroid_{v}_lon'].values.astype(float),
                                    df.loc[:, f'centroid_{v}_lat'].values.astype(float))).T
    df.loc[:, [f'centroid_{v}_iau_x', f'centroid_{v}_iau_y', f'centroid_{v}_iau_z']] = xyz_bf_iau

# check quaternions
# from scipy.spatial.transform import Rotation as R
# rot_pds = R.from_quat(df.loc[:, ['quat_pds_0', 'quat_pds_1', 'quat_pds_2', 'quat_pds_3']].values)
# rot_smithed = R.from_quat(df.loc[:, ['quat_smithed_0', 'quat_smithed_1', 'quat_smithed_2', 'quat_smithed_3']].values)
# rot_btw = []
# for row in range(len(rot_smithed)):
#     rot_btw.append(np.linalg.norm(R.from_quat(quaternion_multiply(quaternion1=rot_pds.as_quat()[row],
#                                                              quaternion0=rot_smithed.inv().as_quat()[row])).as_rotvec(),
#                                   axis=0))
# print(np.rad2deg(rot_btw))


# set RA, DEC, W from IAU conventions
#####################################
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
###########################

# compute rotation of s/c positions to inertial frame --> lonlat --> xyz
xyz_sc_iau = []
for row in df.iterrows():
    img, cols = row
    xyz_sc_j2000 = cols[['sc_eur_j2000_x', 'sc_eur_j2000_y', 'sc_eur_j2000_z']].values
    j2000_to_bf = icrf2pbf(np.array([cols.et_sec_j2000]), rotpar)[0]
    xyz_sc_iau.append(np.einsum('jk, k', j2000_to_bf, xyz_sc_j2000).T)

df.loc[:, ['sc_eur_iau_x', 'sc_eur_iau_y', 'sc_eur_iau_z']] = np.vstack(xyz_sc_iau)

sc_eur_iau = df.loc[:, ['sc_eur_iau_x', 'sc_eur_iau_y', 'sc_eur_iau_z']].values
cent_pds_iau = df.loc[:, [f'centroid_pds_iau_x', f'centroid_pds_iau_y', f'centroid_pds_iau_z']].values
cent_smithed_iau = df.loc[:, [f'centroid_smithed_iau_x', f'centroid_smithed_iau_y', f'centroid_smithed_iau_z']].values
sc_m_pds = sc_eur_iau - cent_pds_iau
sc_m_smithed = sc_eur_iau - cent_smithed_iau
ang_pds_smithed = angle_btw(sc_m_pds, sc_m_smithed)
df['angle_pds_smithed'] = np.rad2deg(ang_pds_smithed)
df['dist_cents_km'] = np.linalg.norm(cent_pds_iau - cent_smithed_iau, axis=1)
_ = df[['sc_eur_j2000_x', 'sc_eur_j2000_y', 'sc_eur_j2000_z']].values
df['dist_sc_eur'] = np.linalg.norm(_, axis=1)
print(df.loc[:, ['angle_pds_smithed', 'dist_cents_km', 'dist_sc_eur']])
exit()

# # get differences in reference case (PDS - SMITHED)
# pds_smith_diff = pds_lonlat.subtract(smithed_lonlat, fill_value=0)
# pds_smith_diff.lon = smallest_angle_difference(pds_lonlat.lon.values, smithed_lonlat.lon.values)
# print("rms pds-smithed:", pds_smith_diff.apply(rms).to_dict())
#
#
# exit()
#
# # get differences in other cases
# mcmc_smith_diff = {}
# for scen, data in json_data['mcmc'].items():
#     try:
#         scen = int(scen)
#     except:
#         continue
#     if scen > 99:
#         continue
#     mcmc_lonlat = pd.DataFrame(np.vstack(list(data.values())).T, columns=data.keys())
#     mcmc_lonlat.index.name = scen
#     tmp = mcmc_lonlat.subtract(smithed_lonlat, fill_value=0)
#     tmp.lon = smallest_angle_difference(mcmc_lonlat.lon.values, smithed_lonlat.lon.values)
#     mcmc_smith_diff[scen] = tmp
#     # print(f"rms mcmc_{scen}-smithed:", mcmc_smith_diff[scen].apply(rms).to_dict())
#
#     # fig, axes = plt.subplots(1, 2)
#     # im = axes[0].scatter(x=smithed_lonlat.lon, y=smithed_lonlat.lat, c=pds_smith_diff.lon)
#     # cbar = fig.colorbar(im, ax=axes[0])
#     # axes[0].set_title("pds-smithed")
#     # im = axes[1].scatter(x=smithed_lonlat.lon, y=smithed_lonlat.lat, c=tmp.lon)
#     # cbar = fig.colorbar(im, ax=axes[1])
#     # axes[1].set_title(f"mcmc#{scen}-smithed")
#     # plt.show()
#
# # compute rms of each case's diffs
# rms_diffs = pd.concat(mcmc_smith_diff, axis=1).apply(rms)
# max_diffs = pd.concat(mcmc_smith_diff, axis=1).apply(abs).apply(max)
# min_diffs = pd.concat(mcmc_smith_diff, axis=1).apply(abs).apply(min)
# # plot latlon differences (100 == pds)
# rms_diffs.loc[:, 'lon'].sort_index().plot(yerr=[min_diffs.loc[:, 'lon'].sort_index(), max_diffs.loc[:, 'lon'].sort_index()], label='lon')
# # rms_diffs.loc[:, 'lat'].sort_index().plot(yerr=[min_diffs.loc[:, 'lat'].sort_index(), max_diffs.loc[:, 'lat'].sort_index()], label='lat')
# rms_diffs.loc[:, 'lat'].sort_index().plot(label='lat')
#
# plt.axhline(y=pds_smith_diff.apply(rms).lat, color='orange', linestyle='-')
# plt.axhline(y=pds_smith_diff.apply(abs).apply(min).lat, color='orange', linestyle='--')
# plt.axhline(y=pds_smith_diff.apply(abs).apply(max).lat, color='orange', linestyle='--')
#
# plt.axhline(y=pds_smith_diff.apply(rms).lon, color='b', linestyle='-')
# plt.axhline(y=pds_smith_diff.apply(abs).apply(min).lon, color='b', linestyle='--')
# plt.axhline(y=pds_smith_diff.apply(abs).apply(max).lon, color='b', linestyle='--')
#
# plt.title(f'MCMC lib - Smithed ({img})')
# plt.xlabel('mcmc scenario')
# plt.ylabel('rms of differences (deg)')
# plt.legend()
# plt.savefig(f"{outdir}{img}.png")
# # plt.show()
# plt.clf()
# # exit()
