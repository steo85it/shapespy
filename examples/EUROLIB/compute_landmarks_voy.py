import os
import shutil

from time import time

import spiceypy as spice
import geopandas as gpd
from shapely import Point
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import pyplot as plt

from utils.download_img import download_img
from sfs.preprocessing import pds3_to_df

# define projection
from isis.functions import set_isis, cam2map, calibrate_voy

local = True
parallel = False

crs_europa_lonlat = "+proj=lonlat +units=m +a=1560800 +b=1560800 +no_defs"
crs_europa_meters = "+proj=eqc +lat_ts=0 +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +a=1560800 +b=1560800 +units=m"

if local:
    rootdir = "/home/sberton2/Lavoro/projects/EUROLIB/"
    isisdir = "/home/sberton2/.local/share/spack/opt/spack/linux-linuxmint20-icelake/gcc-9.3.0/miniconda3-23.1.0-ea3utcgp3ox657difqk4z5hatopjwpmj/envs/isis/"
    isisdata = "/home/sberton2/Scaricati/ISIS3/ISISDATA/"
else:
    rootdir = "/explore/nobackup/people/sberton2/EUROLIB/"
    isisdir = "/explore/nobackup/people/sberton2/.conda/envs/isis72/"
    isisdata = "/explore/nobackup/people/sberton2/isis-data/"

procdir = f"{rootdir}proc_vger/"
datadir = f"{rootdir}data_vger/"
import_index = True
pds_index_name = "cumindex_voy"
set_isis(isisdir, isisdata)

if __name__ == '__main__':

    if not os.path.exists(f'{procdir}'):
        os.mkdir(f'{procdir}')
    if not os.path.exists(f'{datadir}'):
        os.mkdir(f'{datadir}')

    # only needed once, to import index
    if import_index:
        cumindex_df = pds3_to_df(rootdir, pds_index_name, instrument='VOY')
    # just read pkl
    else:
        cumindex_df = pd.read_pickle(rootdir + pds_index_name + '.pkl')

    imgsel = cumindex_df.loc[cumindex_df.TARGET_NAME.str.contains("EUROPA")][:]

    # download useful images
    # generate download path
    imgsel.loc[:, 'IMAGE_FILE_NAME'] = imgsel.loc[:, 'IMAGE_FILE_NAME'].str.strip().str.replace("[","/"). \
        str.replace("A.", "A/").str.replace("]", "/")
    imgsel.loc[:, 'IMAGE_FILE_NAME'] = imgsel.loc[:, 'IMAGE_VOLUME_ID'].str.lower().str.strip() + imgsel['IMAGE_FILE_NAME'].str.lower()
    imgsel_names = [x.split('/')[-1].split('.')[0]
                    for x in imgsel['IMAGE_FILE_NAME'].str.lower()]
    imgsel_prefix = [('/').join(x.split('/')[:-1])
                     for x in imgsel['IMAGE_FILE_NAME'].str.lower()]
    imgsel.loc[:, 'IMGNAM'] = imgsel_names
    imgsel.loc[:, 'PREFIX'] = imgsel_prefix

    # If necessary, download selected files (.img and .lbl)
    start = time()
    archive_url = "https://planetarydata.jpl.nasa.gov/img/data/vg1_vg2-j-iss-2-edr-v3.0/"
    download_img(imgsel.loc[:, 'IMAGE_FILE_NAME'], error='raise',
                 source_url=archive_url, out=datadir + "/")
    print(f"- Downloaded after {time() - start} seconds.")

    # def process_img(imgid, isisdir=isisdir, isisdata=isisdata):
    for row in imgsel.iterrows():

        #def process_mosaic(row):
        imgid = row[-1]['IMAGE_FILE_NAME'].split('/')[-1].split('.')[0]
        # et = row[-1]['SPACECRAFT_CLOCK_START_COUNT']
        spacecraft = row[-1]['SPACECRAFT_NAME']
        et = row[-1]['IMAGE_TIME']
        filter = row[-1]['FILTER_NAME']

        if spacecraft == 'VOYAGER_1':
            continue

        set_isis(isisdir, isisdata)

        imgdir = f"{procdir}{imgid}/"
        prj_pds_dir = f"{procdir}{imgid}/prj_pds/"
        prj_smithed_dir = f"{procdir}{imgid}/prj_smithed/"
        os.makedirs(imgdir, exist_ok=True)
        os.makedirs(prj_pds_dir, exist_ok=True)
        os.makedirs(prj_smithed_dir, exist_ok=True)

        if os.path.exists(f"{imgdir}landmarks_xy_{imgid}.txt"):
            continue


        # load spice kernels and retrieve state and attitude
        spice.furnsh([f"{isisdata}base/kernels/spk/de430.bsp",
                      f"{isisdata}base/kernels/lsk/naif0012.tls",
                      f"{isisdata}base/kernels/pck/pck00009.tpc",
                      f"{isisdata}galileo/kernels/pck/pck00010_msgr_v23_europa2020.tpc",
                      f"{isisdata}base/kernels/spk/de430.bsp",
                      f"{isisdata}base/kernels/spk/jup310.bsp",
                      f"{isisdata}voyager1/kernels/ck/vg1_jup_qmw_na_fc-31100_t2.bc",
                      f"{isisdata}voyager2/kernels/ck/vg2_jup_qmw_na_fc-32100_t2.bc",
                      f"{isisdata}voyager1/kernels/fk/vg1_v02.tf",
                      f"{isisdata}voyager2/kernels/fk/vg2_v02.tf",
                      f"{isisdata}voyager1/kernels/ik/vg1_issna_v02.ti",
                      f"{isisdata}voyager2/kernels/ik/vg2_issna_v02.ti",
                      f"{isisdata}voyager1/kernels/sclk/vg100048.tsc",
                      f"{isisdata}voyager2/kernels/sclk/vg200008.tsc",
                      f"{isisdata}voyager2/kernels/sclk/vg200010.tsc",
                      f"{isisdata}voyager2/kernels/sclk/vg200011.tsc",
                      f"{isisdata}voyager2/kernels/sclk/vg200047.tsc",
                      f"{isisdata}voyager1/kernels/spk/vgr1_jup230.bsp",
                      f"{isisdata}voyager2/kernels/spk/vgr2_jup230.bsp",
                      f"{isisdata}voyager1/kernels/iak/voyagerAddendum004.ti"
                      ])

        try:
            # et = spice.scs2e(-31, str(et))
            et = spice.str2et(et)
            state, ltime = spice.spkezr(spacecraft.replace('_', ' '), et, "J2000", "NONE", "Europa")
            # get pds quaternion
            if spacecraft == 'VOYAGER_1':
                pform = spice.pxform("VG1_ISSNA", "J2000", et)
            elif spacecraft == 'VOYAGER_2':
                pform = spice.pxform("VG2_ISSNA", "J2000", et)
            else:
                print(f"Issue with {spacecraft} at {imgid}. Skip.")
                exit()
            quat = spice.m2q(pform)
        except:
            print("# No pds CK available for this epoch. Remove image but also check what's wrong...")
            shutil.rmtree(f"{imgdir}")
            continue

        # get smithed quaternion
        try:
            spice.unload([f"{isisdata}voyager1/kernels/ck/vg1_jup_qmw_na_fc-31100_t2.bc",
                          f"{isisdata}voyager2/kernels/ck/vg2_jup_qmw_na_fc-32100_t2.bc"])
            spice.furnsh([f"{isisdata}voyager1/kernels/ck/vg1_eur_usgs2020.bc",
                          f"{isisdata}voyager2/kernels/ck/vg2_eur_usgs2020.bc"])

            if spacecraft == 'VOYAGER_1':
                pform = spice.pxform("VG1_ISSNA", "J2000", et)
            elif spacecraft == 'VOYAGER_2':
                pform = spice.pxform("VG2_ISSNA", "J2000", et)
            else:
                print(f"Issue with {spacecraft} at {imgid}. Skip.")
                exit()

            quat_smithed = spice.m2q(pform)
        except:
            # if no ck is available for this epoch, this image has not been reprocessed --> not interested, delete
            print("# No smithed CK is available for this epoch. Remove image.")
            shutil.rmtree(f"{imgdir}")
            continue

        try:
            assert np.linalg.norm(quat-quat_smithed) > 0.
        except:
            print(f"# Same CK for smithed and reconstructed for {imgid}. Only different in PCK?")

        # cycle between usgs and naif kernels, calibrate and project
        res = {}
        for prjdir, smithed in dict({prj_smithed_dir: True, prj_pds_dir: False}).items():

            try:
                # calibrate_voy("/home/sberton2/Lavoro/projects/EUROLIB/c2064910", dirnam=procdir, smithed=True)
                calibrate_voy(datadir+imgid, dirnam=procdir, smithed=smithed)
                # shutil.copy(f"{datadir}{imgid}.cal.cub", f"{prjdir}{imgid}.cal.cub")
            except:
                print(f"Issue at {imgid}. Skip.")
                continue

            # project using embedded crs
            try:
                cam2map(dirnam=datadir, from_=f"{datadir}{imgid}.cal.cub", to=f"{prjdir}{imgid}_map.cub",
                        map=f"{rootdir}equirec.map")
                shutil.move(f"{prjdir}{imgid}_map.cub", f"{prjdir}{imgid}_map.tif")
            except:
                print(f"Issue at projecting {imgid}. Skip.")
                continue

            # read and reproject to same as mosaic
            ds = xr.load_dataset(f"{prjdir}{imgid}_map.tif")
            # print(ds.rio.crs)
            # print(crs_newtif)
            if smithed:
                res['smithed'] = ds.rio.resolution()
            else:
                res['pds'] = ds.rio.resolution()

        if not os.path.exists(f"{prjdir}{imgid}_map.tif"):
            print(f"Issue at {imgid}. No mapproj image. Skip.")
            continue

        # read both pds and smithed images and clip radiance values to reasonable
        pds_ds = xr.load_dataset(f"{prj_pds_dir}{imgid}_map.tif")
        pds_ds = pds_ds.where((pds_ds.band_data > 0.) & (pds_ds.band_data < 1.))
        pds_ds.band_data.rio.write_nodata(np.nan).rio.to_raster(f"{prj_pds_dir}{imgid}_pds_map.tif")

        smithed_ds = xr.load_dataset(f"{prj_smithed_dir}{imgid}_map.tif")
        smithed_ds = smithed_ds.where((smithed_ds.band_data > 0.) & (smithed_ds.band_data < 1.))
        smithed_ds.band_data.rio.write_nodata(np.nan).rio.to_raster(f"{prj_smithed_dir}{imgid}_smith_map.tif")

        ip_pds_ds = pds_ds.coarsen(x=20, boundary='trim').mean().coarsen(y=20, boundary='trim').mean()
        ip_pds_df = ip_pds_ds.band_data.to_dataframe().reset_index()[['x', 'y', 'band_data']]
        ip_pds_df = ip_pds_df.loc[ip_pds_df.band_data > 0]
        ip_pds = ip_pds_df[['x', 'y']].values

        # transform selected points to pixels frame (in pds)
        transform_ds = pds_ds.rio.transform()
        transform_ds = np.vstack(transform_ds).reshape(3, 3)
        xyrot = np.linalg.pinv(transform_ds[:2, :2])
        xyoff = transform_ds[:2, -1]
        ip_pixels = np.einsum('ij, jk -> ik', ip_pds - xyoff, xyrot)

        # tranform the same pixels to the smithed coords
        transform_ds = smithed_ds.rio.transform()
        transform_ds = np.vstack(transform_ds).reshape(3, 3)
        xyrot = transform_ds[:2, :2]
        xyoff = transform_ds[:2, -1]
        ip_smithed = np.einsum('ij, jk -> ik', ip_pixels, xyrot) + xyoff

        # save stacked matches to file
        ip_lonlat_ls = {'pds': [], 'smithed': []}
        for idx, ip in {'pds': ip_pds, 'smithed': ip_smithed}.items():
            ip_gpd = gpd.GeoSeries(map(Point, ip))
            ip_gpd.set_crs(crs_europa_meters, inplace=True)
            # print(ip_pds_gpd.crs)
            ip_lonlat = ip_gpd.to_crs(crs_europa_lonlat)
            try:
                ip_lonlat = np.vstack([(x, y) for x, y in zip(ip_lonlat.x, ip_lonlat.y)])
            except:
                print(f"# Something wrong with ip_lonlat. Skip image {imgid}.")
                print(ip_lonlat)
                continue

            ip_lonlat_ls[idx] = ip_lonlat

        try:
            transf_df = pd.DataFrame(np.hstack([ip_pixels.astype('int'), ip_lonlat_ls['pds'], ip_lonlat_ls['smithed']]),
                               columns=['pixelx', 'pixely', 'pds_lon', 'pds_lat', 'smithed_lon', 'smithed_lat'])
        except:
            print(f"# Something wrong with ip_lonlat. Skip image {imgid}.")
            print(ip_pixels, ip_lonlat_ls)
            continue

        transf_df['imgid'] = imgid
        transf_df['et_sec_j2000'] = et
        transf_df['res_pds_mpp'] = int(res['pds'][0])
        transf_df['res_smithed_mpp'] = int(res['smithed'][0])
        transf_df['filter'] = filter
        transf_df.loc[:, ['sc_eur_j2000_x', 'sc_eur_j2000_y', 'sc_eur_j2000_z']] = state[:3]
        transf_df.loc[:, ['quat_pds_0', 'quat_pds_1', 'quat_pds_2', 'quat_pds_3']] = quat
        transf_df.loc[:, ['quat_smithed_0', 'quat_smithed_1', 'quat_smithed_2', 'quat_smithed_3']] = quat_smithed
        transf_df.to_csv(f"{imgdir}landmarks_xy_{imgid}.txt", index=None)

        # plot projected images with matched IPs
        fig, axes = plt.subplots(1, 2, figsize=(30, 6))
        pds_ds.band_data.plot(robust=True, ax=axes[0])
        axes[0].scatter(x=ip_pds[:, 0], y=ip_pds[:, 1], c='r')
        axes[0].set_xlim(np.min(ip_pds[:, 0]), np.max(ip_pds[:, 0])) # img dependent
        axes[0].set_ylim(np.min(ip_pds[:, 1]), np.max(ip_pds[:, 1])) # img dependent
        axes[0].set_title('pds')

        smithed_ds.band_data.plot(robust=True, ax=axes[1])
        axes[1].scatter(x=ip_smithed[:, 0], y=ip_smithed[:, 1], c='r')
        axes[1].set_xlim(np.min(ip_pds[:, 0]), np.max(ip_pds[:, 0])) # img dependent
        axes[1].set_ylim(np.min(ip_pds[:, 1]), np.max(ip_pds[:, 1])) # img dependent
        axes[1].set_title('smithed')
        plt.suptitle(imgid)
        plt.savefig(f"{imgdir}prj_landmarks_{imgid}.png")
