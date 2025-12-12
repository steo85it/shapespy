import glob
import os
import shutil

from time import time

import submitit as submitit

import spiceypy as spice
import geopandas as gpd
from shapely import Point
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import pyplot as plt
from tqdm import tqdm

from utils.download_img import download_img
from sfs.preprocessing import pds3_to_df

from isis.functions import calibrate_gllssi, set_isis, cam2map

local = True

# define projection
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

procdir = f"{rootdir}proc/"
datadir = f"{rootdir}data_old/"
import_index = True
pds_index_name = "cumindex_gll"
set_isis(isisdir, isisdata)

if __name__ == '__main__':

    if not os.path.exists(f'{procdir}'):
        os.mkdir(f'{procdir}')
    if not os.path.exists(f'{datadir}'):
        os.mkdir(f'{datadir}')

    # only needed once, to import index
    if import_index:
        cumindex_df = pds3_to_df(rootdir, pds_index_name)
    # just read pkl
    else:
        cumindex_df = pd.read_pickle(rootdir + pds_index_name + '.pkl')

    cumindex_df = cumindex_df.loc[cumindex_df.TARGET_NAME.str.contains("EUROPA")]
    cumindex_df = cumindex_df.loc[~cumindex_df.FILE_SPECIFICATION_NAME.str.contains("TIRETRACK")]
    scene_grpby = cumindex_df.groupby('OBSERVATION_ID')

    # loop over new ortho-images from Bland 2021 paper
    newtifdir = f"{rootdir}data_new/"

    def process_mosaic(scene_new_path, isisdir=isisdir, isisdata=isisdata):

        set_isis(isisdir, isisdata)

        print(scene_new_path)
        img_new = xr.load_dataset(scene_new_path)
        crs_newtif = img_new.rio.crs

        scene_new = scene_new_path.split('/')[-1].split('_')[0]

        # retrieve all related images from SSI index
        print(cumindex_df.OBSERVATION_ID.str.strip())
        print(scene_new)
        imgsel = cumindex_df.loc[cumindex_df.OBSERVATION_ID.str.strip().str.contains(scene_new)]

        print(imgsel)
        if len(imgsel) == 0:
            print(f"No images with OBSERVATION_ID = {scene_new}. Skip.")
            return

        imgdir = f"{procdir}{scene_new}/"
        prj_pds_dir = f"{procdir}{scene_new}/prj_pds/"
        prj_smithed_dir = f"{procdir}{scene_new}/prj_smithed/"
        os.makedirs(imgdir, exist_ok=True)
        os.makedirs(prj_pds_dir, exist_ok=True)
        os.makedirs(prj_smithed_dir, exist_ok=True)
        shutil.copy(scene_new_path, imgdir)
        #if os.path.exists(datadir):
        #    shutil.rmtree(datadir)
        #os.makedirs(datadir)

        # generate download path
        imgsel.loc[:, 'DATA_SET_ID'] = imgsel.loc[:, 'DATA_SET_ID'].str.strip().str.replace("/", "_")
        imgsel.loc[:, 'FILE_SPECIFICATION_NAME'] = imgsel.loc[:, 'FILE_SPECIFICATION_NAME'].str.strip().str.replace(":[", "/").\
            str.replace(".", "/").str.replace("]", "/").str.replace("/IMG", "")
        imgsel_names = [x.split('/')[-1].split('.')[0]
                        for x in imgsel['FILE_SPECIFICATION_NAME'].str.lower()]
        imgsel_prefix = [x.split('/')[1]+"_"+x.split('/')[3]
                        for x in imgsel['FILE_SPECIFICATION_NAME'].str.lower()]
        imgsel.loc[:, 'IMGNAM'] = imgsel_names
        imgsel.loc[:, 'PREFIX'] = imgsel_prefix

        # If necessary, download selected files (.img and .lbl)
        start = time()
        print(imgsel['DATA_SET_ID'].str.lower(), imgsel['FILE_SPECIFICATION_NAME'].str.lower(), ".img")
        download_img(imgsel['DATA_SET_ID'].str.lower() + "/" + imgsel['FILE_SPECIFICATION_NAME'].str.lower()+".img",
                     source_url='https://pdsimage2.wr.usgs.gov/archive/', out=datadir+scene_new+"/")
        download_img(imgsel['DATA_SET_ID'].str.lower() + "/" + imgsel['FILE_SPECIFICATION_NAME'].str.lower()+".lbl",
                     source_url='https://pdsimage2.wr.usgs.gov/archive/', out=datadir+scene_new+"/")
        print(f"- Downloaded after {time() - start} seconds.")

        # list images and date
        # print(imgsel[['FILE_SPECIFICATION_NAME', 'SPACECRAFT_CLOCK_START_COUNT']])
        # print(imgsel[['SUB_SPACECRAFT_LATITUDE', 'SUB_SPACECRAFT_LONGITUDE']])
        # print(imgsel[['EMISSION_ANGLE', 'INCIDENCE_ANGLE']])


        # loop over all selected images (full updated path)
        imgsel_names = [x.split('/')[-1].split('.')[0]
                        for x in imgsel['FILE_SPECIFICATION_NAME'].str.lower()]
        imgsel_prefix = [x.split('/')[1]+"_"+x.split('/')[3]
                        for x in imgsel['FILE_SPECIFICATION_NAME'].str.lower()]
        imgsel.loc[:, 'IMGNAM'] = imgsel_names
        imgsel.loc[:, 'PREFIX'] = imgsel_prefix

        for row in tqdm(imgsel.iterrows(), total=len(imgsel)):
        #def process_mosaic(row):
            img = row[-1]['IMGNAM']
            pre = row[-1]['PREFIX']
            # et = row[-1]['SPACECRAFT_CLOCK_START_COUNT']
            et = row[-1]['IMAGE_TIME']
            filter = row[-1]['FILTER_NAME']

            # if img != '9052r':
            #    continue

            if os.path.exists(f"{imgdir}matches_xy_{img}.txt"):
                continue

            # print(et)
            spice.furnsh([f"{isisdata}base/kernels/spk/de430.bsp",
                          f"{isisdata}base/kernels/lsk/naif0012.tls",
                          f"{isisdata}galileo/kernels/sclk/mk00062b.tsc",
                          f"{isisdata}galileo/kernels/spk/jup310.bsp",
                          f"{isisdata}galileo/kernels/spk/s980326b.bsp",
                          f"{isisdata}galileo/kernels/spk/s000131a.bsp",
                          f"{isisdata}galileo/kernels/spk/s000407a.bsp",
                          f"{isisdata}galileo/kernels/spk/s000615a.bsp",
                          f"{isisdata}galileo/kernels/spk/s020128a.bsp",
                          f"{isisdata}galileo/kernels/spk/s021119a.bsp",
                          f"{isisdata}galileo/kernels/spk/s030129a.bsp",
                          f"{isisdata}galileo/kernels/spk/s030916a.bsp",
                          f"{isisdata}galileo/kernels/spk/s960730a.bsp",
                          f"{isisdata}galileo/kernels/spk/s970311a.bsp",
                          f"{isisdata}galileo/kernels/spk/s990114a.bsp",
                          f"{isisdata}galileo/kernels/ik/gll36001.ti",
                          f"{isisdata}galileo/kernels/ck/CKmerge_type3.plt.bck",
                          # f"{isisdata}galileo/kernels/ck/galssi_eur_usgs2020.bc",
                          # f"{isisdata}galileo/kernels/ck/galssi_eur_med.bck",
                          f"{isisdata}galileo/kernels/iak/ssiAddendum001.ti",
                          f"{isisdata}galileo/kernels/iak/ssiAddendum002.ti",
                          f"{isisdata}galileo/kernels/iak/ssiAddendum003.ti",
                          f"{isisdata}galileo/kernels/iak/ssiAddendum004.ti",
                          f"{isisdata}galileo/kernels/iak/ssiAddendum005.ti",
                          ])

            # et = spice.scs2e(-77, str(et))
            et = spice.str2et(et)
            state, ltime = spice.spkezr("GLL", et, "J2000", "NONE", "Europa")
            # get pds quaternion
            pform = spice.pxform("GLL_SSI_PLATFORM", "J2000", et)
            quat = spice.m2q(pform)

            # get smithed quaternion
            spice.unload(f"{isisdata}galileo/kernels/ck/CKmerge_type3.plt.bck")
            spice.furnsh([f"{isisdata}galileo/kernels/ck/galssi_eur_usgs2020.bc",
                          ])
            pform = spice.pxform("GLL_SSI_PLATFORM", "J2000", et)
            quat_smithed = spice.m2q(pform)

            # cycle between usgs and naif kernels, calibrate and project
            res = {}
            for prjdir, smithed in dict({prj_smithed_dir: True, prj_pds_dir: False}).items():

                try:
                    calibrate_gllssi(datadir+scene_new+"/"+img, dirnam=procdir, smithed=smithed)
                    shutil.copy(f"{datadir+scene_new}/{img}.cal.cub", f"{prjdir}{pre}_{img}.cal.cub")
                except:
                    print(f"Issue at {img}. Skip.")
                    continue

                # project using embedded crs
                cam2map(dirnam=datadir, from_=f"{datadir+scene_new}/{img}.cal.cub", to=f"{prjdir}{pre}_{img}_map.cub",
                        map=f"{rootdir}equirec.map")
                shutil.move(f"{prjdir}{pre}_{img}_map.cub", f"{prjdir}{pre}_{img}_map.tif")
                # read and reproject to same as mosaic
                ds = xr.load_dataset(f"{prjdir}{pre}_{img}_map.tif")
                # print(ds.rio.crs)
                # print(crs_newtif)
                if smithed:
                    res['smithed'] = ds.rio.resolution()
                else:
                    res['pds'] = ds.rio.resolution()

                # print(prjdir, res)
                # ds = ds.rio.reproject(crs_newtif, resolution=res, resampling=Resampling.cubic_spline)
                # # save to file with expected projection
                # ds.band_data.rio.to_raster(f"{prjdir}{pre}_{img}_map.tif", crs=crs_newtif)
                # exit()
            # move downloaded image to archive
            #shutil.move(datadir + img + '.lbl', datadir + pre + "_" + img + ".lbl")
            #shutil.move(datadir + img + '.img', datadir + pre + "_" + img + ".img")

            if not os.path.exists(f"{prj_pds_dir}{pre}_{img}_map.tif"):
                print(f"Issue at {img}. Skip.")
                continue

            # read both pds and smithed images and clip radiance values to reasonable
            pds_ds = xr.load_dataset(f"{prj_pds_dir}{pre}_{img}_map.tif")
            pds_ds = pds_ds.where((pds_ds.band_data > 0.) & (pds_ds.band_data < 1.))
            pds_ds.band_data.rio.write_nodata(np.nan).rio.to_raster(f"{prj_pds_dir}{pre}_{img}_pds_map.tif")

            smithed_ds = xr.load_dataset(f"{prj_smithed_dir}{pre}_{img}_map.tif")
            smithed_ds = smithed_ds.where((smithed_ds.band_data > 0.) & (smithed_ds.band_data < 1.))
            smithed_ds.band_data.rio.write_nodata(np.nan).rio.to_raster(f"{prj_smithed_dir}{pre}_{img}_smith_map.tif")

            ip_pds_ds = pds_ds.coarsen(x=20, boundary='trim').mean().coarsen(y=20, boundary='trim').mean()
            # ip_pds_ds.band_data.plot(robust=True)
            # plt.show()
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
                ip_lonlat = np.vstack([(x, y) for x, y in zip(ip_lonlat.x, ip_lonlat.y)])
                ip_lonlat_ls[idx] = ip_lonlat

            transf_df = pd.DataFrame(np.hstack([ip_pixels.astype('int'), ip_lonlat_ls['pds'], ip_lonlat_ls['smithed']]),
                                   columns=['pixelx', 'pixely', 'pds_lon', 'pds_lat', 'smithed_lon', 'smithed_lat'])
            transf_df['imgid'] = pre+"_"+img
            transf_df['et_sec_j2000'] = et
            transf_df['res_pds_mpp'] = int(res['pds'][0])
            transf_df['res_smithed_mpp'] = int(res['smithed'][0])
            transf_df['filter'] = filter
            transf_df.loc[:, ['sc_eur_j2000_x', 'sc_eur_j2000_y', 'sc_eur_j2000_z']] = state[:3]
            transf_df.loc[:, ['quat_pds_0', 'quat_pds_1', 'quat_pds_2', 'quat_pds_3']] = quat
            transf_df.loc[:, ['quat_smithed_0', 'quat_smithed_1', 'quat_smithed_2', 'quat_smithed_3']] = quat_smithed
            transf_df.to_csv(f"{imgdir}landmarks_xy_{pre}_{img}.txt", index=None)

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
            plt.suptitle(img)
            plt.savefig(f"{imgdir}prj_landmarks_{pre}_{img}.png")

    # run preliminary steps in parallel
    num_threads = 5
    executor = submitit.AutoExecutor(folder=f"{rootdir}log_slurm")
    # set timeout in min, and partition for running the job
    executor.update_parameters(  # slurm_account='j1010',
        slurm_name="eurolib",
        slurm_cpus_per_task=num_threads,
        slurm_nodes=1,
        slurm_time=60 * 24,  # minutes
        slurm_mem='45G',
        slurm_array_parallelism=40)
    # Sending calibrate and mapproject to slurm
    #jobs = []
    jobs = executor.map_array(process_mosaic, glob.glob(f"{newtifdir}*.tif"))
    #jobs = executor.map_array(process_mosaic, glob.glob(f"{newtifdir}*11ESREGMAP01*.tif")+glob.glob(f"{newtifdir}*11ESCOLORS01-01*.tif"))
    for job in jobs:
        print(job.result())
    #process_mosaic(glob.glob(f"{newtifdir}*E4ESGLOMAP01*.tif")[0])

    # exit()

    # prj = pds, prj2 = smithed
    # so for a severely downsampled grid of pixels (say, if images are 1024x1024, 1:64:1024 x 1:64:1024 ~ 256 points per image), i’d want to get:
    # imgid, time_et, pixelx, pixely, lon_prj, lat_prj, lon_prj2, lat_prj2, scxyz_prj
    # scxyz_prj and lon_prj/lat_prj allow us to compute the boresight vector for each landmark data point
    # and lon_prj2/lat_prj2 gives us the “true” body-fixed coordinates of the landmark we want to point to
    # prj is just to get the boresight vectors; prj2 to get the true landmark positions
