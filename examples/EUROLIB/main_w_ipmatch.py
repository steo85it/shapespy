import glob
import os
import shutil

from time import time

import geopandas as gpd
from shapely import Point
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import pyplot as plt
from tqdm import tqdm

from asp import ipfind, ipmatch
from utils.download_img import download_img
from sfs.preprocessing import pds3_to_df

# define projection
from isis.functions import set_isis

crs_europa_lonlat = "+proj=lonlat +units=m +a=1560800 +b=1560800 +no_defs"
europa_crs = 'PROJCRS["Equirectangular EUROPA", \
    BASEGEOGCRS["GCS_EUROPA",\
        DATUM["D_EUROPA",\
            ELLIPSOID["EUROPA_localRadius",1560800,0,\
                LENGTHUNIT["metre",1,\
                    ID["EPSG",9001]]]],\
        PRIMEM["Reference_Meridian",0,\
            ANGLEUNIT["degree",0.0174532925199433,\
                ID["EPSG",9122]]]], \
    CONVERSION["Equidistant Cylindrical", \
        METHOD["Equidistant Cylindrical", \
            ID["EPSG",1028]], \
        PARAMETER["Latitude of 1st standard parallel",0, \
            ANGLEUNIT["degree",0.0174532925199433], \
            ID["EPSG",8823]], \
        PARAMETER["Longitude of natural origin",180, \
            ANGLEUNIT["degree",0.0174532925199433], \
            ID["EPSG",8802]], \
        PARAMETER["False easting",0, \
            LENGTHUNIT["metre",1], \
            ID["EPSG",8806]], \
        PARAMETER["False northing",0, \
            LENGTHUNIT["metre",1], \
            ID["EPSG",8807]]], \
    CS[Cartesian,2], \
        AXIS["easting",east, \
            ORDER[1], \
            LENGTHUNIT["metre",1, ID["EPSG",9001]]], \
        AXIS["northing",north, \
            ORDER[2], LENGTHUNIT["metre",1, ID["EPSG",9001]]]]'

rootdir = "/home/sberton2/Lavoro/projects/EUROLIB/"
procdir = f"{rootdir}proc/"
datadir = f"{rootdir}data_old/"
import_index = False
pds_index_name = "cumindex"
isisdir = "/home/sberton2/.local/share/spack/opt/spack/linux-linuxmint20-icelake/gcc-9.3.0/miniconda3-23.1.0-ea3utcgp3ox657difqk4z5hatopjwpmj/envs/isis/"
isisdata = "/home/sberton2/Scaricati/ISIS3/ISISDATA/"
set_isis(isisdir, isisdata)

if __name__ == '__main__':

    if not os.path.exists(f'{procdir}'):
        os.mkdir(f'{procdir}')

    # only needed once, to import index
    if import_index:
        df = pds3_to_df(rootdir, pds_index_name)
    # just read pkl
    else:
        df = pd.read_pickle(rootdir + pds_index_name + '.pkl')

    scene_grpby = df.groupby('OBSERVATION_ID')

    # loop over new ortho-images from Bland 2021 paper
    newtifdir = f"{rootdir}data_new/"
    for scene_new_path in glob.glob(f"{newtifdir}*11ESCOLORS01-01*.tif"):

        img_new = xr.load_dataset(scene_new_path)
        crs_newtif = img_new.rio.crs

        scene_new = scene_new_path.split('/')[-1].split('_')[0]

        # retrieve all related images from SSI index
        imgsel = df.loc[df.OBSERVATION_ID.str.strip() == scene_new]

        if len(imgsel) == 0:
            break

        imgdir = f"{procdir}{scene_new}/"
        prj_pds_dir = f"{procdir}{scene_new}/prj_pds/"
        prj_smithed_dir = f"{procdir}{scene_new}/prj_smithed/"
        os.makedirs(imgdir, exist_ok=True)
        os.makedirs(prj_pds_dir, exist_ok=True)
        os.makedirs(prj_smithed_dir, exist_ok=True)
        shutil.copy(scene_new_path, imgdir)

        # generate download path
        imgsel.loc[:, 'DATA_SET_ID'] = imgsel.loc[:, 'DATA_SET_ID'].str.strip().str.replace("/", "_")
        imgsel.loc[:, 'FILE_SPECIFICATION_NAME'] = imgsel.loc[:, 'FILE_SPECIFICATION_NAME'].str.strip().str.replace(":[", "/").\
            str.replace(".", "/").str.replace("]", "/").str.replace("/IMG", "")

        # If necessary, download selected files (.img and .lbl)
        start = time()
        download_img(imgsel['DATA_SET_ID'].str.lower() + "/" + imgsel['FILE_SPECIFICATION_NAME'].str.lower()+".img",
                     source_url='https://pdsimage2.wr.usgs.gov/archive/', out=datadir)
        download_img(imgsel['DATA_SET_ID'].str.lower() + "/" + imgsel['FILE_SPECIFICATION_NAME'].str.lower()+".lbl",
                     source_url='https://pdsimage2.wr.usgs.gov/archive/', out=datadir)
        print(f"- Downloaded after {time() - start} seconds.")

        # list images and date
        print(imgsel[['FILE_SPECIFICATION_NAME', 'SPACECRAFT_CLOCK_START_COUNT']])

        # loop over all selected images
        imgsel_names = [x.split('/')[-1].split('.')[0] for x in imgsel['FILE_SPECIFICATION_NAME'].str.lower()]
        for img in tqdm(imgsel_names):

            # cycle between usgs and naif kernels, calibrate and project
            # for prjdir, smithed in dict({prj_smithed_dir: True, prj_pds_dir: False}).items():
            #     calibrate_gllssi(datadir+img, dirnam=procdir, smithed=smithed)
            #     shutil.copy(f"{datadir}{img}.cal.cub", f"{prjdir}{img}.cal.cub")
            #     cam2map(dirnam=datadir, from_=f"{datadir}{img}.cal.cub", to=f"{prjdir}{img}_map.cub")
            #     shutil.copy(f"{prjdir}{img}_map.cub", f"{prjdir}{img}_map.tif")
            #     ds = xr.load_dataset(f"{prjdir}{img}_map.tif")
            #     ds = ds.rio.reproject(crs_newtif)
            #     ds.band_data.rio.to_raster(f"{prjdir}{img}_map.tif", crs=crs_newtif)

            # read both pds and smithed images and clip radiance values to reasonable
            pds_ds = xr.load_dataset(f"{prj_pds_dir}{img}_map.tif")
            pds_ds = pds_ds.where((pds_ds.band_data > 0.) & (pds_ds < 1.))
            pds_ds.band_data.rio.write_nodata(np.nan).rio.to_raster(f"{prj_pds_dir}{img}_pds_map.tif")

            smithed_ds = xr.load_dataset(f"{prj_smithed_dir}{img}_map.tif")
            smithed_ds = smithed_ds.where((smithed_ds.band_data > 0.) & (smithed_ds < 1.))
            smithed_ds.band_data.rio.write_nodata(np.nan).rio.to_raster(f"{prj_smithed_dir}{img}_smith_map.tif")

            # find IPs and match them
            ipfind(procdir, images=[f"{prj_pds_dir}{img}_pds_map.tif"], debug_image=2, nodata_radius=10) #, print_ip=10)
            ipfind(procdir, images=[f"{prj_smithed_dir}{img}_smith_map.tif"], debug_image=2, nodata_radius=10) #, print_ip=10)
            ipmatch(procdir, images=[f"{prj_pds_dir}{img}_pds_map.tif", f"{prj_smithed_dir}{img}_smith_map.tif"],
                    vwip=[f"{prj_pds_dir}{img}_pds_map.vwip", f"{prj_smithed_dir}{img}_smith_map.vwip"], debug_image=None)

            # convert binary match file to ascii
            import subprocess
            subprocess.call(["/home/sberton2/.local/share/StereoPipeline-3.2.1-alpha-2023-01-22-x86_64-Linux/bin/parse_match_file.py",
                 f"{procdir}{img}_pds_map__{img}_smith_map.match",
                 f"{procdir}{img}_pds_map__{img}_smith_map.txt"])

            # retrieve interesting info from ascii matches file
            with open(f"{procdir}{img}_pds_map__{img}_smith_map.txt") as input_file:
                head = [next(input_file) for _ in range(1)]
            nb_matches = int(head[0].split(' ')[0])
            match_coords = pd.read_csv(f"{procdir}{img}_pds_map__{img}_smith_map.txt",
                        skiprows=1, header=None, sep="\s+")

            # transform matches from figure frame to europa coords
            xy_matches = {'pds': [], 'smithed': []}
            for idx, val in xy_matches.items():
                if idx == 'pds':
                    match = match_coords.iloc[:nb_matches, :2]
                    transform_ds = pds_ds.rio.transform()
                else:
                    match = match_coords.iloc[nb_matches:, :2]
                    transform_ds = smithed_ds.rio.transform()

                transform_ds = np.vstack(transform_ds).reshape(3, 3)
                xyrot = transform_ds[:2, :2]
                xyoff = transform_ds[:2, -1]
                match_xy = np.einsum('ij, jk -> ik', match.values, xyrot)+xyoff
                print(match_xy)
                match_xy_gpd = gpd.GeoSeries(map(Point, match_xy))
                match_xy_gpd.set_crs(europa_crs, inplace=True)
                print(match_xy_gpd.crs)
                print(match_xy_gpd.to_crs(crs_europa_lonlat))
                exit()
                xy_matches[idx] = match_xy

            # save stacked matches to file
            df = pd.DataFrame(np.hstack([xy_matches['pds'], xy_matches['smithed']]),
                                   columns=['x_pds', 'y_pds', 'x_smithed', 'y_smithed'])
            df.to_csv(f"{imgdir}matches_xy_{img}.txt", index=None)

            # plot projected images with matched IPs
            fig, axes = plt.subplots(1, 2, figsize=(30, 6))
            pds_ds.band_data.plot(robust=True, ax=axes[0])
            axes[0].scatter(x=xy_matches['pds'][:, 0], y=xy_matches['pds'][:, 1], c='r')
            axes[0].set_xlim(-1.3e6, -1.12e6) # img dependent
            axes[0].set_ylim(-5.e4, 1.e4) # img dependent
            axes[0].set_title('pds')

            smithed_ds.band_data.plot(robust=True, ax=axes[1])
            axes[1].scatter(x=xy_matches['smithed'][:, 0], y=xy_matches['smithed'][:, 1], c='r')
            axes[1].set_xlim(-1.3e6, -1.12e6) # img dependent
            axes[1].set_ylim(-5.e4, 1.e4) # img dependent
            axes[1].set_title('smithed')
            plt.suptitle(img)
            plt.savefig(f"{imgdir}prj_matches_{img}.png")

            # exit()

        # prj = pds, prj2 = smithed
        # so for a severely downsampled grid of pixels (say, if images are 1024x1024, 1:64:1024 x 1:64:1024 ~ 256 points per image), i’d want to get:
        # imgid, time_et, pixelx, pixely, lon_prj, lat_prj, lon_prj2, lat_prj2, scxyz_prj
        # scxyz_prj and lon_prj/lat_prj allow us to compute the boresight vector for each landmark data point
        # and lon_prj2/lat_prj2 gives us the “true” body-fixed coordinates of the landmark we want to point to
        # prj is just to get the boresight vectors; prj2 to get the true landmark positions