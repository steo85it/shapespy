import glob
import os
import shutil

from time import time

import spiceypy as spice
import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

from utils.download_img import download_img
from sfs.preprocessing import pds3_to_df

# define projection
from isis.functions import set_isis  #, findfeatures

local = True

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
import_index = False
pds_index_name = "cumindex"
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


    def normalize(v, tolerance=0.00001):
        mag2 = sum(n * n for n in v)
        if abs(mag2 - 1.0) > tolerance:
            mag = np.sqrt(mag2)
            v = tuple(n / mag for n in v)
        return v

    def q_to_axisangle(q):
        w, v = q[0], q[1:]
        theta = np.arccos(w) * 2.0
        return normalize(v), theta

    def q_mult(q1, q2):
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        y = w1 * y2 + y1 * w2 + z1 * x2 - x1 * z2
        z = w1 * z2 + z1 * w2 + x1 * y2 - y1 * x2
        return w, x, y, z

    def q_conjugate(q):
        w, x, y, z = q
        return (w, -x, -y, -z)


    #for scene_new_path in glob.glob(f"{newtifdir}*.tif"): # 11ESCOLORS01-01*.tif"):
    def process_mosaic(scene_new_path, isisdir=isisdir, isisdata=isisdata):

        set_isis(isisdir, isisdata)

        img_new = xr.load_dataset(scene_new_path)
        crs_newtif = img_new.rio.crs

        scene_new = scene_new_path.split('/')[-1].split('_')[0]

        # retrieve all related images from SSI index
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

        print(imgsel.columns)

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
        download_img(imgsel['DATA_SET_ID'].str.lower() + "/" + imgsel['FILE_SPECIFICATION_NAME'].str.lower()+".img",
                     source_url='https://pdsimage2.wr.usgs.gov/archive/', out=datadir+scene_new+"/")
        download_img(imgsel['DATA_SET_ID'].str.lower() + "/" + imgsel['FILE_SPECIFICATION_NAME'].str.lower()+".lbl",
                     source_url='https://pdsimage2.wr.usgs.gov/archive/', out=datadir+scene_new+"/")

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
            et = row[-1]['IMAGE_TIME']
            filter = row[-1]['FILTER_NAME']

            # if img != '9052r':
            #    continue

            # if os.path.exists(f"{imgdir}matches_xy_{img}.txt"):
            #     continue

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
                          f"{isisdata}galileo/kernels/iak/ssiAddendum001.ti",
                          f"{isisdata}galileo/kernels/iak/ssiAddendum002.ti",
                          f"{isisdata}galileo/kernels/iak/ssiAddendum003.ti",
                          f"{isisdata}galileo/kernels/iak/ssiAddendum004.ti",
                          f"{isisdata}galileo/kernels/iak/ssiAddendum005.ti",
                          ])

            et = spice.str2et(et)
            state, ltime = spice.spkezr("GLL", et, "J2000", "NONE", "Europa")
            print(img, et)

            # get pds quaternion
            spice.furnsh(f"{isisdata}galileo/kernels/ck/CKmerge_type3.plt.bck")
            pform = spice.pxform("GLL_SSI_PLATFORM", "J2000", et)
            quat = spice.m2q(pform)

            print("pds quaternion")
            print(quat)

            # get smithed quaternion
            print("smithed quaternion")
            try:
                # spice.unload(f"{isisdata}galileo/kernels/ck/CKmerge_type3.plt.bck")
                spice.furnsh(f"{isisdata}galileo/kernels/ck/galssi_eur_usgs2020.bc")
                pform = spice.pxform("GLL_SSI_PLATFORM", "J2000", et)
                quat_smithed = spice.m2q(pform)

                print(quat_smithed)
            except:
                print("no quat_smithed...")

            axis, angle = q_to_axisangle(q_mult(quat, q_conjugate(quat_smithed)))
            print(np.rad2deg(angle)*3600.)

    for mosaic in glob.glob(f"{newtifdir}*.tif"):
        print(mosaic)
        process_mosaic(mosaic)
        exit()
