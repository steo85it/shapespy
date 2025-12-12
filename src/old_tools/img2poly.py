import os
import subprocess
import sys

import numpy as np
import pandas as pd

#import wget


local = 0

import_data = False  # True #
instr = 'lronac' # 'mdis'

if local:
    root = '/home/sberton2/tmp/SP75/' #/home/sberton2/tmp/RING/mercury_sp/'
else:
    root = './' # '/att/nobackup/sberton2/RING/'
    #root = '/att/nobackup/sberton2/RING/mercury_sp_67_68/' #mercury_np_80_86/'

# imgname = 'EW1070613833B'

datadir = root + 'data/'
tmpdir = root + 'tmp/'
outdir = root + 'out/'

import requests
from multiprocessing.pool import ThreadPool

def download_url(url):
    print("downloading: ",url)
    # assumes that the last segment after the / represents the file name
    # if url is abc/xyz/file.txt, the file name will be file.txt
    file_name_start_pos = url.rfind("/") + 1
    file_name = url[file_name_start_pos:]

    r = requests.get(url, stream=True)
    if r.status_code == requests.codes.ok:
        with open(datadir+file_name, 'wb') as f:
            for data in r:
                f.write(data)
    return url


def prepro():

    if not os.path.exists(root + 'data/'):
        os.mkdir(root + 'data/')
    if not os.path.exists(root + 'tmp/'):
        os.mkdir(root + 'tmp/')
    # this one is maybe useless --> gmls go to out/
    if not os.path.exists(root + 'gml/'):
        os.mkdir(root + 'gml/')
    if not os.path.exists(root + 'out/'):
        os.mkdir(root + 'out/')

    # read index df
    filnam = 'CUMINDEX_MSGRMDS_1001'  # 'INDEX_MESSDEM_1001' #

    # only needed once, to import index
    df = pd.read_pickle(root + filnam + '.pkl')
    # TODO add condition on EMISSION_ANGLE < 50 deg ?

    selected_rows = ((df['CENTER_LATITUDE'] <= -67)&(df['CENTER_LATITUDE'] >= -68)&(df['INSTRUMENT_ID'] == 'MDIS-NAC'))

    # print(df.columns)
    tmp = df.loc[selected_rows,['VOLUME_ID', 'PATH_NAME', 'FILE_NAME']]
    imglist = [''.join([x, '/', y, z]) for x, y, z in zip(tmp['VOLUME_ID'], tmp['PATH_NAME'], tmp['FILE_NAME'])]

    pdsroot = 'http://pds-imaging.jpl.nasa.gov/data/messenger/'

    if import_data:
        print("Downloading",len(imglist),"files...")
        #for f in imglist[:]:
        #    wget.download(pdsroot+f,datadir)
        results = ThreadPool(8).imap_unordered(download_url, [pdsroot+x for x in imglist[:]])
        for r in results:
            print(r)
            
    img_to_process = tmp.loc[:,'FILE_NAME'].values.T

    print(img_to_process)
    np.savetxt(tmpdir+'load_img2poly.in', np.array(['python3 img2poly.py '+x.split('.')[0] for x in img_to_process]), fmt="%s")
    print("load file prepared, please relaunch with slurm\n"
          "e.g. from ./tmp call \'/home/sberton2/launchLISTslurm load_img2poly.in img2pos 1 12:00:00 10GB 100\' ")
    exit()

def img2poly(imgname):

    # convert mdis image to ISIS cube
    out_mdis2isis = subprocess.check_output(
        [f'{instr}2isis','from='+imgname+'.IMG','to=../'+tmpdir+imgname],
                        universal_newlines=True, cwd=datadir)
    # calibrate image with MDIS camera
    out_mdiscal = subprocess.check_output(
        [f'{instr}cal', 'from='+imgname+'.cub','to='+imgname+'.cal.cub'],
                    universal_newlines=True, cwd=tmpdir)
    # import spice info and geolocate
    out_spiceinit = subprocess.check_output(
            ['spiceinit', 'from='+imgname+'.cal.cub','spksmithed=true','cksmithed=true'],
                        universal_newlines=True, cwd=tmpdir)
    # trace polygon around geolocated image
    out_spiceinit = subprocess.check_output(
                ['footprintinit', 'from='+imgname+'.cal.cub','NUMVERTICES=4','INCTYPE=VERTICES'],
                            universal_newlines=True, cwd=tmpdir)
    # extract xml of polygon LON/LAT from cub and save to outdir
    out_spiceinit = subprocess.check_output(
                    ['isis2gml', 'from='+tmpdir+imgname+'.cal.cub','to='+imgname+'.gml'],
        universal_newlines=True, cwd=outdir)

if __name__ == '__main__':
    if len(sys.argv) > 1:
        imgfil = sys.argv[1]
    else:
        print('### usage: python3 img2poly.py file (file=-1 for prepro)' )
        exit()

    if imgfil == '-1':
        prepro()
    else:
        img2poly(imgfil)

    print("Great! Now copy out/*gml to the input dir of the 'coverage' algo," 
              "and symlink data/*IMG to the input dir of SfS - e.g., RING/data/.")
# .../sberton2/RING $ cp -s /att/nobackup/sberton2/RING/mercury_sp_70_75/data/*.IMG  data/. 
