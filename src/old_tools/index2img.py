import os

import numpy as np
import pandas as pd
import wget
from tqdm import tqdm

# global parameters
import_index = False

filnam = 'CUMINDEX_LROC' # 'CUMINDEX_LROC' # 'CUMINDEX_MSGRMDS_1001' # 'INDEX_MESSDEM_1001' #

local = 1
if local:
    root = '/home/sberton2/tmp/LDAP/'
else:
    root = '/att/nobackup/sberton2/LDAP/'

datadir = root + 'data/'
tmpdir = root + 'tmp/'
outdir = root + 'out/'

def prepro(selected_images,import_data=True, rootdir=root):

    if not os.path.exists(datadir):
        os.mkdir(datadir)
    if not os.path.exists(tmpdir):
        os.mkdir(tmpdir)
    if not os.path.exists(outdir):
        os.mkdir(outdir)
    if not os.path.exists(rootdir + 'gml/'):
        os.mkdir(rootdir + 'gml/')

    np.savetxt(tmpdir + 'download_img.wget',np.array([f'wget -nc {f}' for f in selected_images]),fmt="%s")
    if import_data:
        for f in tqdm(selected_images[:]):
            print("Downloading", len(selected_images), "files...")
            wget.download(f,datadir) # '/run/media/sberton2/Elements/LDAP/.') #

    img_to_process = [x.split('/')[-1].split('.')[0] for x in selected_images]
    # print(img_to_process)
    np.savetxt(tmpdir + 'load_img2poly.in', np.array(['python3 img2poly.py ' + x.split('.')[0] for x in img_to_process]),
               fmt="%s")
    print(f"load file prepared, please relaunch with slurm: {tmpdir + 'load_img2poly.in'}")
    exit()


def extract_img(df,imgfile,rootdir=root):

    list_of_images = pd.read_csv(f'{rootdir}{imgfile}', header=None)
    print(f"n_images in input file {imgfile}: {len(list_of_images)}")
    list_of_images = [x + 'E' for x in list_of_images.loc[:, 0].values]
    df = df.loc[df['PRODUCT_ID'].isin(list_of_images)]

    return df

if __name__ == '__main__':
    pass
