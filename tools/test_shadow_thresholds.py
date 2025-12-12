from glob import glob
import pandas as pd
from asp.functions import set_asp, otsu_threshold
from p_tqdm import p_umap
from functools import partial

procdir = '/explore/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/DM2b4/proc/tile_0/sel_0/'

# aspdir = "/home/sberton2/.local/share/StereoPipeline-3.3.0-Linux/"
aspdir = "/home/sberton2/nobackup/.local/opt/StereoPipeline-3.3.0-Linux/"

set_asp(aspdir)

imgs = glob(procdir + 'prj/ba_align/*_map.tif')[:]

tmp = p_umap(partial(otsu_threshold,dirnam=procdir, #pattern_to_wait=f'Otsu threshold for image {imgs[-1]}',
                   pattern=r'Otsu threshold for image (.*?): ([\d.]+)',
                     timeout=120, delay=5), imgs, desc='otsu', total=len(imgs))
#thresholds_df = pd.DataFrame.from_dict([tmp]).T
thresholds_df = pd.concat(tmp)

thresholds_df.index = [f.split('/')[-1].split('_map')[0] for f in thresholds_df.index]
thresholds_df.columns = ['otsu_threshold']
print(thresholds_df)
thresholds_df.to_csv(procdir+'otsu_thresholds.csv')
print('mean threshold:', thresholds_df.mean().values)
print('median threshold:', thresholds_df.median().values)
print('std threshold:', thresholds_df.std().values)
