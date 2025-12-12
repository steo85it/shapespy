import sys

import logging
import os

import pandas as pd
import submitit as submitit

from sfs.config import SfsOpt

tileid = sys.argv[1]

procdir = f"/explore/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/DM2/proc/tile_{tileid}/"
config_path = f"{procdir}config.json"
SfsOpt.from_json(config_path)

from asp import mapproject, set_asp
from asp import gen_csm_line as gen_csm
from isis.functions import calibrate_lrocnac, reduce as isis_reduce, set_isis

logging.basicConfig(level=logging.INFO)


aspdir = SfsOpt.get("aspdir")
isisdir = SfsOpt.get("isisdir")
isisdata = SfsOpt.get("isisdata")
rootdir = SfsOpt.get("rootdir")
local = SfsOpt.get("local")
targetmpp = int(SfsOpt.get("targetmpp"))
ba_reduction_factor = SfsOpt.get("ba_reduction_factor")
debug = SfsOpt.get("debug")
procroot = SfsOpt.get("procroot")
datadir = SfsOpt.get("datadir") 
input_shp = SfsOpt.get("input_shp")
input_tif = SfsOpt.get("input_tif")
prioridem_full = SfsOpt.get("prioridem_full")

set_asp(aspdir)
set_isis(isisdir, isisdata)

#  Produce calibrated cubes from all selected images, reduce resolution and mapproject
# TODO not sure the path is absolute here...
num_threads = 10
def load_calibrate_project_img(idxrow, redfact=40, isisdir=isisdir, isisdata=isisdata, aspdir=aspdir):
    # for index, row in cumindex.iterrows():
    idx, row = idxrow
    img = row.img_name

    print(f"- Processing {img}...")
    if os.path.islink(f"{procdir}{img}.IMG") or os.path.exists(f"{procdir}{img}.IMG"):
        os.remove(f"{procdir}{img}.IMG")
    os.symlink(f"{datadir}{img}.IMG", f"{procdir}{img}.IMG")
    
    set_asp(aspdir)
    set_isis(isisdir, isisdata)
        
    calibrate_lrocnac(img, dirnam=procdir)

    if os.path.islink(f"{procdir}{img}.cub") or os.path.exists(f"{procdir}{img}.cub"):
        os.remove(f"{procdir}{img}.cub")
    os.symlink(f"{procdir}{img}.cal.echo.cub", f"{procdir}{img}.cub")
    
    gen_csm(f"{procdir}{img}")
    
    isis_reduce(from_=f"{img}.cal.echo.cub", to=f"{img}.cal.echo.red{targetmpp}.cub", algorithm="average",
                dirnam=procdir, sscale=redfact, lscale=redfact)
        
    # check that calibrated cameras exists for image
    assert os.path.exists(f"{procdir}{img}.cal.echo.cub")
    assert os.path.exists(f"{procdir}{img}.cal.echo.red{targetmpp}.cub")
            
    mapproject(from_=f"{procdir}{img}.cal.echo.red{targetmpp}.cub",
               to=f"{procdir}prj/{targetmpp}mpp/{img}_map.tif",
               dem=prioridem_full, dirnam=procdir, threads=num_threads)

# retrieve webpath
cumindex = pd.read_csv(f"{procdir}tmp_selection_{tileid}.csv")
df = pd.read_pickle(f"{rootdir}CUMINDEX_LROC.pkl")

df["img_name"] = df["FILE_SPECIFICATION_NAME"].str.split('/', expand=True).loc[:, 6].str.split('.', expand=True).loc[:, 0]
cumindex = df.loc[df.img_name.isin(cumindex.img_name.values)][["FILE_SPECIFICATION_NAME", "img_name"]]

# download required imgs
datadir = SfsOpt.get('datadir')
#download_img(cumindex.loc[:, 'FILE_SPECIFICATION_NAME'].str.strip().values[:],
#             source_url='http://pds.lroc.asu.edu/data/', out=datadir)
for img in cumindex[['img_name']].values:
    if not os.path.exists(f"{datadir}{img[0]}.IMG"):
        print(f"** {datadir}{img[0]}.IMG does not exist. Check download.")
        exit()

# run preliminary steps in parallel
executor = submitit.AutoExecutor(folder=f"{procdir}log_slurm")
# set timeout in min, and partition for running the job
executor.update_parameters(  # slurm_account='j1010',
        slurm_name="calproj_nac",
        slurm_cpus_per_task=num_threads,
        slurm_nodes=1,
        slurm_time=2 * 24,  # minutes
        slurm_mem='45G',
        slurm_array_parallelism=18)
# Sending calibrate and mapproject to slurm
jobs = []
jobs = executor.map_array(load_calibrate_project_img, cumindex.iterrows())
for job in jobs:
    print(job.result())
#for row in cumindex.iterrows():
#    load_calibrate_project_img(row)

exit()

for img in cumindex[['img_name']].values:

    img = img[0]
    if os.path.islink(f"{procdir}{img}.cub") or os.path.exists(f"{procdir}{img}.cub"):
        os.remove(f"{procdir}{img}.cub")
    os.symlink(f"{procdir}{img}.cal.echo.cub", f"{procdir}{img}.cub")
    
    gen_csm(f"{procdir}{img}")
    

