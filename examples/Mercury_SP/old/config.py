import logging
import os

logging.basicConfig(level=logging.INFO) # filename='myapp.log',

# define projection
crs_merc_lonlat = "+proj=lonlat +units=m +a=2440.e3 +b=2440.e3 +no_defs"
crs_stereo = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=km +a=2440.0e3 +b=2440.0e3 +no_defs'  # km, else for meters a*1000, b*1000
crs_stereo_meters = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=m +a=2440.0e3 +b=2440.0e3 +no_defs'  # km, else for meters a*1000, b*1000

# global parameters
local = True
debug = False
download = True

if local:
    rootroot = '/home/sberton2/Lavoro/projects/DDAP22/' # '/home/sberton2/tmp/SP75/'
    rootdir = '/home/sberton2/Lavoro/projects/DDAP22/root/' # '/home/sberton2/tmp/SP75/'
    procroot = '/home/sberton2/Lavoro/projects/DDAP22/proc/'
    datadir = '/home/sberton2/Lavoro/projects/DDAP22/data/'
else:
    rootroot = '/adapt/nobackup/people/sberton2/RING/code/sfs_helper/examples/DDAP22/'
    rootdir = '/adapt/nobackup/people/sberton2/RING/code/sfs_helper/examples/DDAP22/root/'
    procroot = '/adapt/nobackup/people/sberton2/RING/code/sfs_helper/examples/DDAP22/proc/'
    datadir = '/adapt/nobackup/people/sberton2/RING/code/sfs_helper/examples/DDAP22/data/'

# input file with image list and characteristics
# filnam = 'CUMINDEX_LROC' # 'CUMINDEX_LROC' # 'CUMINDEX_MSGRMDS_1001' # 'INDEX_MESSDEM_1001' #
filnam = 'CUMINDEX_MSGRMDS_1001'
import_index = False # read CUMINDEX directly (and create pkl) or read stored pkl with same name and info

# routine settings
square_grid = False
cells_per_row = 5 # this results in a cpr x cpr grid (increase for larger grid with same step)
size_of_cells = 80 # km # not sure what's the impact of this

pixels_per_cell_per_side = 50
lon_step = 30
nimg_to_select = 50
min_resolution = 500
resolution_name = 'RESOLUTION' # 'HORIZONTAL_PIXEL_SCALE'

image_selection_mode = True # False
if image_selection_mode: # TODO just clustering parameters before update to real config file
    new_sel = True # False # adapt as needed

    # choose which tiles to process, or leave empty to process all of them
    cells_to_process = [0] # range(cells_per_row*cells_per_row) # [13,14,18,19,22,23]
    if len(cells_to_process) == 0:
        cells_to_process = range(cells_per_row*cells_per_row)

    imgs_to_remove = {}

# set soft paths and env vars
isisdir = "/home/sberton2/.local/share/spack/opt/spack/linux-linuxmint20-icelake/gcc-9.3.0/miniconda3-4.10.3-ianfrkasgbd4wyyr6ibwpsjlqpjyehbn/envs/isis/"
# os.environ["ISISROOT"] = isisdir
# os.environ["ISISDATA"] = "/home/sberton2/Scaricati/ISIS3/ISISDATA/"
aspdir = "/home/sberton2/.local/share/StereoPipeline-3.1.0-2022-05-18-x86_64-Linux/"
isisdata = "/home/sberton2/Scaricati/ISIS3/ISISDATA/"
