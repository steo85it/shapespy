import logging

logging.basicConfig(level=logging.WARN) # filename='myapp.log',

# global parameters

local = False
debug = False
download = True

crs_merc_lonlat = "+proj=lonlat +units=m +a=2440.e3 +b=2440.e3 +no_defs"
crs_stereo = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=km +a=2440.e3 +b=2440.e3 +no_defs'  # km, else for meters a*1000, b*1000
crs_stereo_meters = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=m +a=2440.e3 +b=2440.e3 +no_defs'  # km, else for met

if local:
    rootdir = '/home/sberton2/Lavoro/projects/Lunar_SP/220615/root/'
    procroot = '/home/sberton2/Lavoro/projects/Lunar_SP/220615/proc/'
    datadir = '/home/sberton2/Lavoro/projects/Lunar_SP/220615/data/'
else:
    rootdir = '/adapt/nobackup/people/sberton2/RING/code/sfs_helper/examples/MSP/220825/root/' # '/home/sberton2/tmp/'
    procroot = '/adapt/nobackup/people/sberton2/RING/code/sfs_helper/examples/MSP/220825/proc/' # '/home/sberton2/Works/NASA/mercury_SP/'
    datadir = '/adapt/nobackup/people/sberton2/RING/data/'

# input file with image list and characteristics
filnam = 'CUMINDEX_LROC' # 'CUMINDEX_LROC' # 'CUMINDEX_MSGRMDS_1001' # 'INDEX_MESSDEM_1001' #
# filnam = 'CUMINDEX_MSGRMDS_1001'
import_index = True # read CUMINDEX directly (and create pkl) or read stored pkl with same name and info

# routine settings
square_grid = False
cells_per_row = 24 # this results in a cpr x cpr grid (increase for larger grid with same step); if uneven, try to modify minlat/polar poly value, the ratio seems to matter
size_of_cells = 10 # km # used if square_grid=False, else impact is unsure: the total size of the grid is given by "polar_['latitude']" value in WAC_coverage (min latitude of polar polygon)

pixels_per_cell_per_side = 50
lon_step = 30
nimg_to_select = 25
min_resolution = 30
resolution_name = 'HORIZONTAL_PIXEL_SCALE'

imgs_to_remove = {}
