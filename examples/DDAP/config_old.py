import logging

logging.basicConfig(level=logging.WARN) # filename='myapp.log',

# global parameters
local = True

if local:
    rootdir = '/home/sberton2/Lavoro/projects/NP/220515/'
    procroot = '/home/sberton2/Lavoro/projects/DDAP60/'
else:
    rootdir = '/att/nobackup/sberton2/RING/mercury_sp/' # '/home/sberton2/tmp/'
    procroot = '/att/nobackup/sberton2/RING/mercury_sp/' # '/home/sberton2/Works/NASA/mercury_SP/'

# input file with image list and characteristics
# filnam = 'CUMINDEX_LROC' # 'CUMINDEX_LROC' # 'CUMINDEX_MSGRMDS_1001' # 'INDEX_MESSDEM_1001' #
filnam = 'CUMINDEX_MSGRMDS_1001'
import_index = False # read CUMINDEX directly (and create pkl) or read stored pkl with same name and info

# routine settings
create_grid = True # False
cells_per_row = 24 # this results in a cpr x cpr grid (increase for larger grid with same step); if uneven, try to modify minlat/polar poly value, the ratio seems to matter
size_of_cells = 80 # km # used but impact is unsure: the total size of the grid is given by "polar_['latitude']" value in WAC_coverage (min latitude of polar polygon)

pixels_per_cell = 80
lon_step = 30
nimg_to_select = 20
min_resolution = 300

image_selection_mode = True # False
if image_selection_mode: # TODO just clustering parameters before update to real config file
    new_sel = True # False # adapt as needed

    # choose which tiles to process, or leave empty to process all of them
    cells_to_process = [197, 198, 199, 200, 230, 254, 255, 256, 257, 258, 226, 225, 224, 223, 222, 221] # [11,12,13,14,15]+[19,20,24,25]+[28,34,37,43,46,52]+[55,56,60,61]+[65,66,67,68,69] # range(81) #
    if len(cells_to_process) == 0:
        cells_to_process = range(cells_per_row*cells_per_row)

    imgs_to_remove = {}