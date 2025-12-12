import os
import sys

os.chdir(f'/home/sberton2/Lavoro/projects/DDAP_NP/proc/tile_13')
from sfs.config import SfsOpt

tileid = int(sys.argv[1])
print(f"- Processing tile #{tileid}.")

SfsOpt.display()
SfsOpt.set('rootroot', "/home/sberton2/Lavoro/projects/DDAP_NP/")
SfsOpt.set('rootdir', f"{SfsOpt.get('rootroot')}root/")
SfsOpt.set('procroot', f"{SfsOpt.get('rootroot')}proc/")
SfsOpt.set('site', "t13")
procdir = f"{SfsOpt.get('procroot')}tile_{tileid}/"
# SfsOpt.set('datadir', f"{procdir}")

SfsOpt.set("crs_moon_lonlat", "+proj=lonlat +units=m +a=2439.4e3 +b=2439.4e3 +no_defs")
SfsOpt.set("crs_stereo", '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=km +a=2439.4e3 '
                         '+b=2439.4e3 +no_defs')
SfsOpt.set("crs_stereo_meters", '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=m '
                                '+a=2439.4e3 +b=2439.4e3 +no_defs')

SfsOpt.set("input_tif", f"{procdir}polar75_cut_125mpp.tif")
# SfsOpt.set("input_shp", f"{procdir}clip_{procdir}.shp")
SfsOpt.set("prioridem_full", f"{procdir}polar75_cut_125mpp.tif")
SfsOpt.set("imglist_full", f"{SfsOpt.get('rootdir')}mdis_{tileid}.in")
SfsOpt.set("pds_index_name", 'CUMINDEX_MSGRMDS_1001')
SfsOpt.set("resolution_name", 'HORIZONTAL_PIXEL_SCALE')
SfsOpt.set("import_index", False)

SfsOpt.set('calibrate', 'mdis')
SfsOpt.set("targetmpp", 150)
SfsOpt.set("min_resolution", 200)
SfsOpt.set("max_slew", 40)
SfsOpt.set('sfsdir', f"{procdir}sfs{SfsOpt.get('targetmpp')}_0p/")
SfsOpt.set("sfs_smoothness_weight", 1)
SfsOpt.set("sfs_initial_dem_constraint_weight", 1e-4)
SfsOpt.set("ba_reduction_factor", 1)

SfsOpt.set("nimg_to_select", 20)
SfsOpt.set("pixels_per_cell_per_side", 200)
SfsOpt.set("imgs_to_remove", ["EW1024066617G", "EW1006293245F"])

config_path = f"{procdir}config.json"
SfsOpt.to_json(config_path)

SfsOpt.to_json(SfsOpt.get('config_file'))

from time import time

# from tqdm import tqdm
# from rasterio._io import Resampling
from sfs.selection.images_selection import select
from sfs.preprocessing import preprocess_mdis

if __name__ == '__main__':

    to_exclude = SfsOpt.get("imgs_to_remove")

    # crop a priori DEM, project large image selection to refine with shadows
    start = time()
    preprocess_mdis(tileid)
    print(f"- Projected images for fine selection obtained after {time() - start} seconds.")

    # refine first images selection (based on footprints + azi) including shadows
    start = time()
    final_selection = select(tileid, to_exclude)
    print(f"- Selection finalized after {time() - start} seconds.")
    exit()

    # read selection from file (useful to reboot - should be updated to use csv)
    # final_selection = pd.read_pickle(f"{SfsOpt.get('procroot')}tile_{tileid}/final_selection_{tileid}.pkl")
    final_selection = pd.read_csv(f"{procdir}final_selection_{tileid}.csv")
    print(final_selection)
    if len(final_selection) < SfsOpt.get('nimg_to_select'):
        print(f"** Why do we only have {len(final_selection)} images in our selection???")
        # exit()

    # If necessary, download selected files
    # start = time()
    # download_img(final_selection.loc[:, 'FILE_SPECIFICATION_NAME'].str.strip().values[:],
    #              source_url='http://pds-imaging.jpl.nasa.gov/data/messenger/', out=procdir)
    # print(f"- Downloaded after {time() - start} seconds.")

    # crop a priori DEM, generate cameras and eventually align them
    start = time()
    # preprocess(tileid, final_selection, with_ba=True)
    print(f"- Preprocessing finalized after {time() - start} seconds.")

    # refine alignment between cameras and to DEM
    start = time()
    align_from_render(tileid)
    print(f"- Fine alignment finalized after {time() - start} seconds.")

    # check cameras and DEM resolution and launch sfs
    start = time()
    sfs_on_tile(tileid, final_selection)
    print(f"- Sfs finalized after {time() - start} seconds.")

    # prepare quality check and stats
    start = time()
    postpro(tileid, final_selection)
    print(f"- Postpro finalized after {time() - start} seconds.")
