import sys

from asp.functions import sfs_blend, set_asp, gdal_translate
import xarray as xr
import rioxarray
from rasterio._io import Resampling
import os

def prepare_sfs_blend(dirnam, maxlit_path, sfsdem_path, prioridem_path,
                      image_threshold=0.005, weight_blur_sigma=3,
                      lit_blend_length=5, shadow_blend_length=5,
                      min_blend_size=5,
                      output_dem='ar-sfs-dem.tif', output_weight='ar-sfs-weight.tif',
                      aspdir="/home/sberton2/nobackup/.local/opt/StereoPipeline-3.5.0-2025-04-28-x86_64-Linux/",
                      stdout=None,
                      ):

    # tileid = sys.argv[1]
    #
    # dirnam = f"/explore/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/deliverable/A300_A3_tile_0/"
    # # dirnam = f"/explore/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_{tileid}/"
    # #
    # maxlit_path = dirnam+'ar-max-lit.tif' # 'sel_0/products/DM00_GLDOMOS_001.tif'
    # sfsdem_path = dirnam+'ar-sfs-dem-noblend.tif' # 'sel_0/products/DM00_GLDELEV_001.tif'
    maxlit_upd_path = dirnam / 'tmp' / 'max-lit-regrid.tif' # 'sel_0/DM00_GLDOMOS_001_upd.tif'
    # prioridem_path = f"{dirnam}ar-lola-improved.tif" # ldem_0.tif"

    os.makedirs(dirnam / "tmp", exist_ok=True)
    # reproject match maxlit to sfs/lola dem
    # if not os.path.exists(maxlit_upd_path):
    maxlit = xr.open_dataarray(maxlit_path)
    sfsdem = xr.open_dataarray(sfsdem_path)
    maxlit_upd = maxlit.rio.reproject_match(sfsdem, resampling=Resampling.cubic_spline)
    maxlit_upd.rio.to_raster(maxlit_upd_path, compress='zstd')

    set_asp(aspdir)

    # Bring input DEM to desired resolution
    # gdal_translate(dirnam, filin=f"{dirnam}ldem_0_orig.tif",
    #                filout=prioridem_path,
    #                tr=f"1 1", r='cubicspline')

    sfs_blend(dirnam=dirnam, lola_dem=prioridem_path, sfs_dem=sfsdem_path,
              max_lit_image_mosaic=maxlit_upd_path,
              image_threshold=image_threshold, weight_blur_sigma=weight_blur_sigma,
              lit_blend_length=lit_blend_length, shadow_blend_length=shadow_blend_length,
              min_blend_size=min_blend_size,
              output_dem=output_dem, #sfs_blend/run_sfs_blend_it005_wbs3_lbl5_sbl5_mbs5.tif',
              output_weight=output_weight, # sfs_blend/lola_sfs_weight_it005_wbs3_lbl5_sbl5_mbs5.tif'
              stdout=stdout
              )
