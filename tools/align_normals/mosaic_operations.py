# mosaic_operations.py

from asp.functions import dem_mosaic
from tools.align_normals.config import extraction_images, validation_images


def create_mosaics(original_dir, lima_align_dir, pdir):
    comp_list = [f"{lima_align_dir}{image_id}_hs.tif" for image_id in extraction_images]
    meas_list = [f"{original_dir}{image_id}_map.tif" for image_id in extraction_images]
    meas_aligned_list = [f"{lima_align_dir}{image_id}_map.tif" for image_id in validation_images]

    dem_mosaic(imgs=comp_list, dirnam=pdir, tr=1, output_prefix="max_lit_comp.tif")
    dem_mosaic(imgs=meas_list, dirnam=pdir, tr=1, output_prefix="max_lit_meas.tif")
    dem_mosaic(imgs=meas_aligned_list, dirnam=pdir, tr=1, output_prefix="max_lit_meas_aligned.tif")
