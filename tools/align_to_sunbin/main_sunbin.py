import sys

import pandas as pd
import os
import numpy as np

from tools.align_to_sunbin.align_to_sunbin import alignment_workflow

if __name__ == '__main__':

    tileid = int(sys.argv[1])
    tdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_{tileid}/"
    selection_df_path = os.path.join(tdir, f"final_selection_{tileid}_sel0.csv")
    selection_df = pd.read_csv(selection_df_path)
    input_imgs = selection_df.img_name.values
    base_dem_path = os.path.join(tdir, f"ldem_{tileid}_5mpp.tif")

    extraction_images = np.unique([x for x in input_imgs if x not in ['nan', np.nan]])
    extraction_images = extraction_images[:]
    nimg = len(extraction_images)
    print(f"{nimg} images to process.")
    if nimg == 0:
        print("- No images to procees. Stop.")
        exit()

    alignment_workflow(tdir, extraction_images, selection_df, base_dem_path,
                                 coarsen=1, batch_size=5, percentage=5,
                                 iter_start=0, iter_stop=1, lambda_prior=5)
