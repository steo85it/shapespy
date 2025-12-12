import sys

import pandas as pd
import os
import numpy as np

# from tools.align_normals.iterative_alignment_workflow import iterative_alignment_workflow
from tools.align_normals.iterative_alignment_with_reference import iterative_alignment_workflow

if __name__ == '__main__':

    tileid = int(sys.argv[1])
    # tdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_{tileid}/"
    tdir = f"/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Moon/CAD1/proc/tile_{tileid}/"
    # clusters = pd.read_csv(f"{tdir}unique_best_2.0m.csv", header=None)
    base_dem_path = os.path.join(tdir, f"ldem_{tileid}_5mpp.tif")
    # if tileid == 0:
    #     selection_df_path = os.path.join(tdir, f"final_selection_{tileid}_sel0_upd.csv")
    # else:
    selection_df_path = os.path.join(tdir, f"final_selection_{tileid}_sel0.csv")
    selection_df = pd.read_csv(selection_df_path)
    input_imgs = selection_df.img_name.values

    # tdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Moon/CH3v2/proc/tile_0/"
    # # tdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/sfs/Mercury/MSP/proc/tile_0/"
    # clusters = pd.read_csv(f"{tdir}unique_images_clusters_below_1.8m.csv", header=None)
    # base_dem_path = os.path.join(tdir, "ldem_0.tif")
    # selection_df_path = os.path.join(tdir, "filtered_selection_CH3v2_0.csv")
    # input_imgs = clusters.values[0, :]
    # selection_df = pd.read_csv(selection_df_path)
    # print(input_imgs)
    # exit()

    # input_imgs = clusters.iloc[[0,1,7]].values.ravel()
    extraction_images = np.unique([x for x in input_imgs if x not in ['nan', np.nan]])
    extraction_images = extraction_images[:]
    nimg = len(extraction_images)
    print(f"{nimg} images to process.")
    if nimg == 0:
        print("- No images to procees. Stop.")
        exit()

    # REMOVE BAD IMAGES
    if tileid == 0 and False:
        baseline_dir = f"{tdir}lima_ba_1/iteration_0/"
        baseline_df = pd.read_parquet(f"{baseline_dir}residuals_data.parquet")
        baseline_df['2d_shift'] = baseline_df[['x_shift', 'y_shift']].apply(np.linalg.norm, axis=1)
        robust_max = 20
        to_exclude = baseline_df.loc[baseline_df.percentile_85_residuals_post > robust_max][
                  ["image", "percentile_85_residuals_post", "2d_shift"]]
        extraction_images = [x for x in extraction_images if x not in to_exclude.image.values]
        print(f"- Removing {len(to_exclude)} bad images, keeping {len(extraction_images)}.")
        selection_df.loc[selection_df.img_name.isin(extraction_images)].to_csv(f"{tdir}final_selection_{tileid}_sel0_upd.csv")
    # END

    iterative_alignment_workflow(tdir, extraction_images, selection_df, base_dem_path,
                                 coarsen=1, batch_size=10, percentage=5,
                                 iter_start=0, iter_stop=1, lambda_prior=1e-4)
