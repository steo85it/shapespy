import logging
import pickle

import geopandas as gpd
import matplotlib.pyplot as plt
from tqdm import tqdm

from examples.Lunar_SP.config import imgs_to_remove, min_resolution, nimg_to_select, \
    procroot, pixels_per_cell_per_side, debug
from examples.Lunar_SP.config import resolution_name
from utils.geopandas_utils import GeoSeries_to_GeoDataFrame
from utils.gridding import new_grid
from sfs.selection.optim_imgsel import optim_imgsel_kmedoids, join_to_pixels_check_overlay

def new_square_cell(center, size):
    """
    Generate square shape with side length around coordinates
    https://gis.stackexchange.com/questions/314949/creating-square-buffers-around-points-using-shapely
    Parameters
    ----------
    center: tuple
    size: float

    Returns
    -------
    GeoSeries, polygon
    """
    from shapely.geometry import Point

    # Generate some sample data
    p1 = Point(center)
    points = gpd.GeoSeries([p1])

    # Buffer the points using a square cap style
    # Note cap_style: round = 1, flat = 2, square = 3
    buffer = points.buffer(size, cap_style=3)

    if debug:
        print(buffer)
        # Plot the results
        fig, ax1 = plt.subplots()
        buffer.boundary.plot(ax=ax1, color='slategrey')
        points.plot(ax=ax1, color='red')
        plt.show()

    return buffer


def select_images(merged_cell, cell, crs_stereo, cells_to_process):
    imgs_sel_per_group = []
    potent_img_per_group = []

    for idx, icell in tqdm(enumerate(merged_cell.groups), desc="img selection for cell "):

        if icell in cells_to_process:
            print("icell",icell)
            # select images belonging to the icell
            df_ = merged_cell.get_group(icell)
            df_ = gpd.overlay(df_, GeoSeries_to_GeoDataFrame(cell.iloc[icell]), how='intersection')

            # Prepare "pixels" (sub-cells)
            # Dividing each cell in a 50x50 grid of "pixels" to check coverage by images
            pixels = new_grid(n_cells=pixels_per_cell_per_side, bounds=cell.bounds.iloc[icell].values)
            pixels = gpd.GeoDataFrame(pixels, columns=['geometry'],
                                      crs=crs_stereo)

            if debug:
                print(pixels)
                ax = pixels.plot(facecolor="none", edgecolor='grey')
                plt.savefig(f"{procroot}tst1{idx}.png")
                plt.show()
                # exit()

            # remove some specific image?
            try:
                if len(imgs_to_remove[icell])>0:
                    df_ = df_.loc[~df_.img_name.isin(imgs_to_remove[icell])]
            except:
                logging.warning(f"No key to remove specific images in imgs_to_remove for cell {icell}.")

            img_with_max_resol_per_cell = df_.loc[df_[resolution_name]<=min_resolution]['img_name'].values

            # pass table of images in icell and pixels coordinates in icell to the selection algorithm
            # pass sub-solar longitude with all digits to give clustering more freedom
            try:
                imgs_sel_per_group.append(optim_imgsel_kmedoids(df_, pixels = pixels, min_overlay=0.2))
            except:
                try:
                    logging.warning(
                        f"### Reducing min_overlay to 5% to get enough images. Check quality.")
                    imgs_sel_per_group.append(optim_imgsel_kmedoids(df_, pixels = pixels, min_overlay=0.05))
                except:
                    # remove images with too little overlay or low resolution
                    logging.warning(f"Failed to select images ({len(img_with_max_resol_per_cell)} ~ minimum of {nimg_to_select}? "
                                    f"Else min_overlay removes too many images"
                                    f"), get all (after selection).")
                    imgs_sel_per_group.append(img_with_max_resol_per_cell)

            img_with_max_resol_per_cell = join_to_pixels_check_overlay(df_, pixels, min_overlay=0.2).loc[df_[resolution_name] <= min_resolution]['img_name'].values

            potent_img_per_group.append(img_with_max_resol_per_cell)

        else:
            imgs_sel_per_group.append([])
            potent_img_per_group.append([])

    # print(imgs_sel_per_group)
    # remove empty elements
    # imgs_sel_per_group = [x for x in imgs_sel_per_group if len(x)>0]
    # dict of {icell:[image selection]}
    # print(len(merged_cell.groups),len(imgs_sel_per_group))
    sel_per_tile = dict(zip(merged_cell.groups, imgs_sel_per_group))
    ioi_per_tile = dict(zip(merged_cell.groups, potent_img_per_group))

    # save to pkl
    with open(f'{procroot}imgsel.pkl', 'wb') as f:
        pickle.dump([merged_cell, sel_per_tile], f)
    # exit()
    # write to csv
    # print(sel_per_tile)
    # pd.DataFrame(sel_per_tile).to_csv(f"{procroot}imgsel.csv")
    # make some plots of selection statistics
    # for tile, img_list in sel_per_tile.items():
    #     # print(img_list)
    #     gdf_sel = gpd.GeoDataFrame(merged.loc[merged['img_name'].isin(img_list)])
    #     gdf_sel.crs = crs_stereo
    #     gdf_sel.plot()
    #     plt.savefig(f"{procroot}tst_{tile}.png")
    #     plt.clf()
    #     gdf_sel['sol_lon'].hist()
    #     plt.savefig(f"{procroot}tst1_{tile}.png")

    return sel_per_tile, ioi_per_tile

if __name__ == '__main__':

    center = (159.45826, 97.18430)
    size = 1.
    new_square_cell(center, size)