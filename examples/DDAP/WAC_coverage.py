import glob
import logging
import os
import pickle
import time
import xml.etree.cElementTree as ET

import fiona
import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from shapely.geometry import Polygon, mapping
from tqdm import tqdm
import colorcet as cc

from examples.DDAP.config import import_index, image_selection_mode, create_grid, pixels_per_cell, lon_step, \
    rootdir, \
    procroot, filnam, \
    new_sel, imgs_to_remove, cells_per_row, cells_to_process, min_resolution, nimg_to_select, size_of_cells
from utils.geopandas_utils import GeoSeries_to_GeoDataFrame, to_square
# from optim_imgsel import optim_imgsel, optim_imgsel2, optim_imgsel3
from utils.gridding import new_grid
from sfs.preprocessing import pds3_to_df
# define projection
from sfs.selection.optim_imgsel import optim_imgsel_kmedoids, join_to_pixels_check_overlay

crs_merc_lonlat = "+proj=lonlat +units=m +a=2440.e3 +b=2440.e3 +no_defs"
crs_stereo = '+proj=stere +lat_0=90 +lon_0=0 +lat_ts=90 +k=1 +x_0=0 +y_0=0 +units=km +a=2440.0e3 +b=2440.0e3 +no_defs'  # km, else for meters a*1000, b*1000


# per each cell, retrieve
def select_images(merged_cell):
    imgs_sel_per_group = []
    potent_img_per_group = []
    # print(merged_cell.groups)
    for idx, icell in tqdm(enumerate(merged_cell.groups)):
        if icell in cells_to_process:
            # print("icell",icell)
            # select images belonging to the icell
            df_ = merged_cell.get_group(icell)
            df_ = gpd.overlay(df_, GeoSeries_to_GeoDataFrame(cell.iloc[icell]), how='intersection')

            # prepare "pixels" (sub-cells)
            # print("bounds", idx, cell.bounds.iloc[idx].values)
            pixels = new_grid(n_cells_per_side=size_of_cells, bounds=cell.bounds.iloc[icell].values)
            pixels = gpd.GeoDataFrame(pixels, columns=['geometry'],
                                      crs=crs_stereo)
            # ax = pixels.plot(facecolor="none", edgecolor='grey')
            # plt.savefig(f"{procroot}tst1{idx}.png")

            # remove some specific image?
            try:
                if len(imgs_to_remove[icell]) > 0:
                    df_ = df_.loc[~df_.img_name.isin(imgs_to_remove[icell])]
            except:
                logging.warning(f"No key to remove specific images in imgs_to_remove for cell {icell}.")

            img_with_max_resol_per_cell = df_.loc[df_['HORIZONTAL_PIXEL_SCALE'] <= min_resolution]['img_name'].values
            # pass table of images in icell and pixels coordinates in icell to the selection algorithm
            # pass sub-solar longitude with all digits to give clustering more freedom
            try:
                imgs_sel_per_group.append(optim_imgsel_kmedoids(df_, pixels=pixels, min_overlay=0.05))
            except:
                try:
                    logging.warning(
                        f"### Reducing min_overlay to 5% to get enough images. Check quality.")
                    imgs_sel_per_group.append(optim_imgsel_kmedoids(df_, pixels=pixels, min_overlay=0.02))
                except:
                    # remove images with too little overlay or low resolution
                    logging.warning(
                        f"Failed to select images ({len(img_with_max_resol_per_cell)} ~ minimum of {nimg_to_select}? "
                        f"Else min_overlay removes too many images"
                        f"), get all (after selection).")
                    imgs_sel_per_group.append(img_with_max_resol_per_cell)

            img_with_max_resol_per_cell = \
            join_to_pixels_check_overlay(df_, pixels, min_overlay=0.1).loc[df_['HORIZONTAL_PIXEL_SCALE'] <= min_resolution][
                'img_name'].values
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

    if not os.path.exists(f'{procroot}'):
        os.mkdir(f'{procroot}')
    if not os.path.exists(f'{procroot}plt'):
        os.mkdir(f'{procroot}plt')

    if create_grid:

        # only needed once, to import index
        if import_index:
            df = pds3_to_df(rootdir, filnam)
        # just read pkl
        else:
            df = pd.read_pickle(rootdir + filnam + '.pkl')

        # print columns
        print("Columns in imported df:")
        print(df.columns)

        if filnam == 'CUMINDEX_MSGRMDS_1001':
            # select interesting columns
            # reticle_cols = [x for x in df.columns if ('RETICLE' in x) & ('ITUDE' in x)] # all N/A ...
            ext_cols = ['VOLUME_ID', 'PATH_NAME', 'FILE_NAME', 'HORIZONTAL_PIXEL_SCALE', 'SUB_SOLAR_LONGITUDE',
                        'INCIDENCE_ANGLE', 'EXPOSURE_DURATION', 'STANDARD_DEVIATION', 'SATURATED_PIXEL_COUNT',
                        'MISSING_PIXELS']  # +reticle_cols
        elif filnam == 'INDEX_MESSDEM_1001':
            ext_cols = [x for x in df.columns if 'LATITUDE' in x]
            logging.debug(ext_cols)
        else:
            ext_cols = df.columns

        pd.set_option('display.max_columns', None)
        # print only interesting columns
        selected_rows = (df['CENTER_LATITUDE'] >= 60)
        df = df.loc[selected_rows & (df['INSTRUMENT_ID'] == 'MDIS-WAC'), ext_cols + ['CENTER_LATITUDE']]
        print(df.sort_values(by='CENTER_LATITUDE'))
        # polygon of polar region (minimum latitude of polar - defined below - defines the max extension of the grid)
        polar_ = pd.DataFrame(np.arange(0, 360, 1), columns=['longitude'])
        polar_[
            'latitude'] = 60  # 83. # this defines the size of the cells together with cells_per_row # but weird rectangle if reduced to 30 or 60
        polar_ = gpd.GeoDataFrame([Polygon(polar_.values)], columns=['geometry'])
        polar_.crs = crs_merc_lonlat
        polar_ = polar_.to_crs(crs_stereo)

        # get smallest square around selected polar circle (we want a square final map in stereo proj)
        polar_['geometry'] = polar_['geometry'].map(to_square)

        fig, ax = plt.subplots()
        polar_.plot(ax=ax)

        for idx, polcir in enumerate([84., 82., 70., 60.]):
            polar_ = pd.DataFrame(np.arange(0, 360, 1), columns=['longitude'])
            polar_['latitude'] = polcir  # this defines the size of the grid
            polar_ = gpd.GeoDataFrame([Polygon(polar_.values)], columns=['geometry'])
            polar_.crs = crs_merc_lonlat
            polar_ = polar_.to_crs(crs_stereo)
            polar_.plot(ax=ax, color=['red', 'blue', 'red', 'blue'][idx], alpha=0.5)

        plt.savefig(f"{rootdir}square_latcircles.png")
        # plt.show()
        # exit()

        # read gml files (shapes of images)
        files = glob.glob(f"{procroot}out/*.gml")[
                :]  # ["/home/sberton2/tmp/LDAP/M1195307097RE.gml"] #/home/sberton2/tmp/LDAP/M1119194225LE.GML"]
        df_list = []
        logging.info("Reading img shapes in .gml files...")
        for f in tqdm(files[:]):
            tree = ET.ElementTree(file=f)  # '/home/sberton2/tmp/test.xml') #
            coords = [t.text for t in tree.getroot().findall('.//{http://www.opengis.net/gml}coordinates')][
                0].strip().split(' ')
            coords = [x.split(',') for x in coords]
            df_ = pd.DataFrame(coords, columns=['longitude', 'latitude']).astype(
                'float')  # gdf assumes LON in [-180,180]
            # normalize longitudes to [-180,180] (simply subtracting 180 causes mirroring over pole)
            df_['longitude'] = np.mod(df_['longitude'].values - 180.0, 360.0) - 180.0
            df_list.append(df_)
            # exit()

        # set-up gpd of geolocalised images and convert to stereo proj
        gpol = gpd.GeoDataFrame([Polygon(x.values) for x in df_list], columns=['geometry'])
        gpol.crs = crs_merc_lonlat
        gpol_stereo = gpol.to_crs(crs_stereo)
        gpol_stereo = gpol_stereo.reset_index().rename({'index': 'img_id'}, axis=1)
        gpol_stereo['img_name'] = [x.split('/')[-1].split('.')[0] for x in files]
        # compute intersection between images and psr
        # gpd_overlay = gpd.overlay(polar_, gpol_stereo.reset_index(), how='intersection')

        df['img_name'] = [x.split('.')[0] for x in df['FILE_NAME'].values]
        img_sel_ = pd.merge(gpol_stereo, df, left_on='img_name', right_on='img_name')

        # print("df_list (base of gpol)")
        # print(pd.concat(df_list).sort_values(by='latitude'))
        # print("gpol")
        # print(gpol_stereo.to_crs(crs_merc_lonlat))
        # print("df")
        # print(df.sort_values(by='CENTER_LATITUDE'))
        # print("img sel")
        # print(img_sel_.sort_values(by='CENTER_LATITUDE'))
        # exit()

        select_criteria = ((img_sel_['HORIZONTAL_PIXEL_SCALE'] < min_resolution) & (
                    img_sel_['HORIZONTAL_PIXEL_SCALE'] > 0.) & (90. - img_sel_['INCIDENCE_ANGLE'] > 3.)
                           & (img_sel_['EXPOSURE_DURATION'] < 150) & (img_sel_['STANDARD_DEVIATION'] < 200) & (
                                       img_sel_['SATURATED_PIXEL_COUNT'] < 10)
                           # & (img_sel_['EXPOSURE_DURATION'] > 2000) #& (img_sel_['STANDARD_DEVIATION'] < 200) & (img_sel_['SATURATED_PIXEL_COUNT'] < 10) # only long exp
                           )
        img_sel_ = img_sel_.loc[select_criteria]
        # cut images to polar cap
        gdf_within = gpd.overlay(img_sel_, polar_,
                                 how='intersection')  # results in map with radius ~400 km around central point
        # gdf_within = gpd.overlay(img_sel_,gpd.GeoDataFrame([s.unary_union],crs=crs_stereo,columns=['geometry']),how='intersection') # results in map with radius ~500 km around SP
        # gdf_within = img_sel_.loc[img_sel_.geometry.within(s.unary_union)] # results in map with radius ~400 km around SP
        # print(img_sel_)
        # print(polar_)
        polar_.plot()
        plt.savefig(f"{rootdir}tst_polar.png")
        gpd.GeoDataFrame(img_sel_).plot()
        plt.savefig(f"{rootdir}tst_imgsel.png")
        # exit()

        # select images
        # print(gdf_within.columns)
        # print(len(gdf_within))
        # exit()

        # print(gdf_within)
        # # import images
        # import_data = True
        # tmp = gdf_within.loc[:, ['VOLUME_ID', 'PATH_NAME', 'FILE_NAME']]
        # imglist = [''.join([x, '/', y, z]) for x, y, z in zip(tmp['VOLUME_ID'], tmp['PATH_NAME'], tmp['FILE_NAME'])]
        #
        # pdsroot = 'http://pds-imaging.jpl.nasa.gov/data/messenger/'
        #
        # if import_data:
        #     print("Downloading", len(imglist), "files...")
        #     # for f in imglist[:]:
        #     #    wget.download(pdsroot+f,datadir)
        #     results = ThreadPool(8).imap_unordered(download_url, [pdsroot + x for x in imglist[:]])
        #     for r in results:
        #         print(r)
        # exit()
        #
        # ax = gdf_within.plot(markersize=.1, figsize=(12, 8), column='HORIZONTAL_PIXEL_SCALE', cmap='jet')
        # plt.savefig(f"{procroot}tst0.png")

        gdf_within['sol_lon'] = (gdf_within['SUB_SOLAR_LONGITUDE'].values / lon_step).astype(int) * lon_step

        if image_selection_mode:
            # get grid (n_cells --> (n_cells,n_cells))
            grid_cells = new_grid(n_cells_per_side=cells_per_row, bounds=gdf_within.total_bounds)
            cell = gpd.GeoDataFrame(grid_cells, columns=['geometry'],
                                    crs=crs_stereo)

            # plot annotated cells over region
            if True:
                # plot circles at 82 and 84 deg N
                fig, ax1 = plt.subplots()

                # plt.savefig(f"{rootdir}tst_pol_{polcir}.png")
                # exit()
                # print(cell.reset_index())
                cell_plt = cell.copy()
                cell_plt.reset_index().plot(column='index', cmap='viridis', edgecolor="grey", ax=ax1)
                cell_plt['coords'] = cell_plt['geometry'].apply(lambda x: x.representative_point().coords[:])
                cell_plt['coords'] = [coords[0] for coords in cell_plt['coords']]
                for idx, row in cell_plt.reset_index().iterrows():
                    plt.annotate(xy=row['coords'],  # s=row['index'],
                                 horizontalalignment='center', text=f"{idx}")
                plt.xlabel("x distance from NP, km")
                plt.ylabel("y distance from NP, km")

                for idx, polcir in enumerate([60., 70., 82., 84.]):
                    polar_ = pd.DataFrame(np.arange(0, 360, 1), columns=['longitude'])
                    polar_['latitude'] = polcir
                    polar_ = gpd.GeoDataFrame([Polygon(polar_.values)], columns=['geometry'])
                    polar_.crs = crs_merc_lonlat
                    polar_ = polar_.to_crs(crs_stereo)
                    polar_.plot(ax=ax1, color=['red', 'blue', 'red', 'blue'][idx], alpha=0.5)

                plt.savefig(f"{rootdir}ring_tiles_tracks.png")  # plot grid with latitude rings
                # plt.show()
                # exit()
            #
            # # # # check in which cell a point is
            # tst = gpd.GeoDataFrame(geometry=gpd.points_from_xy([180,152.8,142,0],[82,83.6,85.6,84]),crs=crs_merc_lonlat)
            # print(tst.to_crs(crs_stereo))
            # print(tst.to_crs(crs_stereo).geometry.values)
            # merged = gpd.sjoin(tst.to_crs(crs_stereo), cell, how='right', op='within')
            # print(merged)
            # print(merged.dropna().values[0])
            # print(merged.dropna().to_crs(crs_merc_lonlat).geometry.values[0])
            # # # cell "21/42"
            # # x0163682.0
            # # y0-193969.0
            # # dx106668.085
            # # dy106668.085
            # exit()
            # FYI: 82N ~ 250 km from NP, 84N ~ 350 km from NP

            if new_sel:
                # fill images in grid
                merged = gpd.sjoin(gdf_within, cell, how='left', op='intersects').rename({'index_right': 'cell'},
                                                                                         axis=1)
                # prepare groups
                merged_cell = merged.groupby('cell')
                sel_per_tiles, pot_per_tiles = select_images(merged_cell=merged_cell)
                print(sel_per_tiles)
                print(pot_per_tiles)
            else:
                with open(f'{procroot}imgsel.pkl', 'rb') as f:
                    merged_cell, sel_per_tiles = pickle.load(f)

            # merged = merged_cell.mean().reset_index()
            # print(merged)

            # remove empty cells from dict before generating output selection
            sel_per_tiles = {k: v for k, v in sel_per_tiles.items() if v is not None}
            # check solar longitude + resolution coverage
            for icell, imgs in sel_per_tiles.items():
                if icell in cells_to_process:
                    # print(merged_cell.get_group(icell).loc[merged_cell.get_group(icell).img_name.isin(sel_per_tiles[icell])][['img_name','sol_lon']])
                    # exit()
                    #
                    # dumpimg = pd.DataFrame(sel_per_tiles[icell],columns=['imgs'])
                    # dumpimg['npix'] = 0.

                    # get df with all images, with first N imgs coming from selection, the rest just for bundle-adjustment
                    sel_df = merged_cell.get_group(icell).loc[merged_cell.get_group(icell).img_name.isin(
                        sel_per_tiles[icell])][['img_name', 'sol_lon', 'HORIZONTAL_PIXEL_SCALE', 'INCIDENCE_ANGLE']]
                    pot_df = merged_cell.get_group(icell).loc[merged_cell.get_group(icell).img_name.isin(
                        pot_per_tiles[icell])][['img_name', 'sol_lon', 'HORIZONTAL_PIXEL_SCALE', 'INCIDENCE_ANGLE']]

                    print(f"pot_df pre (cell {icell}):", len(pot_df))

                    # remove sel_df IMG from pot_df
                    img_already_sel = pd.merge(pot_df, sel_df, how='inner', on=['img_name'])['img_name']
                    pot_df = pot_df[~pot_df['img_name'].isin(img_already_sel)]
                    print("pot_df post:", len(pot_df))

                    cos_sol_lon = np.cos(np.deg2rad(sel_df[['sol_lon']].values))
                    print("mean/std of cos(lon) of selection =", np.mean(cos_sol_lon), np.std(cos_sol_lon))

                    if len(pot_df) > 52:
                        # sample 52 - nimg_to_select images for bundle-adjustment (52 is given by a..z+A..Z .cub filenames)
                        # get uniform sampling among Sun lon_groups
                        count_df = pot_df.reset_index().groupby(["sol_lon"])["index"].count().reset_index(name="count")
                        pot_df = pot_df.merge(count_df, how='inner', on='sol_lon')
                        pot_df['weights'] = (1. / len(count_df)) / pot_df['count'].values
                        pot_df = pot_df.sample(n=52 - nimg_to_select, weights="weights")[
                            ['img_name', 'sol_lon', 'HORIZONTAL_PIXEL_SCALE', 'INCIDENCE_ANGLE']]  # , random_state=2)

                    tot_df = np.vstack([sel_df.values, pot_df.values])
                    tot_df = pd.DataFrame(tot_df, columns=sel_df.columns).drop_duplicates()

                    # merged_cell.get_group(icell).loc[merged_cell.get_group(icell).img_name.isin(
                    #     sel_per_tiles[icell])][['img_name','sol_lon','HORIZONTAL_PIXEL_SCALE']]
                    tot_df.to_csv(
                        f"{rootdir}mdis_{icell}.in", header=None, index=None, sep='\t')
                    # exit()

                    # write to shapefile
                    # Define a polygon feature geometry with one attribute
                    schema = {
                        'geometry': 'Polygon',
                        'properties': {'id': 'int'}
                    }
                    filename = f"{rootdir}clip_{icell}.shp"
                    # print(cell.iloc[icell].values[0])
                    with fiona.open(filename, 'w', 'ESRI Shapefile', schema, crs=crs_stereo) as c:
                        ## If there are multiple geometries, put the "for" loop here
                        c.write({
                            'geometry': mapping(cell.iloc[icell].values[0]),
                            'properties': {'id': 123},
                            'crs': crs_stereo
                        })
                    logging.info("## Tile polygon ESRI shapefile written to", filename)

                    # print(cell.bounds.iloc[idx].values)
                    # print(cell.geometry.area) # km 11392 for ncells=8
                    merged = merged_cell.get_group(icell)
                    # print(gpd.GeoDataFrame({'geometry': cell.iloc[idx]}))
                    # imgtot = gpd.overlay(merged,GeoSeries_to_GeoDataFrame(cell.iloc[idx]),how='intersection').plot()
                    # plt.savefig(f"{procroot}tst.png")
                    # exit()
                    cut_ = gpd.overlay(merged, GeoSeries_to_GeoDataFrame(cell.iloc[icell]), how='intersection')
                    # prepare movie
                    gb_ = cut_.groupby('sol_lon')
                    # print(gb_.groups)
                    # print(cut_.loc[cut_['img_name'].isin(imgs)])
                    if False:
                        for idg, gr in enumerate(np.arange(0, 360, lon_step)):  # gb_.groups):
                            # print(gr)
                            # print(gb_.get_group(gr))
                            # print(imgs)
                            # sel_ = gb_.get_group(gr).loc[gb_.get_group(gr)['img_name'].isin(imgs)]
                            fig, ax = plt.subplots()
                            GeoSeries_to_GeoDataFrame(cell.iloc[icell]).plot(ax=ax, facecolor='white', edgecolor="grey")
                            try:
                                gb_.get_group(gr).plot(column='HORIZONTAL_PIXEL_SCALE', cmap='viridis', alpha=0.2,
                                                       edgecolor="grey", ax=ax)  # facecolor='grey')
                            except:
                                logging.debug("nothing here1")
                            try:
                                gb_.get_group(gr).loc[gb_.get_group(gr)['img_name'].isin(imgs)].plot(
                                    column='HORIZONTAL_PIXEL_SCALE', cmap='viridis', ax=ax)
                                plt.title(f"Cell coverage at Sun longitude {gr} deg "
                                          f"({len(gb_.get_group(gr).loc[gb_.get_group(gr)['img_name'].isin(imgs)])}/{len(gb_.get_group(gr))} selected)")
                            except:
                                try:
                                    plt.title(
                                        f"Cell coverage at Sun longitude {gr} deg (0/{len(gb_.get_group(gr))} selected)")
                                except:
                                    plt.title(f"Cell coverage at Sun longitude {gr} deg (0/0 selected)")
                                logging.debug("nothing here")
                            scatter = ax.collections[-1]
                            plt.colorbar(scatter, ax=ax, extend='min')  # , vmin=150, vmax=350)
                            plt.ylabel("y, km from NP")
                            plt.xlabel("x, km from NP")
                            plt.savefig(f"{rootdir}cov_{icell}_{idg}.png")

                    else:  # plot all selected images on a single tile to evaluate coverage
                        fig, ax = plt.subplots()
                        if len(imgs) > nimg_to_select:
                            print("### Too many sel_imgs:", len(imgs), ". Probably some issue!!!")
                        cut_.loc[cut_['img_name'].isin(imgs)].plot(column='sol_lon', cmap=cc.cm.colorwheel, alpha=0.2,
                                                                   edgecolor="grey", ax=ax, vmin=0, vmax=359)
                        scatter = ax.collections[-1]
                        plt.colorbar(scatter, ax=ax, extend='min')  # , vmin=150, vmax=350)
                        plt.title(f"Cell coverage with {len(imgs)} images.")
                        plt.ylabel("y, km from NP")
                        plt.xlabel("x, km from NP")
                        plt.savefig(f"{rootdir}covtot_{icell}.png")
                        # exit()

        else:
            # prepare a grid to the desired resolution
            grid_cells = new_grid(n_cells_per_side=pixels_per_cell, bounds=gdf_within.total_bounds)
            cell = gpd.GeoDataFrame(grid_cells, columns=['geometry'],
                                    crs=crs_stereo)

            # prepare groups
            gb = gdf_within.groupby('sol_lon')
            for icell, solon in tqdm(enumerate(gb.groups)):

                gdf_ = gb.get_group(solon)[['HORIZONTAL_PIXEL_SCALE', 'geometry']]
                logging.info(f"Processing {icell} group with {len(gdf_)} elements...")

                # merge the 2 gdf
                merged = gpd.sjoin(gdf_, cell, how='left', op='intersects')
                # print(merged)

                start = time.time()

                try:  # Compute stats per grid cell -- aggregate to grid cells with dissolve
                    dissolve = merged.dissolve(by="index_right",
                                               aggfunc="min")  # if it gives issues (found non-noded intersection between) check pygeos installation

                    # put this into a copy of cell
                    cell_ = cell.copy()
                    cell_.loc[dissolve.index, 'HORIZONTAL_PIXEL_SCALE'] = dissolve['HORIZONTAL_PIXEL_SCALE'].values
                    del dissolve

                    # get lon lat of centroids of cells
                    tmp_ = cell_.to_crs(crs_merc_lonlat)[['HORIZONTAL_PIXEL_SCALE', 'geometry']]


                    def getXY(pt):
                        return (np.round(pt.x, 3), np.round(pt.y, 3))


                    centroidseries = tmp_['geometry'].centroid
                    centroidlist = map(getXY, centroidseries)
                    tmp_['centroid'] = list(centroidlist)
                    tmp_.to_pickle(f"{procroot}NACresSP_sollon_grp{icell}_{int(800 / pixels_per_cell)}km.pkl")

                    ax = cell_.plot(column='HORIZONTAL_PIXEL_SCALE', figsize=(12, 8), cmap='viridis', edgecolor="grey",
                                    missing_kwds=dict(color="lightgrey", ))
                    plt.title(
                        f"Best MDIS WAC resolution (m/px) at location for Sun long in [{icell * lon_step},{icell * lon_step + lon_step}] deg")
                    plt.ylabel("y, km from NP")
                    plt.xlabel("x, km from NP")
                    scatter = ax.collections[0]
                    plt.colorbar(scatter, ax=ax, extend='min')
                    plt.savefig(f"{procroot}plt/WACresNP_sollon_grp{icell}_{int(800 / pixels_per_cell)}km.png")

                    logging.info(f"Sun lon group #{icell} plotted after {time.time() - start} seconds")

                except:
                    logging.info(f"Failed on group {icell}")
    else:
        comb_ = []
        for icell in tqdm(range(int(360 / lon_step))):
            cell_ = pd.read_pickle(f"{procroot}NACresSP_sollon_grp{icell}_{int(800 / pixels_per_cell)}km.pkl")
            cell_.crs = crs_merc_lonlat
            cell_ = cell_.to_crs(crs_stereo)

            logging.debug(cell_.centroid)
            # missing_kwds = dict(color='grey', label='No Data')
            ax = cell_.plot(column='HORIZONTAL_PIXEL_SCALE', figsize=(12, 8), cmap='viridis', edgecolor="grey",
                            missing_kwds=dict(color="lightgrey", ))
            plt.title(
                f"Best MDIS NAC resolution (m/px) at location for Sun long in [{icell * lon_step},{icell * lon_step + lon_step}] deg")
            plt.ylabel("y, km from SP")
            plt.xlabel("x, km from SP")
            scatter = ax.collections[0]
            plt.colorbar(scatter, ax=ax, extend='min')
            plt.savefig(f"{procroot}plt/NACresSP_sollon_grp{icell}_{int(800 / pixels_per_cell)}km.png")

            comb_.append(cell_[['HORIZONTAL_PIXEL_SCALE']].rename({'HORIZONTAL_PIXEL_SCALE': str(icell * lon_step)},
                                                                  axis='columns'))

        comb_ = pd.concat(comb_, axis=1)
        pd.set_option('display.max_rows', None)
        pd.set_option('display.max_columns', None)

        minres_df = []
        comb_.columns = [str(x) for x in comb_.columns]
        # print(comb_.dtypes)

        # exit()
        for minres in np.arange(100, 525, 25):
            tmp_ = comb_.copy().fillna(999).values
            tmp_[tmp_ <= minres] = 1
            tmp_[~(tmp_ <= minres)] = 0
            # tmp_.where(tmp_ > minres, 0, inplace=True)
            tmp_ = pd.DataFrame(tmp_, columns=comb_.columns)
            minres_df.append(tmp_.sum(axis=1))

        minres_df = pd.concat(minres_df, axis=1)
        minres_df.columns = np.arange(100, 525, 25).astype(str)
        minres_df['geometry'] = cell_.geometry
        minres_df = gpd.GeoDataFrame(minres_df)
        minres_df.crs = crs_stereo

        # print(minres_df)
        for minres in minres_df.columns[:-1]:
            # print(minres)
            # print(minres_df[minres])
            ax = minres_df.plot(column=minres, figsize=(12, 8), cmap='viridis', edgecolor="grey",
                                missing_kwds=dict(color="lightgrey", ))
            plt.title(f"Number of covered Sun longitude bins ({lon_step} deg) at {minres} (m/px)")
            plt.ylabel("y, km from SP")
            plt.xlabel("x, km from SP")
            scatter = ax.collections[0]
            plt.colorbar(scatter, ax=ax, extend='min')
            plt.savefig(f"{procroot}plt/NACsollon_cov_SP_{minres}_{int(800 / pixels_per_cell)}km.png")
