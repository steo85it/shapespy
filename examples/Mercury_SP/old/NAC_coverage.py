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

from examples.Mercury_SP.old.config import import_index, image_selection_mode, create_grid, pixels_per_cell, lon_step, \
    rootdir, \
    procroot, filnam, \
    new_sel, cells_per_row, cells_to_process, min_resolution, nimg_to_select, crs_merc_lonlat, crs_stereo
from examples.Mercury_SP.select_images import select_images
from utils.geopandas_utils import GeoSeries_to_GeoDataFrame, to_square
# from optim_imgsel import optim_imgsel, optim_imgsel2, optim_imgsel3
from utils.gridding import new_grid
from sfs.preprocessing import pds3_to_df

if __name__ == '__main__':

    # from shapely.geos import geos_version_string as shapely_geos_version
    # from pygeos import geos_capi_version_string
    # print(shapely_geos_version, geos_capi_version_string)
#    exit()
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
        # print("Columns in imported df:")
        # print(df.columns)
        # exit()

        if filnam == 'CUMINDEX_MSGRMDS_1001':
            # select interesting columns
            # reticle_cols = [x for x in df.columns if ('RETICLE' in x) & ('ITUDE' in x)] # all N/A ...
            ext_cols = ['VOLUME_ID', 'PATH_NAME', 'FILE_NAME','HORIZONTAL_PIXEL_SCALE','SUB_SOLAR_LONGITUDE',
                        'EMISSION_ANGLE','INCIDENCE_ANGLE','EXPOSURE_DURATION','STANDARD_DEVIATION',
                        'SATURATED_PIXEL_COUNT', 'MISSING_PIXELS'] #+reticle_cols
        elif filnam == 'INDEX_MESSDEM_1001':
            ext_cols = [x for x in df.columns if 'LATITUDE' in x]
            logging.debug(ext_cols)
        else:
            ext_cols = df.columns

        pd.set_option('display.max_columns', None)
        # print only interesting columns (this selection works and the pkl includes all images)
        selected_rows = (df['CENTER_LATITUDE'] <= -60)

        df = df.loc[selected_rows & (df['INSTRUMENT_ID'] == 'MDIS-NAC'),ext_cols]

        # long exp images for tile 11/12
        # print(df.loc[df['FILE_NAME'].isin(['EN1054440143M.IMG','EN1070068490M.IMG','EN1071898378M.IMG',])])
        # exit()
        # EN1054440143M   210     223.19
        # EN1070068490M   180     204.34
        # EN1071898378M   180     185.64

        # polygon of polar region (this determines the size of the whole mapped area and of the cells)
        polar_ = pd.DataFrame(np.arange(0,360,1),columns=['longitude'])
        polar_['latitude'] = -78.   # set <-75 deg because of square? Not sure but ok for nominal ~670km from SP
        polar_ = gpd.GeoDataFrame([Polygon(polar_.values)],columns=['geometry'])
        polar_.crs = crs_merc_lonlat
        polar_ = polar_.to_crs(crs_stereo)
        # get smallest square around selected polar circle (we want a square final map in stereo proj)
        polar_['geometry'] = polar_['geometry'].map(to_square)

        # read gml files (shapes of images)
        files = glob.glob(f"{procroot}gml/*.gml")[:] #["/home/sberton2/tmp/LDAP/M1195307097RE.gml"] #/home/sberton2/tmp/LDAP/M1119194225LE.GML"]
        if len(files) == 0:
            print(f"* No files to read in {procroot}gml/*.gml. Please check. Exit.")
            exit(1)

        df_list = []
        logging.info("Reading img shapes in .gml files...")
        for f in tqdm(files[:]):
            tree = ET.ElementTree(file=f)  # '/home/sberton2/tmp/test.xml') #
            coords = [t.text for t in tree.getroot().findall('.//{http://www.opengis.net/gml}coordinates')][0].strip().split(' ')
            coords = [x.split(',') for x in coords]
            df_ = pd.DataFrame(coords,columns=['longitude','latitude']).astype('float')     # gdf assumes LON in [-180,180]
            # normalize longitudes to [-180,180] (simply subtracting 180 causes mirroring over pole)
            df_['longitude'] = np.mod(df_['longitude'].values - 180.0, 360.0) - 180.0
            df_list.append(df_)

        # set-up gpd of geolocalised images and convert to stereo proj
        gpol = gpd.GeoDataFrame([Polygon(x.values) for x in df_list],columns=['geometry'])
        gpol.crs = crs_merc_lonlat
        gpol_stereo = gpol.to_crs(crs_stereo)
        # print(gpol_stereo.loc[0,:].geometry)
        # exit()

        gpol_stereo = gpol_stereo.reset_index().rename({'index':'img_id'},axis=1)
        gpol_stereo['img_name'] = [x.split('/')[-1].split('.')[0] for x in files]
        # compute intersection between images and psr
        # gpd_overlay = gpd.overlay(polar_, gpol_stereo.reset_index(), how='intersection')

        df['img_name'] = [x.split('.')[0] for x in df['FILE_NAME'].values]
        # print(df)
        img_sel_ = pd.merge(gpol_stereo,df,left_on='img_name',right_on='img_name')
        nimg_pre_select = len(img_sel_)
        # print("img sel")
        # print(img_sel_)
        # print(img_sel_.columns)
        # exit()

        select_criteria =( (img_sel_['HORIZONTAL_PIXEL_SCALE'] < min_resolution) & (img_sel_['HORIZONTAL_PIXEL_SCALE'] > 0.) &
                           (90.-img_sel_['INCIDENCE_ANGLE'] > 5.) & (img_sel_['EMISSION_ANGLE'] < 45.)
                           &(img_sel_['EXPOSURE_DURATION'] < 200) & (img_sel_['STANDARD_DEVIATION'] < 200) & (img_sel_['SATURATED_PIXEL_COUNT'] < 10)
                           # & (img_sel_['EXPOSURE_DURATION'] > 2000) #& (img_sel_['STANDARD_DEVIATION'] < 200) & (img_sel_['SATURATED_PIXEL_COUNT'] < 10) # only long exp
                           )

        # plot histogram of image characteristics

        # uncomment to plot pre-selection
        # axs = img_sel_[['HORIZONTAL_PIXEL_SCALE','SUB_SOLAR_LONGITUDE','EXPOSURE_DURATION','STANDARD_DEVIATION',
        #           'INCIDENCE_ANGLE', 'EMISSION_ANGLE','SATURATED_PIXEL_COUNT', 'MISSING_PIXELS']].hist(figsize=(15,10),layout=(3,3))

        img_sel_ = img_sel_.loc[select_criteria]
        nimg_post_select = len(img_sel_)

        print("min/max resolution of sel imgs:", img_sel_['HORIZONTAL_PIXEL_SCALE'].min(), img_sel_['HORIZONTAL_PIXEL_SCALE'].max())
        axs = img_sel_[['HORIZONTAL_PIXEL_SCALE', 'SUB_SOLAR_LONGITUDE', 'EXPOSURE_DURATION', 'STANDARD_DEVIATION',
                  'INCIDENCE_ANGLE', 'EMISSION_ANGLE', 'SATURATED_PIXEL_COUNT', 'MISSING_PIXELS']].hist(figsize=(15, 10), layout=(3, 3), bins='auto')
        # uncomment to replot post selection
        # for ax, (colname, values) in zip(axs.flat, img_sel_[['HORIZONTAL_PIXEL_SCALE','SUB_SOLAR_LONGITUDE','EXPOSURE_DURATION','STANDARD_DEVIATION',
        #           'INCIDENCE_ANGLE', 'EMISSION_ANGLE','SATURATED_PIXEL_COUNT', 'MISSING_PIXELS']].iteritems()):
        #     values.hist(ax=ax)

        plt.tight_layout()
        filnam=f"{procroot}img_hist.pdf"
        plt.savefig(filnam)
        logging.info(f"Histogram of selected images ({nimg_post_select}/{nimg_pre_select}) saved in {filnam}")
        # exit()

        # cut images to polar cap
        gdf_within = gpd.overlay(img_sel_,polar_,how='intersection') # results in map with radius ~400 km around SP
        # gdf_within = gpd.overlay(img_sel_,gpd.GeoDataFrame([s.unary_union],crs=crs_stereo,columns=['geometry']),how='intersection') # results in map with radius ~500 km around SP
        # gdf_within = img_sel_.loc[img_sel_.geometry.within(s.unary_union)] # results in map with radius ~400 km around SP
        # print(img_sel_)
        # print(polar_)
        polar_.plot()
        plt.savefig(f"{procroot}plt/tst_polar.png")
        gpd.GeoDataFrame(img_sel_).plot()
        plt.savefig(f"{procroot}plt/tst_imgsel.png")
        # exit()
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
                print("cells", cell.reset_index())
                cell_plt = cell.copy()
                cell_plt.reset_index().plot(column='index', cmap='viridis', edgecolor="grey")
                cell_plt['coords'] = cell_plt['geometry'].apply(lambda x: x.representative_point().coords[:])
                cell_plt['coords'] = [coords[0] for coords in cell_plt['coords']]
                for idx, row in cell_plt.reset_index().iterrows():
                    plt.annotate(row['index'], xy=row['coords'],
                     horizontalalignment='center')
                plt.xlabel("x distance from SP, km")
                plt.ylabel("y distance from SP, km")

                plt.savefig(f"{procroot}plt/grid_{cells_per_row*cells_per_row}.png")
                plt.savefig(f"{procroot}plt/grid_{cells_per_row*cells_per_row}.pdf")

            #
            # # # check in which cell a point is
            # tst = gpd.GeoDataFrame(geometry=gpd.points_from_xy([140,152.8,142,124],[-82.5,-83.6,-85.6,-84]),crs=crs_merc_lonlat)
            # print(tst.to_crs(crs_stereo))
            # print(tst.to_crs(crs_stereo).geometry.values)
            # merged = gpd.sjoin(tst.to_crs(crs_stereo), cell, how='right', op='within')
            # print(merged)
            # print(merged.dropna().values[0])
            # print(merged.dropna().to_crs(crs_merc_lonlat).geometry.values[0])
            # # cell "21/42"
            # x0163682.0
            # y0-193969.0
            # dx106668.085
            # dy106668.085
            # exit()

            if new_sel:
                # fill images in grid
                # merged = gpd.sjoin(gdf_within, cell, how='left', op='intersects').rename({'index_right': 'cell'}, axis=1)
                merged = gpd.sjoin(gdf_within, cell, how='left', op='intersects').rename({'index_right': 'cell'}, axis=1)
                # prepare groups
                merged_cell = merged.groupby('cell')
                sel_per_tiles, pot_per_tiles = select_images(merged_cell=merged_cell, cell=cell)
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
                        sel_per_tiles[icell])][['img_name','sol_lon','HORIZONTAL_PIXEL_SCALE']]
                    pot_df = merged_cell.get_group(icell).loc[merged_cell.get_group(icell).img_name.isin(
                        pot_per_tiles[icell])][['img_name','sol_lon','HORIZONTAL_PIXEL_SCALE']]
                    print("pot_df pre",len(pot_df))

                    # remove sel_df IMG from pot_df
                    img_already_sel = pd.merge(pot_df, sel_df, how='inner', on=['img_name'])['img_name']
                    pot_df = pot_df[~pot_df['img_name'].isin(img_already_sel)]
                    print("pot_df post",len(pot_df))

                    if len(pot_df) > 52:
                        # sample 52 - nimg_to_select images for bundle-adjustment (52 is given by a..z+A..Z .cub filenames)
                        # get uniform sampling among Sun lon_groups
                        count_df = pot_df.reset_index().groupby(["sol_lon"])["index"].count().reset_index(name="count")
                        pot_df = pot_df.merge(count_df, how='inner', on='sol_lon')
                        pot_df['weights'] = (1. / len(count_df)) / pot_df['count'].values
                        pot_df = pot_df.sample(n=52-nimg_to_select, weights="weights")[['img_name','sol_lon','HORIZONTAL_PIXEL_SCALE']] #, random_state=2)

                    tot_df = np.vstack([sel_df.values,pot_df.values ])
                    tot_df = pd.DataFrame(tot_df,columns=sel_df.columns).drop_duplicates()

                    # merged_cell.get_group(icell).loc[merged_cell.get_group(icell).img_name.isin(
                    #     sel_per_tiles[icell])][['img_name','sol_lon','HORIZONTAL_PIXEL_SCALE']]
                    tot_df.to_csv(
                            f"{rootdir}mdis_{icell}.in",header=None,index=None,sep='\t')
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
                    logging.info(f"## Tile polygon ESRI shapefile written to {filename}")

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
                        for idg, gr in enumerate(np.arange(0,360,lon_step)): #gb_.groups):
                            # print(gr)
                            # print(gb_.get_group(gr))
                            # print(imgs)
                            # sel_ = gb_.get_group(gr).loc[gb_.get_group(gr)['img_name'].isin(imgs)]
                            fig, ax = plt.subplots()
                            GeoSeries_to_GeoDataFrame(cell.iloc[icell]).plot(ax=ax, facecolor='white', edgecolor="grey")
                            try:
                                gb_.get_group(gr).plot(column='HORIZONTAL_PIXEL_SCALE', cmap='viridis', alpha=0.2, edgecolor="grey", ax=ax) # facecolor='grey')
                            except:
                                logging.debug("nothing here1")
                            try:
                                gb_.get_group(gr).loc[gb_.get_group(gr)['img_name'].isin(imgs)].plot(column='HORIZONTAL_PIXEL_SCALE', cmap='viridis', ax=ax)
                                plt.title(f"Cell coverage at Sun longitude {gr} deg "
                                          f"({len(gb_.get_group(gr).loc[gb_.get_group(gr)['img_name'].isin(imgs)])}/{len(gb_.get_group(gr))} selected)")
                            except:
                                try:
                                    plt.title(f"Cell coverage at Sun longitude {gr} deg (0/{len(gb_.get_group(gr))} selected)")
                                except:
                                    plt.title(f"Cell coverage at Sun longitude {gr} deg (0/0 selected)")
                                logging.debug("nothing here")
                            scatter = ax.collections[-1]
                            plt.colorbar(scatter, ax=ax, extend='min') #, vmin=150, vmax=350)
                            plt.ylabel("y, km from SP")
                            plt.xlabel("x, km from SP")
                            plt.savefig(f"{rootdir}cov_{icell}_{idg}.png")

                    else: # plot all selected images on a single tile to evaluate coverage
                        fig, ax = plt.subplots()
                        if len(imgs) > nimg_to_select:
                            print("### Too many sel_imgs:",len(imgs),". Probably some issue!!!")
                        cut_.loc[cut_['img_name'].isin(imgs)].plot(column='sol_lon', cmap='twilight', alpha=0.4,
                                                                   edgecolor="grey", ax=ax) #, vmin=0, vmax=350)
                        scatter = ax.collections[-1]
                        plt.colorbar(scatter, ax=ax, extend='min')
                        plt.title(f"Cell coverage with {len(imgs)} images.")
                        plt.ylabel("y, km from SP")
                        plt.xlabel("x, km from SP")
                        plt.savefig(f"{rootdir}covtot_{icell}.png")
                        plt.savefig(f"{rootdir}covtot_{icell}.pdf")
                        # exit()

        else:
            # prepare a grid to the desired resolution
            grid_cells = new_grid(n_cells_per_side=pixels_per_cell, bounds = gdf_within.total_bounds)
            cell = gpd.GeoDataFrame(grid_cells, columns=['geometry'],
                                          crs=crs_stereo)

            # prepare groups
            gb = gdf_within.groupby('sol_lon')
            for icell, solon in tqdm(enumerate(gb.groups)):

                gdf_ = gb.get_group(solon)[['HORIZONTAL_PIXEL_SCALE','geometry']]
                logging.info(f"Processing {icell} group with {len(gdf_)} elements...")

                # merge the 2 gdf
                merged = gpd.sjoin(gdf_, cell, how='left', op='intersects')
                # print(merged)

                start = time.time()

                try:# Compute stats per grid cell -- aggregate to grid cells with dissolve
                    dissolve = merged.dissolve(by="index_right", aggfunc="min") # if it gives issues (found non-noded intersection between) check pygeos installation

                    # put this into a copy of cell
                    cell_ = cell.copy()
                    cell_.loc[dissolve.index, 'HORIZONTAL_PIXEL_SCALE'] = dissolve['HORIZONTAL_PIXEL_SCALE'].values
                    del dissolve

                    # get lon lat of centroids of cells
                    tmp_ = cell_.to_crs(crs_merc_lonlat)[['HORIZONTAL_PIXEL_SCALE','geometry']]
                    def getXY(pt):
                        return (np.round(pt.x,3), np.round(pt.y,3))
                    centroidseries = tmp_['geometry'].centroid
                    centroidlist = map(getXY, centroidseries)
                    tmp_['centroid'] = list(centroidlist)
                    tmp_.to_pickle(f"{procroot}NACresSP_sollon_grp{icell}_{int(800 / pixels_per_cell)}km.pkl")

                    ax = cell_.plot(column='HORIZONTAL_PIXEL_SCALE', figsize=(12, 8), cmap='viridis', edgecolor="grey",
                                    missing_kwds=dict(color="lightgrey", ))
                    plt.title(
                        f"Best MDIS NAC resolution (m/px) at location for Sun long in [{icell * lon_step},{icell * lon_step + lon_step}] deg")
                    plt.ylabel("y, km from SP")
                    plt.xlabel("x, km from SP")
                    scatter = ax.collections[0]
                    plt.colorbar(scatter, ax=ax, extend='min')
                    plt.savefig(f"{procroot}plt/NACresSP_sollon_grp{icell}_{int(800 / pixels_per_cell)}km.png")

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
            ax = cell_.plot(column='HORIZONTAL_PIXEL_SCALE', figsize=(12, 8), cmap='viridis', edgecolor="grey",missing_kwds = dict(color = "lightgrey",))
            plt.title(f"Best MDIS NAC resolution (m/px) at location for Sun long in [{icell * lon_step},{icell * lon_step + lon_step}] deg")
            plt.ylabel("y, km from SP")
            plt.xlabel("x, km from SP")
            scatter = ax.collections[0]
            plt.colorbar(scatter, ax=ax, extend='min')
            plt.savefig(f"{procroot}plt/NACresSP_sollon_grp{icell}_{int(800 / pixels_per_cell)}km.png")

            comb_.append(cell_[['HORIZONTAL_PIXEL_SCALE']].rename({'HORIZONTAL_PIXEL_SCALE':str(icell * lon_step)}, axis='columns'))

        comb_ = pd.concat(comb_,axis=1)
        pd.set_option('display.max_rows', None)
        pd.set_option('display.max_columns', None)

        minres_df = []
        comb_.columns = [str(x) for x in comb_.columns]
        # print(comb_.dtypes)

        # exit()
        for minres in np.arange(100,525,25):
            tmp_ = comb_.copy().fillna(999).values
            tmp_[tmp_ <= minres] = 1
            tmp_[~(tmp_ <= minres)] = 0
            # tmp_.where(tmp_ > minres, 0, inplace=True)
            tmp_ = pd.DataFrame(tmp_,columns=comb_.columns)
            minres_df.append(tmp_.sum(axis=1))

        minres_df = pd.concat(minres_df,axis=1)
        minres_df.columns = np.arange(100,525,25).astype(str)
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
