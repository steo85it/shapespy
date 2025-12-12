import logging
import os
import sys

import fiona
import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from shapely.geometry import Polygon, mapping
import colorcet as cc

from examples.Lunar_SP.config import import_index, resolution_name, lon_step, \
    rootdir, download, \
    procroot, pds_index_name, datadir, \
    cells_per_row, \
    min_resolution, nimg_to_select, square_grid, debug, size_of_cells, \
    crs_moon_lonlat, crs_stereo, crs_stereo_meters
    # cells_to_process
from examples.Lunar_SP.cell_utils import select_images
from examples.Lunar_SP.download_img import download_img
from examples.Lunar_SP.subdivide_polygon import split_polygon
from utils.geopandas_utils import GeoSeries_to_GeoDataFrame #, to_square
# from optim_imgsel import optim_imgsel, optim_imgsel2, optim_imgsel3
from utils.gridding import new_grid
from sfs.preprocessing import pds3_to_df, downsize

# define projection

if __name__ == '__main__':

    cells_to_process = sys.argv[1:]
    cells_to_process = [int(c) for c in cells_to_process]

    print(cells_to_process)
        
    if not os.path.exists(f'{procroot}'):
        os.mkdir(f'{procroot}')
    if not os.path.exists(f'{procroot}plt'):
        os.mkdir(f'{procroot}plt')

    # only needed once, to import index
    if import_index:
        df = pds3_to_df(rootdir, pds_index_name)
    # just read pkl
    else:
        df = pd.read_pickle(rootdir + pds_index_name + '.pkl')

    img_poly = ['UPPER_RIGHT_LATITUDE', 'UPPER_RIGHT_LONGITUDE', 'LOWER_RIGHT_LATITUDE',
       'LOWER_RIGHT_LONGITUDE', 'LOWER_LEFT_LATITUDE', 'LOWER_LEFT_LONGITUDE',
       'UPPER_LEFT_LATITUDE', 'UPPER_LEFT_LONGITUDE']

    # update lat_bounds w.r.t. where the blocks to recover are (else full grid takes too long...)
    df = downsize(df[:], filnam=pds_index_name, lat_bounds=[-80, -60], column_names=['VOLUME_ID', 'FILE_SPECIFICATION_NAME',
                                                                         'START_TIME',
                                                          'SUB_SOLAR_LONGITUDE', 'RESOLUTION', 'EMISSION_ANGLE',
                                                          'DATA_QUALITY_ID','SLEW_ANGLE', 'ORIGINAL_PRODUCT_ID',
                                                          'INCIDENCE_ANGLE', 'NAC_LINE_EXPOSURE_DURATION'] + img_poly)
    # print(df.loc[0,:])

    # normalize to lon=[-180,180]
    df[['UPPER_RIGHT_LONGITUDE','LOWER_LEFT_LONGITUDE','LOWER_RIGHT_LONGITUDE','UPPER_LEFT_LONGITUDE']] = \
        df[['UPPER_RIGHT_LONGITUDE','LOWER_LEFT_LONGITUDE','LOWER_RIGHT_LONGITUDE','UPPER_LEFT_LONGITUDE']].apply(
        lambda x: np.mod(x - 180.0, 360.0) - 180.0)
    # transform to (lon, lat) tuple demanded by shapely
    df['UR'] = df[['UPPER_RIGHT_LONGITUDE', 'UPPER_RIGHT_LATITUDE']].astype('float').apply(tuple, axis=1)
    df['LR'] = df[['LOWER_RIGHT_LONGITUDE', 'LOWER_RIGHT_LATITUDE']].astype('float').apply(tuple, axis=1)
    df['LL'] = df[['LOWER_LEFT_LONGITUDE', 'LOWER_LEFT_LATITUDE']].astype('float').apply(tuple, axis=1)
    df['UL'] = df[['UPPER_LEFT_LONGITUDE', 'UPPER_LEFT_LATITUDE']].astype('float').apply(tuple, axis=1)
    # generate geodf of polygons in lonlat and convert to stereo
    gpol = gpd.GeoDataFrame(df.loc[:,['LL','LR','UR','UL']].apply(lambda x: Polygon(x), axis=1),columns=['geometry'])
    gpol.crs = crs_moon_lonlat
    gpol_stereo = gpol.to_crs(crs_stereo)
    print(gpol_stereo)

    if not square_grid:
        # if box is available
        # strip_box = [(-1485.27, 721.91), (150.37, 55.81), (168.88, 118.72), (-1422.36, 773.71)]
        # strip_poly = Polygon(strip_box)
        # strip_box = gpd.GeoDataFrame([strip_poly],columns=['geometry'])
        # strip_box.crs = crs_stereo
        # elif gdf is available
        strip_poly = gpd.read_file("aux/shp/resol_gpd_poly.shp")
        strip_box = gpd.GeoDataFrame(geometry=strip_poly.geometry)
        strip_box.crs = crs_stereo
        print(strip_box)

        # reduce strip to minimum latitude
        minlat_ = pd.DataFrame(np.arange(0, 360, 1), columns=['longitude'])
        minlat_['latitude'] = -60
        minlat_ = gpd.GeoDataFrame([Polygon(minlat_.values)], columns=['geometry'])
        minlat_.crs = crs_moon_lonlat
        minlat_ = minlat_.to_crs(crs_stereo)
        strip_box = gpd.overlay(strip_box,minlat_,how='intersection')

    if debug: # generate shp file of track for analysis in QGIS
        print(strip_box)
        schema = {
            'geometry': 'Polygon',
            'properties': {'id': 'int'}
        }
        filename = f"{rootdir}hls_track.shp"
        # print(cell.iloc[icell].values[0])
        with fiona.open(filename, 'w', 'ESRI Shapefile', schema, crs=crs_stereo) as c:
            ## If there are multiple geometries, put the "for" loop here
            c.write({
                'geometry': mapping(strip_box.iloc[0].values[0]),
                'properties': {'id': 123},
                'crs': crs_stereo
            })
        print("- Lunar_SP track saved to shp")

    # fig, ax = plt.subplots()
    # strip_box.plot(ax=ax)
    # plt.show()

    img_sel_ = pd.merge(df, gpol_stereo, left_index=True, right_index=True)

    # print(img_sel_[['SUB_SOLAR_LONGITUDE', 'RESOLUTION', 'INCIDENCE_ANGLE', 'NAC_LINE_EXPOSURE_DURATION']].max())
    # print(img_sel_[['SUB_SOLAR_LONGITUDE', 'RESOLUTION', 'INCIDENCE_ANGLE', 'NAC_LINE_EXPOSURE_DURATION']].min())
    select_criteria =( (img_sel_['RESOLUTION'] < min_resolution)&(img_sel_['RESOLUTION'] > 0.) &(90.-img_sel_['INCIDENCE_ANGLE'] > 2.)
                       &(img_sel_['NAC_LINE_EXPOSURE_DURATION']<5e-3)  )

    if debug:
        # plot histo of available images
        axs = img_sel_[['RESOLUTION','SUB_SOLAR_LONGITUDE','DATA_QUALITY_ID','SLEW_ANGLE',
                            'FILE_SPECIFICATION_NAME', 'NAC_LINE_EXPOSURE_DURATION',
                        'INCIDENCE_ANGLE', 'EMISSION_ANGLE']].hist(figsize=(15,10),layout=(3,3))

        plt.tight_layout()
        filnam = f"{procroot}img_hist.pdf"
        plt.savefig(filnam)
        logging.info(f"Histogram of selected images saved in {filnam}")

    img_sel_ = img_sel_.loc[select_criteria]

    # cut images to polar cap
    # print(gpd.GeoDataFrame(img_sel_))
    gdf_within = gpd.overlay(gpd.GeoDataFrame(img_sel_),strip_box,how='intersection')

    if debug:
        strip_box.plot()
        plt.savefig(f"{rootdir}tst_polar.png")
        # gpd.GeoDataFrame(img_sel_).plot()
        gdf_within.plot()
        plt.savefig(f"{rootdir}tst_imgsel.png")

    # select images
    print(f"Total/selected images: {len(img_sel_)}, {len(gdf_within)}")

    gdf_within['sol_lon'] = (gdf_within['SUB_SOLAR_LONGITUDE'].values / lon_step).astype(int) * lon_step
    gdf_within.crs = crs_stereo

    if square_grid:
        # get grid (n_cells --> (n_cells,n_cells))
        grid_cells = new_grid(n_cells=cells_per_row, bounds=gdf_within.total_bounds)
        cell = gpd.GeoDataFrame(grid_cells, columns=['geometry'],
                                crs=crs_stereo)
    else:
        print("- Splitting region into cells")
        squares = split_polygon(strip_box.geometry.values[0], shape='square', thresh=1., side_length=size_of_cells)
        cell = gpd.GeoDataFrame(squares, columns=['geometry'],
                                crs=crs_stereo)

    # plot annotated cells over region
    if debug:
        fig, ax1 = plt.subplots(figsize=(50,50))
        plt.rc('font', size=5)

        cell_plt = cell.copy()
        cell_plt.reset_index().plot(column='index', cmap='viridis', edgecolor="grey",ax=ax1)
        cell_plt['coords'] = cell_plt['geometry'].apply(lambda x: x.representative_point().coords[:])
        cell_plt['coords'] = [coords[0] for coords in cell_plt['coords']]
        for idx, row in cell_plt.reset_index().iterrows():
            plt.annotate( xy=row['coords'], # s=row['index'],
             horizontalalignment='center',text=f"{idx}")
        plt.xlabel("x distance from NP, km")
        plt.ylabel("y distance from NP, km")

        for idx,polcir in enumerate([-60., -70., -80.]):
            polar_ = pd.DataFrame(np.arange(0, 360, 1), columns=['longitude'])
            polar_['latitude'] = polcir
            polar_ = gpd.GeoDataFrame([Polygon(polar_.values)], columns=['geometry'])
            polar_.crs = crs_moon_lonlat
            polar_ = polar_.to_crs(crs_stereo)
            polar_.plot(ax=ax1,color=['red','blue','green'][idx],alpha=0.5)

            # generate shp file for analysis in QGIS
            schema = {
                'geometry': 'Polygon',
                'properties': {'id': 'int'}
            }
            filename = f"{rootdir}polar_{polcir}.shp"
            print(polar_)
            with fiona.open(filename, 'w', 'ESRI Shapefile', schema, crs=crs_stereo) as c:
                ## If there are multiple geometries, put the "for" loop here
                c.write({
                    'geometry': mapping(polar_.iloc[0].values[0]),
                    'properties': {'id': 123},
                    'crs': crs_stereo
                })
            print(f"- Polar circle {polcir} saved to shp")
        # exit()

        # also plot psrs
        psr_shp = "/home/sberton2/Lavoro/code/geotools/examples/Lunar_SP/aux/shp/LOLA_PSR_75S_120M_82S_060M_5KM2_FINAL.shp"
        import geopandas as gpd
        psr_gdf = gpd.read_file(psr_shp)
        psr_gdf.crs = crs_stereo_meters
        # psr_gdf.geometry /= 1e3
        psr_gdf.to_crs(crs_stereo, inplace=True)
        print(psr_gdf)
        # exit()

        print(strip_box)
        print(gdf_within)
        # exit()
        # plt.show()
        # plt.clf()

        strip_box.plot(ax=ax1, alpha=0.5)
        # gdf_within.plot(ax=ax1, alpha=0.1, color='cyan')
        psr_gdf.plot(ax=ax1, alpha=0.5, color='black')
        plt.savefig(f"{rootdir}ring_tiles_tracks.png") # plot grid with latitude rings
        plt.savefig(f"{rootdir}ring_tiles_tracks.pdf") # plot grid with latitude rings
        plt.show()
        # exit()

    if True:
        # fill images in grid
        merged = gpd.sjoin(gdf_within, cell, how='left', op='intersects').rename({'index_right': 'cell'}, axis=1)
        merged = merged.dropna(axis=0).astype({'cell': 'uint'})
        merged['img_name'] = merged['ORIGINAL_PRODUCT_ID'].values
        merged = merged.reset_index().rename({'index':'img_id'},axis=1)
        # prepare groups
        merged_cell = merged.groupby('cell')
        # print(merged_cell[5])
        sel_per_tiles, pot_per_tiles = select_images(merged_cell=merged_cell, cell=cell, crs_stereo=crs_stereo,
                                                     cells_to_process=cells_to_process)
        print(sel_per_tiles)
        print(pot_per_tiles)
    else:
        with open(f'{procroot}imgsel.pkl', 'rb') as f:
            merged_cell, sel_per_tiles = pickle.load(f)

    # remove empty cells from dict before generating output selection
    sel_per_tiles = {k: v for k, v in sel_per_tiles.items() if v is not None}
    # check solar longitude + resolution coverage
    for icell, imgs in sel_per_tiles.items():
        if icell in cells_to_process:
            # print(merged_cell.get_group(icell).loc[merged_cell.get_group(icell).img_name.isin(sel_per_tiles[icell])]
            # [['img_name','sol_lon']])
            # exit()
            #
            # dumpimg = pd.DataFrame(sel_per_tiles[icell],columns=['imgs'])
            # dumpimg['npix'] = 0.

            # get df with all images, with first N imgs coming from selection, the rest just for bundle-adjustment
            sel_df = merged_cell.get_group(icell).loc[merged_cell.get_group(icell).img_name.isin(
                sel_per_tiles[icell])][['FILE_SPECIFICATION_NAME', 'img_name','sol_lon',
                                        resolution_name,'INCIDENCE_ANGLE']]
            pot_df = merged_cell.get_group(icell).loc[merged_cell.get_group(icell).img_name.isin(
                pot_per_tiles[icell])][['FILE_SPECIFICATION_NAME', 'img_name','sol_lon',
                                        resolution_name,'INCIDENCE_ANGLE']]

            print(f"pot_df pre (cell {icell}):",len(pot_df))

            # remove sel_df IMG from pot_df
            img_already_sel = pd.merge(pot_df, sel_df, how='inner', on=['img_name'])['img_name']
            pot_df = pot_df[~pot_df['img_name'].isin(img_already_sel)]
            print("pot_df post:",len(pot_df))

            cos_sol_lon = np.cos(np.deg2rad(sel_df[['sol_lon']].values))
            print("mean/std of cos(lon) of selection =", np.mean(cos_sol_lon), np.std(cos_sol_lon))

            if len(pot_df) > 52:
                # sample 52 - nimg_to_select images for bundle-adjustment (52 is given by a..z+A..Z .cub filenames)
                # get uniform sampling among Sun lon_groups
                count_df = pot_df.reset_index().groupby(["sol_lon"])["index"].count().reset_index(name="count")
                pot_df = pot_df.merge(count_df, how='inner', on='sol_lon')
                pot_df['weights'] = (1. / len(count_df)) / pot_df['count'].values
                pot_df = pot_df.sample(n=52-nimg_to_select, weights="weights")[['FILE_SPECIFICATION_NAME','img_name',
                                                                                'sol_lon', resolution_name,
                                                                                'INCIDENCE_ANGLE']] #, random_state=2)

            tot_df = np.vstack([sel_df.values,pot_df.values ])
            tot_df = pd.DataFrame(tot_df,columns=sel_df.columns).drop_duplicates().drop('img_name', axis=1)

            # download selected img files
            if download:
                download_img(tot_df.loc[:,'FILE_SPECIFICATION_NAME'].str.strip().values[:nimg_to_select],
                             source_url='http://pds.lroc.asu.edu/data/', out=datadir)
                # exit()

            # just print the actual image name (no path)
            tot_df.loc[:,'FILE_SPECIFICATION_NAME'] = tot_df.apply(lambda x: x['FILE_SPECIFICATION_NAME']
                                                                   .split('/')[-1].split('.')[0], axis=1)
            print(tot_df)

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
                    plt.ylabel("y, km from NP")
                    plt.xlabel("x, km from NP")
                    plt.savefig(f"{rootdir}cov_{icell}_{idg}.png")

            elif True: #debug: # plot all selected images on a single tile to evaluate coverage
                fig, ax = plt.subplots()
                if len(imgs) > nimg_to_select:
                    print("### Too many sel_imgs:",len(imgs),". Probably some issue!!!")
                selimg = cut_.loc[cut_['img_name'].isin(imgs)]

                if debug:
                    # write to shapefile
                    # Define a polygon feature geometry with one attribute
                    schema = {
                        'geometry': 'Polygon',
                        'properties': {'id': 'int'}
                    }
                    filename = f"{rootdir}cov_{icell}.shp"
                    # print(cell.iloc[icell].values[0])
                    with fiona.open(filename, 'w', 'ESRI Shapefile', schema, crs=crs_stereo) as c:
                        ## If there are multiple geometries, put the "for" loop here
                        for img in selimg:
                            print(img)
                            c.write({
                                'geometry': mapping(img.values[0]),
                                'properties': {'id': 123},
                                'crs': crs_stereo
                            })
                    logging.info("## Tile polygon ESRI shapefile written to", filename)
                    exit()

                selimg.plot(column='sol_lon', cmap=cc.cm.colorwheel, alpha=0.2,
                                                           edgecolor="grey", ax=ax, vmin=0, vmax=359)
                scatter = ax.collections[-1]
                plt.colorbar(scatter, ax=ax, extend='min')  # , vmin=150, vmax=350)
                plt.title(f"Cell coverage with {len(imgs)} images.")
                plt.ylabel("y, km from NP")
                plt.xlabel("x, km from NP")
                plt.savefig(f"{rootdir}covtot_{icell}.png")
                # exit()

    # else:
    #     # prepare a grid to the desired resolution
    #     grid_cells = new_grid(n_cells=pixels_per_cell, bounds = gdf_within.total_bounds)
    #     cell = gpd.GeoDataFrame(grid_cells, columns=['geometry'],
    #                                   crs=crs_stereo)
    #
    #     # prepare groups
    #     gb = gdf_within.groupby('sol_lon')
    #     for icell, solon in tqdm(enumerate(gb.groups)):
    #
    #         gdf_ = gb.get_group(solon)[['HORIZONTAL_PIXEL_SCALE','geometry']]
    #         logging.info(f"Processing {icell} group with {len(gdf_)} elements...")
    #
    #         # merge the 2 gdf
    #         merged = gpd.sjoin(gdf_, cell, how='left', op='intersects')
    #         # print(merged)
    #
    #         start = time.time()
    #
    #         try:# Compute stats per grid cell -- aggregate to grid cells with dissolve
    #             dissolve = merged.dissolve(by="index_right", aggfunc="min") # if it gives issues (found non-noded intersection between) check pygeos installation
    #
    #             # put this into a copy of cell
    #             cell_ = cell.copy()
    #             cell_.loc[dissolve.index, 'HORIZONTAL_PIXEL_SCALE'] = dissolve['HORIZONTAL_PIXEL_SCALE'].values
    #             del dissolve
    #
    #             # get lon lat of centroids of cells
    #             tmp_ = cell_.to_crs(crs_moon_lonlat)[['HORIZONTAL_PIXEL_SCALE', 'geometry']]
    #             def getXY(pt):
    #                 return (np.round(pt.x,3), np.round(pt.y,3))
    #             centroidseries = tmp_['geometry'].centroid
    #             centroidlist = map(getXY, centroidseries)
    #             tmp_['centroid'] = list(centroidlist)
    #             tmp_.to_pickle(f"{procroot}NACresSP_sollon_grp{icell}_{int(800 / pixels_per_cell)}km.pkl")
    #
    #             ax = cell_.plot(column='HORIZONTAL_PIXEL_SCALE', figsize=(12, 8), cmap='viridis', edgecolor="grey",
    #                             missing_kwds=dict(color="lightgrey", ))
    #             plt.title(
    #                 f"Best MDIS WAC resolution (m/px) at location for Sun long in [{icell * lon_step},{icell * lon_step + lon_step}] deg")
    #             plt.ylabel("y, km from NP")
    #             plt.xlabel("x, km from NP")
    #             scatter = ax.collections[0]
    #             plt.colorbar(scatter, ax=ax, extend='min')
    #             plt.savefig(f"{procroot}plt/WACresNP_sollon_grp{icell}_{int(800 / pixels_per_cell)}km.png")
    #
    #             logging.info(f"Sun lon group #{icell} plotted after {time.time() - start} seconds")
    #
    #         except:
    #             logging.info(f"Failed on group {icell}")
