import glob
import logging
import os

import xml.etree.ElementTree as ET

import fiona
import geopandas as gpd
import numpy as np
import pandas as pd
from tqdm import tqdm
from matplotlib import pyplot as plt
from shapely.geometry import Polygon, mapping, box
import colorcet as cc

from examples.Mercury_SP.old.config import import_index, resolution_name, lon_step, \
    rootdir, download, \
    procroot, filnam, \
    cells_to_process, min_resolution, nimg_to_select, debug, crs_merc_lonlat, crs_stereo, datadir
from examples.Mercury_SP.cell_utils import select_images
from examples.Mercury_SP.download_img import download_img
# from examples.Mercury_SP.subdivide_polygon import split_polygon
from utils.geopandas_utils import GeoSeries_to_GeoDataFrame #, to_square
# # from optim_imgsel import optim_imgsel, optim_imgsel2, optim_imgsel3
# from gridding import new_grid
from sfs.preprocessing import pds3_to_df, downsize

prioridem = "/home/sberton2/Lavoro/projects/DDAP22/proc/lengle_250mpp.tif"

if __name__ == '__main__':

    if not os.path.exists(f'{procroot}'):
        os.mkdir(f'{procroot}')
    if not os.path.exists(f'{procroot}plt'):
        os.mkdir(f'{procroot}plt')

    # only needed once, to import index
    if import_index:
        df = pds3_to_df(rootdir, filnam)
    # just read pkl
    else:
        df = pd.read_pickle(rootdir + filnam + '.pkl')

    # img_poly = ['UPPER_RIGHT_LATITUDE', 'UPPER_RIGHT_LONGITUDE', 'LOWER_RIGHT_LATITUDE',
    #    'LOWER_RIGHT_LONGITUDE', 'LOWER_LEFT_LATITUDE', 'LOWER_LEFT_LONGITUDE',
    #    'UPPER_LEFT_LATITUDE', 'UPPER_LEFT_LONGITUDE']

    # update lat_bounds w.r.t. where the blocks to recover are (else full grid takes too long...)
    df = downsize(df[:], filnam=filnam, lat_bounds=[-90,-75], column_names=
                        ['VOLUME_ID', 'PATH_NAME', 'FILE_NAME','HORIZONTAL_PIXEL_SCALE','SUB_SOLAR_LONGITUDE',
                        'EMISSION_ANGLE','INCIDENCE_ANGLE','EXPOSURE_DURATION','STANDARD_DEVIATION',
                        'SATURATED_PIXEL_COUNT', 'MISSING_PIXELS'])
    # print(df.loc[0,:])

    # read gml files (shapes of images)
    files = glob.glob(f"{procroot}gml/*.gml")[
            :]  # ["/home/sberton2/tmp/LDAP/M1195307097RE.gml"] #/home/sberton2/tmp/LDAP/M1119194225LE.GML"]
    if len(files) == 0:
        print(f"* No files to read in {procroot}gml/*.gml. Please check. Exit.")
        exit(1)

    df_list = []
    logging.info("Reading img shapes in .gml files...")
    for f in tqdm(files[:]):
        tree = ET.ElementTree(file=f)  # '/home/sberton2/tmp/test.xml') #
        coords = [t.text for t in tree.getroot().findall('.//{http://www.opengis.net/gml}coordinates')][
            0].strip().split(' ')
        coords = [x.split(',') for x in coords]
        df_ = pd.DataFrame(coords, columns=['longitude', 'latitude']).astype('float')  # gdf assumes LON in [-180,180]
        # normalize longitudes to [-180,180] (simply subtracting 180 causes mirroring over pole)
        df_['longitude'] = np.mod(df_['longitude'].values - 180.0, 360.0) - 180.0
        df_list.append(df_)

    # set-up gpd of geolocalised images and convert to stereo proj
    gpol = gpd.GeoDataFrame([Polygon(x.values) for x in df_list], columns=['geometry'])
    gpol.crs = crs_merc_lonlat
    gpol_stereo = gpol.to_crs(crs_stereo)
    print(gpol_stereo)

    # add image polygons to other info from label
    gpol_stereo = gpol_stereo.reset_index().rename({'index': 'img_id'}, axis=1)
    gpol_stereo['img_name'] = [x.split('/')[-1].split('.')[0] for x in files]
    df['img_name'] = [x.split('.')[0] for x in df['FILE_NAME'].values]
    img_sel_ = pd.merge(gpol_stereo, df, left_on='img_name', right_on='img_name')
    nimg_pre_select = len(img_sel_)

    # set selection criteria to get "good obs"
    select_criteria = (
                (img_sel_['HORIZONTAL_PIXEL_SCALE'] < min_resolution) & (img_sel_['HORIZONTAL_PIXEL_SCALE'] > 0.) &
                # (90. - img_sel_['INCIDENCE_ANGLE'] > 1.) &
                (img_sel_['EMISSION_ANGLE'] < 45.)
                & (img_sel_['EXPOSURE_DURATION'] < 200) & (img_sel_['STANDARD_DEVIATION'] < 200) & (
                            img_sel_['SATURATED_PIXEL_COUNT'] < 10)
                # & (img_sel_['EXPOSURE_DURATION'] > 2000) #& (img_sel_['STANDARD_DEVIATION'] < 200) & (img_sel_['SATURATED_PIXEL_COUNT'] < 10) # only long exp
                )

    if debug:
        # plot histo of available images to set selection criteria
        axs = img_sel_[['HORIZONTAL_PIXEL_SCALE', 'SUB_SOLAR_LONGITUDE', 'EXPOSURE_DURATION',
                        'STANDARD_DEVIATION', 'INCIDENCE_ANGLE', 'EMISSION_ANGLE']].hist(figsize=(15, 10),layout=(3, 3))
        plt.tight_layout()
        filnam = f"{procroot}img_hist.pdf"
        plt.savefig(filnam)
        logging.info(f"Histogram of selected images saved in {filnam}")

    img_sel_ = img_sel_.loc[select_criteria]

    # define cell manually
    # center = (159.45826, 97.18430)
    # size = 1.
    # cell = new_square_cell(center, size)
    # cell.crs = crs_stereo
    # cell = GeoSeries_to_GeoDataFrame(cell)
    # or from geotiff
    import xarray as xr
    ds = xr.load_dataset(prioridem)
    tile_km = [x*1.e-3 for x in ds.rio.bounds()]
    cell = gpd.GeoSeries(box(minx=tile_km[0], miny=tile_km[1],
                                 maxx=tile_km[2], maxy=tile_km[3]))
    cell = GeoSeries_to_GeoDataFrame(cell)
    cell.crs = crs_stereo
    print(cell)

    # only select images within the cell
    gdf_within = gpd.overlay(gpd.GeoDataFrame(img_sel_),cell,how='intersection')
    print(f"Total/selected images: {len(img_sel_)}, {len(gdf_within)}")

    gdf_within['sol_lon'] = (gdf_within['SUB_SOLAR_LONGITUDE'].values / lon_step).astype(int) * lon_step
    gdf_within.crs = crs_stereo

    # downselect images to those overlapping the cell (probably redundant)
    merged = gpd.sjoin(gdf_within, cell, how='left', op='intersects').rename({'index_right': 'cell'}, axis=1)
    merged = merged.dropna(axis=0).astype({'cell': 'uint'})
    print(merged)
    print(merged.columns)
    merged['img_name'] = merged['FILE_NAME'].values
    merged = merged.reset_index().rename({'index': 'img_sel_id', 'HORIZONTAL_PIXEL_SCALE': 'RESOLUTION'}, axis=1)
    # prepare groups
    merged_cell = merged.groupby('cell')
    # print(merged_cell[5])
    sel_per_tiles, pot_per_tiles = select_images(merged_cell=merged_cell, cell=cell,
                                                 crs_stereo=crs_stereo, cells_to_process=cells_to_process)

    # remove empty cells from dict before generating output selection
    sel_per_tiles = {k: v for k, v in sel_per_tiles.items() if v is not None}
    # check solar longitude + resolution coverage
    for icell, imgs in sel_per_tiles.items():
        if icell in cells_to_process:

            print(merged_cell.get_group(icell))
            print(sel_per_tiles)
            print(merged_cell.get_group(icell).columns)

            # get df with all images, with first N imgs coming from selection, the rest just for bundle-adjustment
            sel_df = merged_cell.get_group(icell).loc[merged_cell.get_group(icell).img_name.isin(
                sel_per_tiles[icell])][['FILE_NAME', 'VOLUME_ID', 'PATH_NAME', 'img_name', 'sol_lon',
                                        resolution_name,'INCIDENCE_ANGLE']]
            pot_df = merged_cell.get_group(icell).loc[merged_cell.get_group(icell).img_name.isin(
                pot_per_tiles[icell])][['FILE_NAME', 'VOLUME_ID', 'PATH_NAME', 'img_name','sol_lon',
                                        resolution_name,'INCIDENCE_ANGLE']]

            print(f"pot_df pre (cell {icell}):",len(pot_df))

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
                pot_df = pot_df.sample(n=52-nimg_to_select, weights="weights")[['FILE_NAME', 'VOLUME_ID', 'PATH_NAME',
                                                                                'img_name',
                                                                                'sol_lon', resolution_name,
                                                                                'INCIDENCE_ANGLE']] #, random_state=2)

            tot_df = np.vstack([sel_df.values, pot_df.values ])
            tot_df = pd.DataFrame(tot_df, columns=sel_df.columns).drop_duplicates().drop('img_name', axis=1)

            # download selected img files
            if download:
                tot_df['FILE_SPECIFICATION_NAME'] = tot_df['VOLUME_ID'].str.strip() + "/" + \
                                                    tot_df['PATH_NAME'].str.strip() + \
                                                    tot_df["FILE_NAME"].str.strip()

                download_img(tot_df.loc[:, 'FILE_SPECIFICATION_NAME'].str.strip().values[:nimg_to_select],
                             source_url='http://pds-imaging.jpl.nasa.gov/data/messenger/', out=datadir)
                # exit()

            # just print the actual image name (no path)
            tot_df.loc[:, 'FILE_NAME'] = tot_df.apply(lambda x: x['FILE_NAME'].split('.')[0], axis=1)
            tot_df = tot_df[['FILE_NAME', 'sol_lon', resolution_name, 'INCIDENCE_ANGLE']]
            print(tot_df)
            tot_df[:nimg_to_select].to_csv(
                    f"{rootdir}mdis_{icell}.in", header=None, index=None, sep='\t')

            # write to shapefile
            # Define a polygon feature geometry with one attribute
            schema = {
                'geometry': 'Polygon',
                'properties': {'id': 'int'}
            }
            filename = f"{rootdir}clip_{icell}.shp"
            with fiona.open(filename, 'w', 'ESRI Shapefile', schema, crs=crs_stereo) as c:
                ## If there are multiple geometries, put the "for" loop here
                c.write({
                    'geometry': mapping(cell.iloc[icell].values[0]),
                    'properties': {'id': 123},
                    'crs': crs_stereo
                })
            logging.info("## Tile polygon ESRI shapefile written to", filename)

            merged = merged_cell.get_group(icell)
            cut_ = gpd.overlay(merged, GeoSeries_to_GeoDataFrame(cell.iloc[icell]), how='intersection')
            # prepare movie
            gb_ = cut_.groupby('sol_lon')

            # plot final selection and coverage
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
