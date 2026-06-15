import sys

import numpy as np
import pandas as pd
import pyproj
from shapely.geometry import Point, Polygon
from tqdm import tqdm

from old_tools.gml2tiles import get_ring

root = '/home/sberton2/tmp/RING/'

# selected_tile = 10

# TODO set get_tile_in_image to True when updating grid_step
def process(selected_tile, get_tile_in_image = True, plot_intersection = False):

    # sub-grid step
    grid_step = 0.1  # degrees
    tile_size = 2

    filnam_out = root + 'tmp/tile_in_image_' + str(selected_tile) + '.pkl'

    if get_tile_in_image:
        # read df containing polygon coordinates for all images roughly touching the chosen tile (2x2)
        filnam_in = root+'tmp/df_poly_intile_'+str(selected_tile)+'.pkl'
        poly_df = pd.read_pickle(filnam_in) # img_id, lon, lat
        print("# Polygons for tile", selected_tile,"read from",filnam_in)

        # define projection
        crs = '+proj=stere +lat_0=90 +lon_0=0 +lat_ts=90 +k=1 +x_0=0 +y_0=0 +units=km +a=2440 +b=2440 +no_defs'  # km, else for meters a*1000, b*1000
        p = pyproj.Proj(crs)

        # project poly to NP stereographic
        poly_df['x'], poly_df['y'] = p(poly_df.lon.values, poly_df.lat.values, inverse=False)

        # set points in tile (center of sub-tile) - in time, lon_dem should be given as input
        lat_bounds, lon_tiles_dict = get_ring()
        min_lon_tile, max_lon_tile = lon_tiles_dict[int(poly_df.index.name.split(':')[-1])]

        # setup sub-grid within tile
        lon_dem = np.arange(min_lon_tile, max_lon_tile, grid_step) + grid_step / 2.
        lat_dem = np.arange(lat_bounds[0], lat_bounds[1], grid_step) + grid_step / 2.
        lon_dem, lat_dem = np.meshgrid(lon_dem, lat_dem)
        # project pixels
        xi_dem, yi_dem = p(lon_dem, lat_dem, inverse=False)
        # generate Points at center of tile grid
        point_list = [Point(x, y) for x, y in zip(xi_dem.ravel(), yi_dem.ravel())]

        # group df by image and check, for each image, which points in tile are covered
        grouped = poly_df.groupby('img') # .loc[df.img.isin([0,2])].groupby('img')

        within_image_list = []
        for img_idx, coords in tqdm(grouped):

            # convert list of coordinates (image border in NP stereo) to polygon
            poly2 = Polygon(coords.loc[:,['x','y']].values) #[p.x, p.y] for p in df0])
            # print(poly2)

            # check if points are contained in image/polygon
            point_list_within = []
            for point in point_list:
                point_list_within.append((point, point.within(poly2)))

            within_image_list.append([in_image for point,in_image in point_list_within])

            if plot_intersection:

                # generate ring section (nice to plot)
                lon_dem = np.arange(90, 180., grid_step) + grid_step / 2.
                lat_dem = np.arange(82, 84, grid_step) + grid_step / 2.
                lon_dem, lat_dem = np.meshgrid(lon_dem, lat_dem)
                # project
                xi_dem, yi_dem = p(lon_dem, lat_dem, inverse=False)
                # generate points at center of tile grid
                point_list_arc = [Point(x, y) for x, y in zip(xi_dem.ravel(), yi_dem.ravel())]

                import matplotlib.pyplot as plt
                plt.clf()
                # plot arc of ring
                xs = [point.x for point in point_list_arc]
                ys = [point.y for point in point_list_arc]
                # print(within)
                plt.scatter(xs, ys, c='k')

                # plot polygon exterior
                x,y = poly2.exterior.xy
                plt.plot(x,y)

                # plot points (in red those covered by image)
                xs = [point.x for point,dump in point_list_within]
                ys = [point.y for point,dump in point_list_within]
                within = ['r' if color else 'g' for dump, color in point_list_within ]
                # print(within)
                plt.scatter(xs, ys, c=within)

                plt.savefig(root+'tmp/poly_'+str(img_idx)+'.png')

        # store which pixels are included in each image to dataframe
        tile_in_image = pd.DataFrame(dict(list(enumerate(within_image_list))))

        # assign image filename to columns
        tile_in_image.columns = poly_df.img.unique()
        # remove images not covering any pixel in tile (columns with all False)
        tile_in_image = tile_in_image.loc[:, (tile_in_image != 0).any(axis=0)]
        # add x, y, lon, lat of pixels to df
        for a,b in zip(['x','y','lon','lat'],[xi_dem,yi_dem,lon_dem,lat_dem]):
            tile_in_image[a] = b.ravel()

        # save to file
        tile_in_image.to_pickle(filnam_out)
        print("# Pixels for image for tile", selected_tile,"saved to",filnam_out)
    else:
        tile_in_image=pd.read_pickle(filnam_out)
        print("# Pixels for image for tile", selected_tile,"read from",filnam_out)



if __name__ == '__main__':

    if len(sys.argv) > 1:
        selected_tile = sys.argv[1]
    else:
        print('### usage: python3 img4pixels.py file ')
        exit()

    process(selected_tile)

    exit()

# # read image infos from pkl produced by import_cumindex.py
# image_info_df = pd.read_pickle(root+'CUMINDEX_MSGRMDS_1001.pkl')
# # select only images covering pixels in tile
# useful_img = [x+'.IMG' for x in tile_in_image.columns.values]
# image_info_df = image_info_df.loc[image_info_df['FILE_NAME'].isin(useful_img)]
#
# # extract useful columns
# # print(image_info_df.columns)
# useful_columns = ['FILE_NAME','HORIZONTAL_PIXEL_SCALE','INCIDENCE_ANGLE','SUB_SOLAR_LATITUDE','SUB_SOLAR_LONGITUDE','EMISSION_ANGLE']
#
# print(tile_in_image)
# pd.set_option('display.max_columns', None)
#
# image_info_df = image_info_df.loc[:,useful_columns]
# image_info_df['FILE_NAME'] = [x[:-4] for x in image_info_df['FILE_NAME'].values]
# print(image_info_df)
# pd.set_option('display.max_columns', 5)
#
# # clean up "bad" images
# # # remove image if incidence angle > 90 deg
# # print(image_info_df.loc[image_info_df['INCIDENCE_ANGLE']>=90])
#
# # check emission angles
# image_info_df = image_info_df.loc[image_info_df['EMISSION_ANGLE'] <= 50]
# tile_in_image = tile_in_image.loc[:,[x for x in image_info_df.loc[:,'FILE_NAME']]+['x','y','lon','lat']]
#
# # count images per pixel
# img_per_pixel = tile_in_image.loc[:,[x for x in image_info_df.loc[:,'FILE_NAME']]].sum(axis=1)
#
# # multiply image_info_df (reindexed with file names) * tile_in_image (column names are file names) to get resolution if pixel in image or 0 if not, for each column
# # well vectorized and efficient, so cool!!! :)
# avg_resolution_pixel = (image_info_df.set_index(['FILE_NAME']).loc[:,'HORIZONTAL_PIXEL_SCALE']*tile_in_image).dropna(axis=1).replace(0, np.nan, inplace=False).mean(axis=1)
# # print("max,min,avg resolution in tile: ",avg_resolution_pixel.max(),avg_resolution_pixel.min(),avg_resolution_pixel.mean())
# # print(avg_resolution_pixel)
# # exit()
#
# # convert subsolar coords to rad and sin/cos
# lonlat_rad_df = image_info_df.set_index(['FILE_NAME']).loc[:,['SUB_SOLAR_LONGITUDE','SUB_SOLAR_LATITUDE']].apply(np.deg2rad)
# sin_lonlat_rad_df = lonlat_rad_df.apply(np.sin)
# cos_lonlat_rad_df = lonlat_rad_df.apply(np.cos)
#
# # local coords: sin/cos
# pix_latlon = tile_in_image.loc[:,['lon','lat']]
# pix_latlon_rad = pix_latlon.apply(np.deg2rad)
# pix_sin_latlon_rad = pix_latlon.apply(np.sin)
# pix_cos_latlon_rad = pix_latlon.apply(np.cos)
#
# # project SUBSOLAR LAT and LON on pixels (the dropna/replace 0 with nan is to avoid to "resuscitate" images in the azimuth computation)
# subsol_sin_lon = (sin_lonlat_rad_df['SUB_SOLAR_LONGITUDE']*tile_in_image).dropna(axis=1).replace(0, np.nan, inplace=False)
# subsol_cos_lon = (cos_lonlat_rad_df['SUB_SOLAR_LONGITUDE']*tile_in_image).dropna(axis=1).replace(0, np.nan, inplace=False)
#
# # sin/cos(th'-th)
# subsol_sin_lat = (lonlat_rad_df['SUB_SOLAR_LATITUDE']*tile_in_image).dropna(axis=1).replace(0, np.nan, inplace=False)
# thloc_thss = -1*(subsol_sin_lat.sub(pix_latlon_rad.lat,axis=0))
# sin_thloc_thss = thloc_thss.apply(np.sin)
# cos_thloc_thss = thloc_thss.apply(np.cos)
#
# # K.P. Horn 1978 : Position of the Sun
# # tan(az) = (cos(phi') sin(th'-th))/(cos(phi)sin(phi') - sin(phi)cos(phi')cos(th'-th))
# # (phi,th) = local coords; (phi',th')=coords of sub-solar point
#
# num = subsol_cos_lon.multiply(sin_thloc_thss)
# denom = (subsol_cos_lon.multiply(pix_sin_latlon_rad.lon,axis=0)).sub((subsol_sin_lon.multiply(pix_cos_latlon_rad.lon,axis=0)).multiply(cos_thloc_thss,axis=0))
# # compute azimuth
# az_pixels_img = pd.DataFrame(np.rad2deg(np.arctan2(num.values,denom.values)),columns=num.columns)
#
# # reshape and plot
# #-----------------
# reshape_pars = (int(tile_size/grid_step),int(tile_size/grid_step))
#
# az_pix_mean = az_pixels_img.mean(axis=1).values.reshape(reshape_pars)
# az_pix_std = az_pixels_img.std(axis=1).values.reshape(reshape_pars)
#
# # print(az_pix_mean)
# # print(az_pix_std)
#
# az_min = az_pixels_img.abs().min(axis=1)
# az_90_min = (az_pixels_img-90.).abs().min(axis=1)
# az_m90_min = (az_pixels_img+90.).abs().min(axis=1)
# az_180_min = (az_pixels_img-180.).abs().min(axis=1)
#
# az_coverage_pixels = (az_min+az_90_min+az_m90_min+az_180_min)/4.
# az_coverage_pixels = az_coverage_pixels.values.reshape(reshape_pars)
#
# import matplotlib.pyplot as plt
# import seaborn as sns
# sns.set_context('poster')
# fig, axs = plt.subplots(1,3,sharey=True,figsize=(30,10)) #,gridspec_kw={'width_ratios':[2,2,2]})
# # sns.heatmap(az_pix_mean,ax=axs[0]) # cmap='hot', interpolation='nearest',annotate=True)
# axs[0].set_title('Number of images')
# sns.heatmap(img_per_pixel.iloc[::-1].values.reshape(reshape_pars),ax=axs[0]) # cmap='hot', interpolation='nearest',annotate=True)
# axs[1].set_title('Mean Resolution')
# sns.heatmap(avg_resolution_pixel.iloc[::-1].values.reshape(reshape_pars),ax=axs[1],cbar_kws={'label': 'meters/px'}) # cmap='hot', interpolation='nearest',annotate=True)
# axs[2].set_title('Azimuth Coverage')
# sns.heatmap(az_coverage_pixels[::-1],ax=axs[2],cbar_kws={'label': 'deg'}) # cmap='hot', interpolation='nearest',annotate=True)
#
# for ax in axs:
#     tl = ax.get_xticklabels()
#     ax.set_xticklabels(np.round(pix_latlon.lon.values.reshape(reshape_pars)[0,:],2)[::2], rotation=90)
#     tly = ax.get_yticklabels()
#     ax.set_yticklabels(np.round(pix_latlon.lat.values.reshape(reshape_pars)[:,0],2)[::-1], rotation=0)
#     ax.set_xlabel('LON')
#
# axs[0].set_ylabel('LAT')
#
# plt.tight_layout()
# plt.savefig(root+'tmp/pixel_stats_'+str(grid_step)+'.png')
#
# plt.clf()
# fig, axs = plt.subplots(1,2,sharey=True,figsize=(40,10)) #,gridspec_kw={'width_ratios':[2,2,2]})
# # check mean azimuth
# # axs[0].set_title('Min Azimuth distance (0)')
# # sns.heatmap(az_min.iloc[::-1].values.reshape(reshape_pars),ax=axs[0],cbar_kws={'label': 'deg'}) # cmap='hot', interpolation='nearest',annotate=True)
# # axs[1].set_title('Min Azimuth distance (90)')
# # sns.heatmap(az_90_min.iloc[::-1].values.reshape(reshape_pars),ax=axs[1],cbar_kws={'label': 'deg'}) # cmap='hot', interpolation='nearest',annotate=True)
# axs[0].set_title('LON')
# sns.heatmap(pix_latlon.iloc[::-1].lon.values.reshape(reshape_pars),ax=axs[0],cbar_kws={'label': 'deg'}) # cmap='hot', interpolation='nearest',annotate=True)
# axs[1].set_title('LAT')
# sns.heatmap(pix_latlon.iloc[::-1].lat.values.reshape(reshape_pars),ax=axs[1],cbar_kws={'label': 'deg'}) # cmap='hot', interpolation='nearest',annotate=True)
#
# for ax in axs:
#     tl = ax.get_xticklabels()
#     ax.set_xticklabels(np.round(pix_latlon.lon.values.reshape(reshape_pars)[0,:],2)[::1], rotation=90)
#     tly = ax.get_yticklabels()
#     ax.set_yticklabels(np.round(pix_latlon.lat.values.reshape(reshape_pars)[:,0],2)[::-1], rotation=0)
#     ax.set_xlabel('LON')
#
# axs[0].set_ylabel('LAT')
#
# plt.tight_layout()
# plt.savefig(root+'tmp/latlon_test.png') #pixel_azi_'+str(grid_step)+'.png')