import warnings

import numpy as np
import pandas as pd
# from kneed import KneeLocator
from matplotlib import pyplot as plt
from tqdm import tqdm

from old_tools.gml2tiles import get_ring

root = '/home/sberton2/tmp/RING/'
debug = False
warnings.filterwarnings("ignore")
# set projection to NP stereo for Mercury
crs_merc_np_stereo = '+proj=stere +lat_0=90 +lon_0=0 +lat_ts=90 +k=1 +x_0=0 +y_0=0 +units=m +a=2440e3 +b=2440e3 +no_defs'  # km, else for meters a*1000, b*1000

def get_local_sun_azimut(image_info_df,img_in_tile):

    # print(image_info_df)
    # print(img_in_tile)
    # exit()

    # convert subsolar coords to rad and sin/cos
    lonlat_rad_df = image_info_df.set_index(['FILE_NAME']).loc[:, ['SUB_SOLAR_LONGITUDE', 'SUB_SOLAR_LATITUDE']].apply(
        np.deg2rad)
    sin_lonlat_rad_df = lonlat_rad_df.apply(np.sin)
    cos_lonlat_rad_df = lonlat_rad_df.apply(np.cos)
    # local coords: sin/cos
    pix_latlon = img_in_tile.loc[:, ['lon', 'lat']]
    pix_latlon_rad = pix_latlon.apply(np.deg2rad)
    pix_sin_latlon_rad = pix_latlon.apply(np.sin)
    pix_cos_latlon_rad = pix_latlon.apply(np.cos)
    # project SUBSOLAR LAT and LON on pixels (the dropna/replace 0 with nan is to avoid to "resuscitate" images in the azimuth computation)
    # print(image_info_df)
    # print(img_in_tile)
    subsol_sin_lon = (sin_lonlat_rad_df['SUB_SOLAR_LONGITUDE'] * img_in_tile).dropna(axis=1).replace(0, np.nan,
                                                                                                     inplace=False)
    subsol_cos_lon = (cos_lonlat_rad_df['SUB_SOLAR_LONGITUDE'] * img_in_tile).dropna(axis=1).replace(0, np.nan,
                                                                                                     inplace=False)
    # sin/cos(th'-th)
    subsol_sin_lat = (lonlat_rad_df['SUB_SOLAR_LATITUDE'] * img_in_tile).dropna(axis=1).replace(0, np.nan,
                                                                                                inplace=False)
    thloc_thss = -1 * (subsol_sin_lat.sub(pix_latlon_rad.lat, axis=0))
    sin_thloc_thss = thloc_thss.apply(np.sin)
    cos_thloc_thss = thloc_thss.apply(np.cos)
    # K.P. Horn 1978 : Position of the Sun
    # tan(az) = (cos(phi') sin(th'-th))/(cos(phi)sin(phi') - sin(phi)cos(phi')cos(th'-th))
    # (phi,th) = local coords; (phi',th')=coords of sub-solar point
    num = subsol_cos_lon.multiply(sin_thloc_thss)
    denom = (subsol_cos_lon.multiply(pix_sin_latlon_rad.lon, axis=0)).sub(
        (subsol_sin_lon.multiply(pix_cos_latlon_rad.lon, axis=0)).multiply(cos_thloc_thss, axis=0))
    # compute azimuth
    az_pixels_img = pd.DataFrame(np.rad2deg(np.arctan2(num.values, denom.values)), columns=num.columns)

    return az_pixels_img


def cluster_sun_azi(df,img_per_pixel,row, nsamples=100, sample_size=10):
    """
    Cluster images by pivot table (df) value using k-medoids (to determine the number/distribution of clusters)

    Parameters
    ----------
    :param df: pd Series with rows=img_names, columns=pixels, values=parameter to cluster TODO pass Series directly instead of passing row
    :param img_per_pixel: pixels vs img table containing values to cluster (e.g., local sun azimuth)
    :param row: processed row of df (pixel)
    :param nsamples: number of random samplings by k-medoids
    :param sample_size: number of sampled images (to maximise the available range of "values")
    :return: tuple of winning combination by clusters
    """
    from sklearn_extra.cluster import KMedoids
    import numpy as np

    # clean input df of images
    df = df.iloc[row, :].dropna()

    # X = np.asarray([[1, 2], [1, 4], [1, 0],
    #                 [4, 2], [4, 4], [4, 0]])
    X = df.values.reshape(-1, 1)
    # print(X)
    winning_case = [(0., 0., 0., 0.)]
    # as kmedoids are an euristic method, we repeat it N times
    for it in range(nsamples):

        min_az_img_list = []

        clust_list = []
        # setting max number of clusters and images (one per cluster is picked)
        max_clust = min(sample_size+1,len(X))
        # print("max clust", max_clust, sample_size+1, len(X))
        for idx, n_clust in enumerate(np.arange(1,max_clust)):
            kmedoids = KMedoids(n_clusters=n_clust, random_state=it, init='k-medoids++').fit(
                X)  # init='heuristic').fit(X)

            # print("Testing with", n_clust, it)
            # print(kmedoids.labels_)
            # print(kmedoids.cluster_centers_)
            # print(kmedoids.medoid_indices_)
            # print(kmedoids.inertia_)
            # print(df.index)
            # exit()
            clust_list.append((idx, n_clust, kmedoids.inertia_, kmedoids.medoid_indices_,kmedoids.labels_))

        if debug:
            # prepare plot of azi distro per row
            sel = clust_list[-1][-2]
            filnam_tmp = root + 'tmp/azi_distro_'+str(row)+'.png'
            plot_azimuth_cov(filnam_tmp,pd.DataFrame(df).T.iloc[:,sel],pd.DataFrame(df).T)

        # extract data from clusters and check which number of clusters/images offers the best compromise
        # the idea is that we want to have the minimum number of images to process but the best coverage and
        # max available number of sun angles
        idx, x, y, img_col, img_clust = zip(*clust_list)
        use_knee = True
        if use_knee:
            # print(clust_list)
            kneedle = KneeLocator(idx, y, S=1, curve="convex",
                                  direction="decreasing")  # curve="concave", direction="increasing") #
            if kneedle.knee != None and x[kneedle.knee] <= sample_size:
                if debug:
                    print("knee found for", x[kneedle.knee], "clusters")
                    print("idx_knee=", round(kneedle.knee, 3), " - y_knee=", round(kneedle.knee_y, 3))
                    kneedle.plot_knee_normalized()
                    plt.savefig(root + "tmp/test_knee.png")
            else:
                # by default, take 2 clusters (safer to avoid "false clusters")
                kneedle.knee = 1
                # knee_nclust = clust_list[kneedle.knee]
            # print(knee_nclust)
            min_az_img_list.append(df.iloc[img_col[kneedle.knee]])
        else:
            min_az_img_list.append(df.iloc[img_col[-1]])

        select_per_tile = pd.DataFrame(min_az_img_list)

        # print("output", len(select_per_tile.columns))
        # print(select_per_tile.columns)

        # check how many pixels in img_pixel table are covered by the sampled images
        sel_img_stats = img_per_pixel.loc[:, select_per_tile.columns]
        nimg_per_pix = sel_img_stats.sum(axis=1)
        percent_covered = len(nimg_per_pix.values[nimg_per_pix.values > 0]) / len(img_per_pixel) * 100.

        if percent_covered > winning_case[-1][0]:
            winning_case.append((percent_covered, kmedoids.inertia_, select_per_tile, dict(zip(df.index,kmedoids.labels_))))

        # print("How many pixels covered by at least one image?",it)
        # print(len(nimg_per_pix.values[nimg_per_pix.values>0]), "out of", len(img_per_pixel), ", or ",
        #       np.round(percent_covered, 1), "%")
    # exit()
    # print(winning_case)
    # if winning_case == [(0., 0., 0., 0.)]: # no coverage found
    #     exit()

    # check for min percentage covered, then take best azimuthal coverage among sub-sample
    max_coverage = (np.max([x for (x, y, z, i) in winning_case]) // 10) * 10
    # print("max_coverage",row,max_coverage)
    if max_coverage > 0:
        for min_percent in np.arange(max_coverage, 0, -10):
            # print(len(winning_case),min_percent,[x>min_percent for (x, y, z, i) in winning_case])
            tmp = np.array([(x, y, z, i) for (x, y, z, i) in winning_case if x > min_percent])
            if len(tmp) > 0:
                winning_case = tmp
                break
            # if min_percent == 10:
            #     print("## Problem!!")
    else: # if coverage is so close to 0, take all cases
        winning_case = np.array([(x, y, z, i) for (x, y, z, i) in winning_case if x > 0.])

    winning_case = winning_case[np.argsort(winning_case[:, 1])][0, :]

    return winning_case

def plot_azimuth_cov(filnam,select_per_tile,azimuth_in_tile_sav):
    plt.clf()
    import seaborn as sns
    sns.set_context('paper')
    fig, axs = plt.subplots(1, 1, subplot_kw=dict(projection='polar')) #, figsize=(10, 10))
    # fig,axs = plt.subplot(631, projection='polar')
    # print(azimuth_in_tile_sav)
    #
    row = 0
    # for row in range(len(azimuth_in_tile_sav)):
    cols = select_per_tile.iloc[row, :].dropna().index
    # print(azimuth_in_tile_sav.loc[row,select_per_tile.iloc[row,:].dropna().index])
    # exit()

    axs.set_theta_zero_location("S")
    axs.set_theta_direction(-1)

    axs.scatter(np.deg2rad(azimuth_in_tile_sav.iloc[row, :].values),
                     0.5 * np.ones(len(azimuth_in_tile_sav.iloc[row, :])),
                     label='Tile #0, all img')  # , pol_disp_amp[idx], c=color, label=label_grv[idx],
    axs.scatter(np.deg2rad(azimuth_in_tile_sav.loc[row, cols].values), 0.5 * np.ones(len(cols)), c='red',
                     label='Tile #0, selected img')  # , pol_disp_amp[idx], c=color, label=label_grv[idx],
    axs.set_ylim([0, 1.])
        # alpha=0.9, edgecolors='none')
    # ax.legend()
    plt.xlabel('local Sun azimuth (deg)')
    plt.tight_layout()
    plt.savefig(filnam)


def process(tile_index, new_azi_per_pixel = True, plot_azimuth_coverage = True):
    from matplotlib import pyplot as plt

    # sub-grid step
    grid_step = 17  # degrees
    tile_size = 2
    pixel_size = 0.1  # deg
    min_pix = 170

    # selection
    sample_size = 12
    nsample_sel = 100

    filnam_in = root + 'tmp/tile_in_image_'+ str(tile_index)+'.pkl'
    img_per_pixel=pd.read_pickle(filnam_in)
    print("# Pixels for image for tile", tile_index,"read from",filnam_in)
    print("Tile spans from/to (lon,lat):", img_per_pixel.loc[:,['lon','lat']].min().values,img_per_pixel.loc[:,['lon','lat']].max().values)
    # print(img_in_tile)
    # exit()

    # set points in tile (center of sub-tile) - in time, lon_dem should be given as input
    lat_bounds, lon_tiles_dict = get_ring()
    min_lon_tile, max_lon_tile = lon_tiles_dict[tile_index]
    # print(lat_bounds,[min_lon_tile,max_lon_tile])
    lat_tiles = np.round([(x,x+grid_step) for x in np.arange(lat_bounds[0],lat_bounds[1],grid_step/2.)],2)

    ###############################

    pix_lat = img_per_pixel['lat']
    avg_coords = []
    img_in_tile_list = []
    for lat_min, lat_max in lat_tiles:
        # print(lat_min,lat_max)
        # print(pix_lat)
        pix_in_tile = pix_lat[(lat_min <= pix_lat) & (pix_lat<= lat_max)].index
        tmp = img_per_pixel.iloc[pix_in_tile]
        # append selected values for tile to list
        avg_coords.append(tmp.loc[:,['x','y','lon','lat']].mean(axis=0).values)
        img_in_tile_list.append(tmp.iloc[:,:-4].sum(axis=0))

    avg_coords = pd.DataFrame(avg_coords,columns=['x','y','lon','lat'])
    img_in_tile = pd.concat(img_in_tile_list,axis=1).T
    # only include in tile images covering at least min_pix pixels
    # print(img_in_tile)
    img_in_tile = img_in_tile.loc[:,img_in_tile.ge(min_pix).replace(False,np.nan).dropna(axis=1,how="all").columns]
    # print("post remove useless stuff")
    # print(img_in_tile)
    # exit()

    # attach mean coordinates of pixel
    img_in_tile = pd.concat([img_in_tile,avg_coords],axis=1)

    # read image infos from pkl produced by import_cumindex.py
    image_info_subs = pd.read_pickle(root + 'CUMINDEX_MSGRMDS_1001.pkl')
    # select only images covering pixels in tile
    useful_img = [x + '.IMG' for x in img_in_tile]
    image_info_subs = image_info_subs.loc[image_info_subs['FILE_NAME'].isin(useful_img)]
    # print(image_info_subs.columns)
    # exit()

    # extract useful columns
    useful_columns = ['FILE_NAME','HORIZONTAL_PIXEL_SCALE','INCIDENCE_ANGLE','SUB_SOLAR_AZIMUTH','SUB_SOLAR_LATITUDE','SUB_SOLAR_LONGITUDE','EMISSION_ANGLE']

    # print(img_in_tile)
    if debug:
        pd.set_option('display.max_columns', None)

    image_info_subs = image_info_subs.loc[:,useful_columns]
    image_info_subs['FILE_NAME'] = [x[:-4] for x in image_info_subs['FILE_NAME'].values]

    # only select WAC images
    # print(image_info_subs)
    image_info_subs = image_info_subs[~image_info_subs['FILE_NAME'].str.contains("EN")]
    # print(image_info_subs)
    # exit()
    # check emission angles
    image_info_subs = image_info_subs.loc[image_info_subs['EMISSION_ANGLE'] < 40]
    # remove image if incidence angle > 89 deg  ## TODO find out why approx to unit (like, 89.7 would be accepted...)
    image_info_subs = image_info_subs.loc[image_info_subs['INCIDENCE_ANGLE'] < 89]
    # remove image if resolution > 150 mt/px
    image_info_subs = image_info_subs.loc[(image_info_subs['HORIZONTAL_PIXEL_SCALE'] <= 150) & (image_info_subs['HORIZONTAL_PIXEL_SCALE'] > 0)]
    # remove bad images from all tiles
    img_list = img_in_tile.columns.values

    cols = np.array([x for x in image_info_subs.loc[:, 'FILE_NAME'] if x in img_list] + ['x', 'y', 'lon', 'lat'])
    img_in_tile = img_in_tile.loc[:,cols]

    # images post selection
    # print(img_in_tile.iloc[:,:-4].min(axis=1))
    # exit()

    # for each image and tile, get local Sun azimuth

    # TODO this formulation has issues!!!
    azimuth_in_pixels = get_local_sun_azimut(image_info_subs, img_per_pixel)
    # so...
    # compute by sub-solar longitude at epo minus local longitude
    sunazi_from_index = image_info_subs.set_index('FILE_NAME').loc[:,'SUB_SOLAR_LONGITUDE']
    azimuth_in_pixels = (img_per_pixel.loc[:,sunazi_from_index.index]*sunazi_from_index).replace(0, np.nan).sub(img_per_pixel.loc[:,'lon'],axis=0)

    # replace azimuth angle with "signed distance from 0" to help clustering
    azimuth_in_pixels = azimuth_in_pixels.mask(azimuth_in_pixels > 180,360.-azimuth_in_pixels)

    # test azi for some pictures
    if debug: # and tile_index == 17:
        azimuth_in_pixels = pd.concat([azimuth_in_pixels, img_per_pixel[['x', 'y', 'lon', 'lat']]], axis=1)
        for img in azimuth_in_pixels.columns[:-4]:
            azimuth_in_pixels.plot.scatter(x='x', y='y', c=img, cmap='RdYlGn')
            plt.savefig(root +'tmp/test_azi_' + str(tile_index) + '_' + img + '.png')

    # average local Sun azimuth over each tile
    azimuth_in_tile = pd.DataFrame(azimuth_in_pixels.mean(axis=0)).T
    azimuth_in_tile_sav = azimuth_in_tile.copy()

    filnam_tmp = root+'tmp/azi_per_pixel_'+str(tile_index)+'.pkl'
    if new_azi_per_pixel:
        df = azimuth_in_pixels.copy()
        df_clusters_per_row = []
        for row in tqdm(range(len(df))[:]):
            try:
                percent_covered, kmedoids_inertia, select_per_tile, clustered_img = cluster_sun_azi(df,img_per_pixel, row)

                # print(percent_covered, kmedoids_inertia, select_per_tile)
                df_clusters_per_row.append(clustered_img)
            except:
                if debug:
                    print("###Issue with row",row)
                df_clusters_per_row.append(dict(zip([''],[''])))

        # print(df_clusters_per_row)
        df_clusters = pd.DataFrame(df_clusters_per_row)
        df_clusters.to_pickle(filnam_tmp)
    else:
        df_clusters = pd.read_pickle(filnam_tmp)

    # for each random sampling of images, check how many pixels end up containing at least images in 2 clusters
    df = df_clusters.T
    # df = df.sample(10)
    best_qual = (0,0)

    for img in tqdm(range(nsample_sel)):
        sample = df.sample(sample_size)
        qual = (sample.nunique()>2).sum()
        if qual > best_qual[0]:
            best_qual = (qual,sample.index)
            # print(best_qual)

    # print(best_qual)
    select_per_tile = pd.DataFrame(img_per_pixel.loc[:,list(best_qual[-1])].sum(axis=0)).T
    # print(select_per_tile)

    if plot_azimuth_coverage: #plot_stuff
        # plot azimuths to check distribution and selection
        filnam_tmp = root + 'tmp/azi_distro_'+str(tile_index)+'_'+str(sample_size)+'.png'
        plot_azimuth_cov(filnam_tmp,select_per_tile,azimuth_in_tile_sav)

    # check number of img per each pixel
    sel_img_stats = img_per_pixel.loc[:,select_per_tile.columns]
    nimg_per_pix = sel_img_stats.sum(axis=1)
    print("How many pixels covered by at least one image?")
    print(nimg_per_pix.loc[nimg_per_pix>=1].count(),"out of",len(nimg_per_pix),", or ",np.round(nimg_per_pix.loc[nimg_per_pix>=1].count()/len(nimg_per_pix)*100.,1),"%")
    # plot histo
    plt.clf()
    plt.figure()
    nimg_per_pix.hist()
    plt.xlabel('# images per pixel')
    plt.ylabel('# pixels')
    plt.savefig(root+'tmp/img_per_pixel_histo_'+str(tile_index)+'_'+str(sample_size)+'.png')

    print("How many pixels covered by each image?")
    print(sel_img_stats.sum(axis=0))



    # print(image_info_subs.set_index('FILE_NAME').loc[:,'HORIZONTAL_PIXEL_SCALE']*sel_img_stats)
    # print(sel_img_stats)
    avg_resolution_pixel = (
                image_info_subs.set_index(['FILE_NAME']).loc[:, 'HORIZONTAL_PIXEL_SCALE'] * sel_img_stats).dropna(
        axis=1).replace(0, np.nan, inplace=False).mean(axis=1)
    # print(avg_resolution_pixel)
    plt.clf()
    plt.figure()
    avg_resolution_pixel.hist()
    plt.xlabel('avg resolution (mt/px) per "0.1x0.1 deg pixel"')
    plt.ylabel('# pixels')
    plt.savefig(root+'tmp/resol_per_pixel_histo_'+str(tile_index)+'.png')

    # exit()

    # check global azimuthal coverage of selected images
    tmp = []
    for quad in np.arange(-180.,180.,10):
        tmp.append((select_per_tile-quad).abs().min(axis=1))
    select_per_tile['coverage'] = pd.concat(tmp,axis=1).mean(axis=1) # avg angle of img from 0,+-90, 180, should be as low as possible for max coverage

    # exit()

    # create df with selected images for each tile
    best_img_in_tile =  pd.concat([select_per_tile,img_in_tile.iloc[:,-4:]],axis=1)
    # print(best_img_in_tile.iloc[:,-5:])

    # save selection to pkl
    pkl_name = root+'out/best_img_in_tile_'+str(tile_index)+'_'+str(sample_size)+'.pkl'
    best_img_in_tile.to_pickle(pkl_name)
    csv_name = root+"tmp/mdis_"+str(tile_index)+".in"
    best_img_in_tile.iloc[:,:-5].T.to_csv(csv_name,header=None,sep='\t')
    print("## best images for tile", str(tile_index),'saved to ',pkl_name,'and written to',csv_name)

    # print(sel_img_stats)

    num_img_per_pixel = sel_img_stats.sum(axis=1)
    # print(num_img_per_pixel)
    resolution_per_pixel = (image_info_subs.set_index(['FILE_NAME']).loc[:, 'HORIZONTAL_PIXEL_SCALE'] * sel_img_stats)
    resolution_per_pixel.replace(0, np.nan, inplace=True)
    # print(resolution_per_pixel.sum(axis=0)[resolution_per_pixel.sum(axis=0)>0])

    azimuth_spread_in_tile = azimuth_in_pixels.loc[:,select_per_tile.columns].std(axis=1)

    pix_latlon = img_per_pixel.loc[:,['lon','lat']]

    reshape_pars = (int(tile_size/pixel_size),int(grid_step/pixel_size))

    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_context('poster')
    fig, axs = plt.subplots(1,4,sharey=True,figsize=(40,10)) #,gridspec_kw={'width_ratios':[2,2,2]})
    # sns.heatmap(az_pix_mean,ax=axs[0]) # cmap='hot', interpolation='nearest',annotate=True)
    axs[0].set_title('Number of images')
    sns.heatmap(num_img_per_pixel.iloc[::-1].values.reshape(reshape_pars),ax=axs[0]) # cmap='hot', interpolation='nearest',annotate=True)
    axs[1].set_title('Mean Resolution')
    sns.heatmap(resolution_per_pixel.mean(axis=1).iloc[::-1].values.reshape(reshape_pars),ax=axs[1],cbar_kws={'label': 'meters/px'}) # cmap='hot', interpolation='nearest',annotate=True)
    axs[2].set_title('Max resolution')
    sns.heatmap(resolution_per_pixel.min(axis=1).iloc[::-1].values.reshape(reshape_pars),ax=axs[2],cbar_kws={'label': 'meters/px'}) # cmap='hot', interpolation='nearest',annotate=True)
    axs[3].set_title('Sun Azimuth spread')
    sns.heatmap(azimuth_spread_in_tile.iloc[::-1].values.reshape(reshape_pars),ax=axs[3],cbar_kws={'label': 'deg'}) # cmap='hot', interpolation='nearest',annotate=True)

    for ax in axs:
        tl = ax.get_xticklabels()
        ax.set_xticklabels(np.round(pix_latlon.lon.values.reshape(reshape_pars)[0,:],2)[::11], rotation=90)
        ax.set_xlabel('LON')
        tly = ax.get_yticklabels()
        ax.set_yticklabels(np.round(pix_latlon.lat.values.reshape(reshape_pars)[:,0],2)[::-1], rotation=0)

    axs[0].set_ylabel('LAT')

    plt.tight_layout()
    plt.savefig(root+'tmp/pixel_stats_'+str(tile_index)+'_'+str(grid_step)+'_'+str(sample_size)+'.png')

if __name__ == '__main__':

    process(24, new_azi_per_pixel=True)