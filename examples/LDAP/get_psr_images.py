import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from sfs.preprocessing import pds3_to_df
from old_tools.index2img import extract_img

# global parameters
import_index = False # True #
filnam = 'CUMINDEX_LROC' # 'CUMINDEX_LROC' # 'CUMINDEX_MSGRMDS_1001' # 'INDEX_MESSDEM_1001' #
local = 1
if local:
    root = '/home/sberton2/Lavoro/LDAP/'
else:
    root = '/att/nobackup/sberton2/LDAP/'
crs_moon_lonlat = "+proj=lonlat +units=m +a=1737.4e3 +b=1737.4e3 +no_defs"
crs_moon_stereo = '+proj=stere +lat_0=0 +lon_0=0 +lat_ts=0 +k=1 +x_0=0 +y_0=0 +units=m +a=1737.4e3 +b=1737.4e3 +no_defs'  # km, else for meters a*1000, b*1000

region = 'SP' # 'SP'  #
use_psr_lists = False #True #

plot_stuff = True
# gpd.options.use_pygeos = True # automatic if installed (needed for gpd.overlay)

# set Moon stereo projection
# TODO it would be cool to use psr_map.csr
if region == 'NP':
    pole = 'NORTH'  # 'SOUTH' #
    crs_moon_NP_stereo = '+proj=stere +lat_0=90 +lon_0=0 +lat_ts=90 +k=1 +x_0=0 +y_0=0 +units=m +a=1737.4e3 +b=1737.4e3 +no_defs'  # km, else for meters a*1000, b*1000
    crs_stereo_km = '+proj=stere +lat_0=90 +lon_0=0 +lat_ts=90 +k=1 +x_0=0 +y_0=0 +units=km +a=1737.4e3 +b=1737.4e3 +no_defs'  # km, else for meters a*1000, b*1000
    csr_stereo = crs_moon_NP_stereo
elif region == 'SP':
    pole = 'SOUTH' #
    crs_moon_SP_stereo = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=m +a=1737.4e3 +b=1737.4e3 +no_defs'  # km, else for meters a*1000, b*1000
    crs_stereo_km = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=km +a=1737.4e3 +b=1737.4e3 +no_defs'  # km, else for meters a*1000, b*1000
    csr_stereo = crs_moon_SP_stereo


def img2gpd(df):
    from shapely.geometry import Polygon #, Point
    #
    # print(df.columns)
    # exit()
    # collect lonlat from
    df_ = df.loc[:, ['UPPER_RIGHT_LATITUDE', 'UPPER_RIGHT_LONGITUDE', 'LOWER_RIGHT_LATITUDE',
                             'LOWER_RIGHT_LONGITUDE', 'LOWER_LEFT_LATITUDE', 'LOWER_LEFT_LONGITUDE',
                             'UPPER_LEFT_LATITUDE', 'UPPER_LEFT_LONGITUDE']]
    df_['UR'] = list(zip(df_.UPPER_RIGHT_LONGITUDE, df_.UPPER_RIGHT_LATITUDE))
    df_['LR'] = list(zip(df_.LOWER_RIGHT_LONGITUDE, df_.LOWER_RIGHT_LATITUDE))
    df_['LL'] = list(zip(df_.LOWER_LEFT_LONGITUDE, df_.LOWER_LEFT_LATITUDE))
    df_['UL'] = list(zip(df_.UPPER_LEFT_LONGITUDE, df_.UPPER_LEFT_LATITUDE))
    df_['END'] = list(zip(df_.UPPER_RIGHT_LONGITUDE, df_.UPPER_RIGHT_LATITUDE))
    df_ = df_[['UR', 'LR', 'LL', 'UL', 'END']]
    img_poly = df_.apply(lambda row: Polygon(row), axis=1).reset_index()
    img_poly.columns = ['img_id', 'geometry']
    img_poly = gpd.GeoDataFrame(img_poly)
    img_poly.crs = crs_moon_lonlat
    img_poly['img_name'] = df[['PRODUCT_ID']].values
    img_poly['LAT'] = df[['CENTER_LATITUDE']].values
    img_poly['LON'] = df[['CENTER_LONGITUDE']].values
    img_poly['EMISSION_ANGLE'] = df[['EMISSION_ANGLE']].values
    img_poly['INCIDENCE_ANGLE'] = df[['INCIDENCE_ANGLE']].values
    img_poly['PHASE_ANGLE'] = df[['PHASE_ANGLE']].values
    img_poly['SUB_SOLAR_AZIMUTH'] = df[['SUB_SOLAR_AZIMUTH']].values
    img_poly['SOLAR_LONGITUDE'] = df[['SOLAR_LONGITUDE']].values
    img_poly['NAC_LINE_EXPOSURE_DURATION'] = df[['NAC_LINE_EXPOSURE_DURATION']].values
    img_poly['DATA_QUALITY_ID'] = df[['DATA_QUALITY_ID']].values
    img_poly['SCALED_PIXEL_WIDTH'] = df[['SCALED_PIXEL_WIDTH']].values
    img_poly['SCALED_PIXEL_HEIGHT'] = df[['SCALED_PIXEL_HEIGHT']].values
    img_poly['RESOLUTION'] = df[['RESOLUTION']].values
    img_poly['IMAGE_LINES'] = df[['IMAGE_LINES']].values
    img_poly['SLEW_ANGLE'] = df[['SLEW_ANGLE']].values
    img_poly['SPACECRAFT_ALTITUDE'] = df[['SPACECRAFT_ALTITUDE']].values

    return img_poly

def instance(obj):
    return type(obj).__name__

def plot(geoms):
    import os
    import pygmt

    geom = geoms[0]
    fig = pygmt.Figure()
    if hasattr(geom, '__geo_interface__') is True:
        with pygmt.helpers.GMTTempFile(suffix=".gmt") as tmp_ascii:
            os.remove(tmp_ascii.name)

            # when possible, use geopandas `to_file` fuction to save geom as OGR_GMT format
            if instance(geom) == "GeoDataFrame":
                # collect extent region
                WSEN = geom.total_bounds
                WESN = [WSEN[0], WSEN[2], WSEN[1], WSEN[3]]

                geom.to_file(filename=tmp_ascii.name, driver="OGR_GMT") #, mode="w")

            fig.basemap(region=WESN, frame=True)

            # from /att/projrepo/PGDA/LOLA/data/LOLA_GDR/POLAR/raw/
            topo_data = f'/home/sberton2/tmp/LDEM_80{region[0]}_80M.GRD'
            # Visualization
            fig = pygmt.Figure()
            fig.grdimage(
                grid=topo_data,
                shading=True,
                cmap="viridis",
                transparency=20
            )
            fig.plot(data=tmp_ascii.name, color='black',) # pen="2p,tomato,4_2:2p", color='blue', )

            if hasattr(geom, '__len__'):
                os.remove(tmp_ascii.name)
                # when possible, use geopandas `to_file` fuction to save geom as OGR_GMT format
                if instance(geoms[1]) == "GeoDataFrame":
                    # collect extent region
                    # WSEN = geoms[1].total_bounds
                    # WESN = [WSEN[0], WSEN[2], WSEN[1], WSEN[3]]

                    geoms[1].to_file(filename=tmp_ascii.name, driver="OGR_GMT") #, mode="w")
                fig.plot(data=tmp_ascii.name, color='red',) # pen="2p,tomato,4_2:2p", color='blue', )

            if region == "NP":
                fig.basemap(projection="s0/90/2.95i/81", region="0/360/81/90", frame="f10a60g90")  # f10a60g90/g5::SWEN")
            else:
                fig.basemap(projection="s0/-90/2.95i/-81", region="0/360/-90/-81", frame="f10a60g90")  # f10a60g90/g5::SWEN")

            fig.colorbar(frame=["af","y+lkm"])

    # fig.savefig(f'/home/sberton2/tmp/psr_lola_{region}.png')
    # fig.savefig(f'/home/sberton2/tmp/psr_lola_{region}.pdf')

    return fig.savefig(f'/home/sberton2/tmp/psr_lola_{region}.png')

if __name__ == '__main__':

    if import_index:
        df = pds3_to_df(rootdir=root, filnam=filnam)
    else:
        df = pd.read_pickle(f'{root}{filnam}.pkl')

    print(df)
    # pd.set_option('display.max_columns', None)
    print(df.columns)

    # only select NAC images
    df = df[df['ORIGINAL_PRODUCT_ID'].str.startswith('nac')].reset_index()
    print(df.columns)
    # exit()

    # get distribution of exposure times
    print("0.95 and 0.9 quantiles at exp.time (ms):", df['NAC_LINE_EXPOSURE_DURATION'].quantile(0.95),
          df['NAC_LINE_EXPOSURE_DURATION'].quantile(0.9))
    if False:  # plot histo
        df['NAC_LINE_EXPOSURE_DURATION'].hist(cumulative=False, histtype='barstacked', bins=50)
        plt.semilogy()
        plt.ylabel('# images')
        plt.xlabel('Exposure time (ms)')
        plt.show()

    if use_psr_lists:
        # get all images in atlas list, download them and check exposure
        filnam_sp_psr_images_atlas = f'NAC_POLE_PSR_{pole}_IMAGES.TXT'
        df_img_sel = extract_img(df, imgfile=filnam_sp_psr_images_atlas)
    else:
        df_img_sel = df.loc[df['MISSION_PHASE_NAME'].str.contains('SCIENCE MISSION')] # 0.98)]

        # select images based on exposure time
        df_img_sel = df_img_sel.loc[df['NAC_LINE_EXPOSURE_DURATION'] >= df['NAC_LINE_EXPOSURE_DURATION'].quantile(0.00001)] # 0.98)]

        # (polar) PSR friendly selection
        if region == 'NP':
            df_img_sel = df_img_sel.loc[df_img_sel['SUB_SPACECRAFT_LATITUDE'] >= 81.]
        else:
            df_img_sel = df_img_sel.loc[df_img_sel['SUB_SPACECRAFT_LATITUDE'] <= -81.]

        # df_img_sel = df_img_sel.loc[df_img_sel['SUB_SPACECRAFT_LATITUDE'].abs() <= 50.]
        # Giordano Bruno friendly selection
        # df_img_sel = df_img_sel.loc[(df_img_sel['SUB_SPACECRAFT_LATITUDE'] <= 40.) &
        #                             (df_img_sel['SUB_SPACECRAFT_LATITUDE'] >= 30.) &
        #                             (df_img_sel['SUB_SPACECRAFT_LONGITUDE'] <= 104.+180.) &
        #                             (df_img_sel['SUB_SPACECRAFT_LONGITUDE'] >= 100.+180.)]
        # most PSR images fall here anyway
        df_img_sel = df_img_sel.loc[
                    (df_img_sel['PHASE_ANGLE'].abs() >= 70.) &
                                    (df_img_sel['PHASE_ANGLE'].abs() <= 100.)]
        if region == 'NP':
            df_img_sel = df_img_sel.loc[df_img_sel['NAC_LINE_EXPOSURE_DURATION'].abs() >= 0.003] # seconds
        else:
            df_img_sel = df_img_sel.loc[df_img_sel['NAC_LINE_EXPOSURE_DURATION'].abs() >= 0.007]  # seconds

    # remove weird images
    df_img_sel = df_img_sel.loc[(df_img_sel['DATA_QUALITY_ID'] <= 2)]

    # df_img_sel = df_img_sel.loc[(df_img_sel['ORBIT_NUMBER'] <= 40635)]


    # print(df_img_sel.groupby('MISSION_PHASE_NAME').count())
    # df_img_sel['MISSION_PHASE_NAME'].hist(bins=100)
    # plt.show()
    # exit()

    # print some statistics
    print(df_img_sel['NAC_LINE_EXPOSURE_DURATION'].min(), df_img_sel['NAC_LINE_EXPOSURE_DURATION'].max(),
          df_img_sel['NAC_LINE_EXPOSURE_DURATION'].mean(), df_img_sel['NAC_LINE_EXPOSURE_DURATION'].median())

    if plot_stuff:
        df_img_sel['NAC_LINE_EXPOSURE_DURATION'].hist()
        plt.title(f'LRO NAC at {region}')
        plt.xlabel('Exposure time (seconds)')
        plt.ylabel('# of NAC images')
        plt.show()
        df_img_sel['PHASE_ANGLE'].hist()
        plt.title(f'LRO NAC at {region}')
        plt.xlabel('Phase angle (deg)')
        plt.ylabel('# of NAC images')
        plt.show()
        # if use_psr_lists:
        #     print("# Early exit for PSRs")
        #     exit()

    img_poly = img2gpd(df=df_img_sel)

    # PSR processing
    # --------------
    # project to polar stereo
    gpol_stereo = img_poly.to_crs(csr_stereo)
    # print(img_poly)
    # img_poly.plot()
    # plt.show()
    # exit()

    # load psr_map to gpd
    psr_map=gpd.read_file(f'/home/sberton2/tmp/LDAP/LOLA_81{region[0]}_{region}_PSR_STEREOGRAPHIC_10KM2_20170227.shp') # LOLA_81S_SP_PSR_STEREOGRAPHIC_10KM2_20170227.shp')
    print(psr_map.head())
    psr_map.crs = csr_stereo
    psr_map_orig = psr_map.copy()
    # add info to psrs
    filnam = "/home/sberton2/tmp/LDAP/psr.csv"
    df_psr = pd.read_csv(filnam)
    pd.set_option('display.max_columns', None)
    df_psr['PSR ID'] = df_psr['PSR ID'].str.strip()
    psr_map = psr_map.merge(df_psr[['PSR ID','Coverage (%)','Data Quality']],how='inner',left_on='PSR_ID',right_on='PSR ID')
    # exit()

    # select only some PSRs
    ###################################
    print(psr_map.columns)
    psr_map = psr_map.loc[(psr_map['AREA_KM2']>85.)]
    # psr_map['Coverage (%)'].hist()
    # plt.show()
    # psr_map['Data Quality'].hist()
    # plt.show()

    # Faustini has quality = 0, so select only psr with quality == 0
    # add Haworth, Shackleton, Cabeus large (LCROSS)

    # print(psr_map.loc[psr_map['PSR_ID']=='SP_871460_0840750'])
    psr_map = psr_map.loc[(psr_map['Data Quality']==0) |
                          (psr_map['PSR_ID'].isin(['SP_896450_1282030','SP_874930_3578760','SP_844580_3134320']))]

    plt.scatter(x=psr_map['AREA_KM2'].values,
                y=psr_map['Coverage (%)'].values)
    plt.xlabel('area km2')
    plt.ylabel('coverage')
    plt.tight_layout()
    plt.show()

    print(psr_map.reset_index())
    # exit()

    # plot both
    base = psr_map.plot(color='white', edgecolor='black')
    gpol_stereo.plot(ax=base, color='red', markersize=.5) # marker='o',
    plt.xlabel(f'x (m, {region}-stereo)')
    plt.ylabel(f'y (m, {region}-stereo)')
    plt.title(f'LROC NAC (red) over {region}-PSRs (black)')
    plt.show()

    # compute intersection between images and psr
    gpd_overlay = gpd.overlay(psr_map, gpol_stereo.reset_index(), how='intersection')

    # # add other criteria
    # if region == 'SP':
    #     # slew and pixel dims exclude all Shackleton images
    #     gpd_overlay = gpd_overlay.loc[(gpd_overlay['SCALED_PIXEL_WIDTH'] <= 1) &
    #                                     (gpd_overlay['SCALED_PIXEL_HEIGHT'] <= 40) &
    #                                     (gpd_overlay['RESOLUTION'] <= 25) &
    #                                     (gpd_overlay['SLEW_ANGLE'].abs() <= 1) &
    #                                     (gpd_overlay['SPACECRAFT_ALTITUDE'] <= 50) &
    #                                     (gpd_overlay['INCIDENCE_ANGLE'] <= 90) |
    #                                   (psr_map['PSR_ID'] == 'SP_896450_1282030')]
    # else:
    #     gpd_overlay = gpd_overlay.loc[(gpd_overlay['SLEW_ANGLE'].abs() <= 1) &
    #                                   (gpd_overlay['INCIDENCE_ANGLE'] <= 90)]


    pd.set_option('display.max_columns', None)
    print(gpd_overlay)
    print(gpd_overlay.columns)
    if plot_stuff:
        gpd_overlay.plot()
        plt.show()

    # extract images intersecting at least one
    useful_img = gpd_overlay.img_name.unique()
    # print(useful_img)

    print("Images vs PSRs")
    print(gpd_overlay[['PSR_ID','img_name']])
    print("Number of available images per PSR")
    img_per_psr = gpd_overlay.groupby('PSR_ID').count()['img_name'].sort_values()
    print(img_per_psr)
    img_per_psr.hist(bins='auto')
    plt.title(f'LRO NAC at {region}-PSRs')
    plt.xlabel('Number of imges per PSR')
    plt.ylabel('# of PSRs')
    plt.show()

    psr_map = psr_map.merge(img_per_psr,how='inner',left_on='PSR_ID',right_index=True)
    psr_map = psr_map.rename({'img_name':'nimg'},axis=1)

    # down-select only PSRs with min number of images
    #------------------------------------------------
    if region == 'SP':
        min_img_per_psr = 10
    else:
        min_img_per_psr = 5
    psr_map = psr_map.loc[(psr_map.nimg>=min_img_per_psr) | (psr_map['PSR_ID'] == 'SP_896450_1282030')]
    gpd_overlay = gpd_overlay.loc[gpd_overlay['PSR_ID'].isin(psr_map['PSR_ID'])]
    # exit()

    print(psr_map['AREA_KM2'].sum())
    print(psr_map.columns)

    # exit()

    print(f'Total number of images:\n {img_per_psr.sum()}')

    # gpd_overlay = gpd_overlay.loc[gpd_overlay['PSR_ID']=='SP_835240_0910150']
    gpd_overlay[['EMISSION_ANGLE','INCIDENCE_ANGLE','PHASE_ANGLE','SUB_SOLAR_AZIMUTH',
                 'SCALED_PIXEL_WIDTH', 'SCALED_PIXEL_HEIGHT', 'RESOLUTION',
                 'IMAGE_LINES','SLEW_ANGLE','SPACECRAFT_ALTITUDE']].hist()
    plt.tight_layout()
    plt.savefig(f'/home/sberton2/tmp/LDAP/illumNG/{region}_histo_props.png')

    print(gpd_overlay[gpd_overlay['SLEW_ANGLE'].abs()>1].groupby(['PSR_ID']).count()['SLEW_ANGLE'])
    print(gpd_overlay[gpd_overlay['SLEW_ANGLE'].abs()>1].groupby(['PSR_ID'])['SLEW_ANGLE'].mean())
    print(gpd_overlay[gpd_overlay['SLEW_ANGLE'].abs()>1].groupby(['PSR_ID'])['SLEW_ANGLE'].std())
    print(np.unique(gpd_overlay[gpd_overlay['SLEW_ANGLE'].abs()>1]['PSR_ID'].values))
    exit()

    print(gpd_overlay.groupby('PSR_ID').count()['ID'])
    plot([psr_map_orig.to_crs(crs_stereo_km)[['ID','geometry']],gpd_overlay.to_crs(crs_stereo_km)[['ID','geometry']]])

    pklfil = f'/home/sberton2/tmp/LDAP/illumNG/{region}_gpd_overlay.pkl'
    gpd_overlay.to_pickle(pklfil)
    print(f'Results saved to {pklfil}.')
    # print(gpd_overlay.loc[gpd_overlay['PSR_ID']=='SP_874930_3578760'])

    # print(gpd_overlay.groupby('PSR_ID').sum())

    # print("Phase spread per PSR")
    # # print(gpd_overlay.groupby('PSR_ID').std()[['EMISSION_ANGLE','INCIDENCE_ANGLE','PHASE_ANGLE']].dropna())
    # phases_per_psr = gpd_overlay.groupby('PSR_ID').std()[['EMISSION_ANGLE','INCIDENCE_ANGLE','PHASE_ANGLE','SUB_SOLAR_AZIMUTH']].dropna()
    # print(phases_per_psr.sort_values(by='SUB_SOLAR_AZIMUTH'))
    # phases_per_psr.hist()
    # plt.title(f'LRO NAC at {region}-PSRs')
    # plt.xlabel('Phase angle std per PSR')
    # plt.ylabel('# of PSRs')
    # plt.show()
    #
    # gpd_overlay['DATA_QUALITY_ID'].hist()
    # plt.show()
    # df_img_sel['ORBIT_NUMBER'].hist(cumulative=True,density=True)
    # plt.show()
    # print(gpd_overlay.loc[gpd_overlay['PSR_ID']=='SP_838910_1184700'])

    exit()
    #################################################################################################################
    # load craters map to gpd
    # psr_map=gpd.read_file(f'/home/sberton2/tmp/LDAP/GoranSalamuniccar_MoonCraters/LU78287GT_GIS/LU78287GT_Moon2000.shp') # LOLA_81S_SP_PSR_STEREOGRAPHIC_10KM2_20170227.shp')
    psr_map=gpd.read_file(f'/home/sberton2/tmp/LDAP/Lola_large_craters/LolaLargeLunarCraterCatalog.shp')
    # psr_map.head()
    print(psr_map)
    print(psr_map.crs)
    # psr_map.crs = crs_moon_stereo
    psr_map = psr_map.to_crs(crs_moon_lonlat)
    print(psr_map)

    # print(Point(102.8,35.9))
    # print(Point((102.8,35.9)))
    # exit()
    # # add point
    # GB_crater = gpd.GeoDataFrame(Point(102.8,35.9),columns=['geometry'])
    # GB_crater.crs = crs_moon_lonlat

    # plot both
    base = psr_map.plot(color='white', edgecolor='black')
    img_poly.plot(ax=base) #, marker='o', color='red', markersize=.5)
    plt.scatter(102.8,35.9, marker='o', color='red') #, markersize=.5)
    # plt.xlabel(f'x (m, {region}-stereo)')
    # plt.ylabel(f'y (m, {region}-stereo)')
    # plt.title(f'LROC NAC (red) over {region}-PSRs (black)')
    plt.show()

    pd.set_option('display.max_columns', None)
    print(img_poly.loc[(img_poly.LAT > 29)&(img_poly.LAT <35)&(img_poly.LON > 105)&(img_poly.LON < 107)])

    exit()

    # set-up gpd of geolocalised images and convert to stereo proj
    gpol = gpd.GeoDataFrame([Polygon(x.values) for x in df_list],columns=['geometry'])
    gpol.crs = crs_moon_lonlat
    gpol_stereo = gpol.to_crs(csr_stereo)
    gpol_stereo = gpol_stereo.reset_index().rename({'index':'img_id'},axis=1)
    gpol_stereo['img_name'] = [x.split('/')[-1].split('.')[0] for x in files]
    print(gpol_stereo)

    # download images
    pdsroot = 'http://pds.lroc.asu.edu/data/'
    list_of_images = np.array([pdsroot + x.strip()
                               for x in df_img_sel['FILE_SPECIFICATION_NAME'].values])
    print(f'Preparing to download {len(list_of_images)}...')
    prepro(list_of_images, import_data=False)

    if False:  # select other images or do other stuff
        df = df.loc[df['NAC_LINE_EXPOSURE_DURATION'] > 0.001]

        df = df.loc[(df['RESOLUTION'] > 1.) & (df['RESOLUTION'] < 40.) & (df['CENTER_LATITUDE'].abs() > 80.)]
        print(df.loc[df['PRODUCT_ID'].str.contains('M1103765284R')])
        exit()

        df = df[['RESOLUTION', 'SUB_SPACECRAFT_LATITUDE', 'CENTER_LATITUDE', 'NAC_LINE_EXPOSURE_DURATION', 'PHASE_ANGLE',
                 'START_TIME']]
        print(df.max())
        print(df.min())
        print(df)