import glob
import xml.etree.cElementTree as ET

import geopandas as gpd
import \
    matplotlib.pyplot as plt  # need to load tlc and tk modules (besides using python and matplotlib installations including tk support)
import pandas as pd
import seaborn as sns
from shapely.geometry import Polygon
from tqdm import tqdm

region = 'NP' # 'NP'
plot_stuff = False
# gpd.options.use_pygeos = True # automatic if installed (needed for gpd.overlay)

# set Moon stereo projection
# TODO it would be cool to use psr_map.csr
if region == 'NP':
    crs_moon_NP_stereo = '+proj=stere +lat_0=90 +lon_0=0 +lat_ts=90 +k=1 +x_0=0 +y_0=0 +units=m +a=1737.4e3 +b=1737.4e3 +no_defs'  # km, else for meters a*1000, b*1000
    csr_stereo = crs_moon_NP_stereo
elif region == 'SP':
    crs_moon_SP_stereo = '+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=m +a=1737.4e3 +b=1737.4e3 +no_defs'  # km, else for meters a*1000, b*1000
    csr_stereo = crs_moon_SP_stereo

crs_merc_lonlat = "+proj=lonlat +units=m +a=1737.4e3 +b=1737.4e3 +no_defs"

if __name__ == '__main__':

    sns.set_context('talk')

    # read gml files (shapes of images)
    files = glob.glob("/home/sberton2/tmp/LDAP/out/M*.gml")[:] #["/home/sberton2/tmp/LDAP/M1195307097RE.gml"] #/home/sberton2/tmp/LDAP/M1119194225LE.GML"]
    df_list = []
    for f in tqdm(files):
        tree = ET.ElementTree(file=f)  # '/home/sberton2/tmp/test.xml') #
        coords = [t.text for t in tree.getroot().findall('.//{http://www.opengis.net/gml}coordinates')][0].strip().split(' ')
        coords = [x.split(',') for x in coords]
        df_list.append(pd.DataFrame(coords,columns=['longitude','latitude']).astype('float'))

    # set-up gpd of geolocalised images and convert to stereo proj
    gpol = gpd.GeoDataFrame([Polygon(x.values) for x in df_list],columns=['geometry'])
    gpol.crs = crs_merc_lonlat
    gpol_stereo = gpol.to_crs(csr_stereo)
    gpol_stereo = gpol_stereo.reset_index().rename({'index':'img_id'},axis=1)
    gpol_stereo['img_name'] = [x.split('/')[-1].split('.')[0] for x in files]
    print(gpol_stereo)
    # load psr_map to gpd
    psr_map=gpd.read_file(f'/home/sberton2/tmp/LDAP/LOLA_81{region[0]}_{region}_PSR_STEREOGRAPHIC_10KM2_20170227.shp') # LOLA_81S_SP_PSR_STEREOGRAPHIC_10KM2_20170227.shp')

    psr_map.crs = csr_stereo
    print(psr_map.head())
    # plot both
    base = psr_map.plot(color='white', edgecolor='black')
    gpol_stereo.plot(ax=base, marker='o', color='red', markersize=.5)
    plt.xlabel(f'x (m, {region}-stereo)')
    plt.ylabel(f'y (m, {region}-stereo)')
    plt.title(f'LROC NAC (red) over {region}-PSRs (black)')
    plt.show()

    # compute intersection between images and psr
    gpd_overlay = gpd.overlay(psr_map, gpol_stereo.reset_index(), how='intersection')

    print(gpd_overlay.columns)
    print(gpd_overlay.columns)
    exit()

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
    print(gpd_overlay.groupby('PSR_ID').count()['img_name'].sort_values())