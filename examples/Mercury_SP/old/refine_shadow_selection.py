import matplotlib.pyplot as plt
import xarray as xr

import numpy as np
import pandas as pd
import geopandas as gpd
from tqdm import tqdm

from examples.Lunar_SP.config import crs_stereo
from examples.Mercury_SP.old.config import rootdir, filnam
from utils.gridding import new_grid

# proc_tile = 1
nimg_to_select = 10
debug = False

df = pd.read_csv("/home/sberton2/Lavoro/projects/DDAP22/root/mdis_hurley.in", sep="\s+", header=None).loc[:,0]
df.columns = ['nacid']

def get_metric(a, b):
    distX, distY = get_metric_extended(a, b)

    if debug:
        # check if "quality factors" have comparable magnitudes
        print(f"distXY: {distX}, {distY}, {np.sqrt(distX ** 2 + distY ** 2)}")

    # compute distance between 2 images as the quadratic distance between the 2 (in the phase angle vs geocov space)
    # weight X: angle, weight Y: pixels
    return np.sqrt(distX ** 2 + distY / 10. ** 2)


def get_metric_extended(a, b):
    aX = a[0]  # fig1 azimuth angle in deg
    aY = a[1:]  # fig1 list of covered pixels
    bX = b[0]  # fig2 azimuth angle in deg
    bY = b[1:]  # fig2 list of covered pixels

    # check difference in phase angle
    # distX = 1000.*np.abs(np.sin(aX - bX)) # 100.*(aX - bX) #
    angle = 180. - abs(abs(aX - bX) - 180.)
    # print(f"angs, ang_diff: {aX},{bX}, {angle}")
    distX = angle
    # check difference in geographical coverage (uses % coverage of "pixels" defined in cell_utils)
    distY = (aY - bY)
    distY = len([x for x in distY if x != 0])

    return distX, distY

def optim_imgsel_shadows(df_, num_pixels):
    from sklearn_extra.cluster import KMedoids

    # needs df with columns ['img_id', 'img_name', 'pixel', 'SUB_SOLAR_LONGITUDE/sollon'],
    # rows will be repeated since more pixels correspond to same img_id

    gb_ = df_.groupby(by='img_id')
    img_prop = []
    for group in gb_.groups:
        pix_per_img = gb_['pixel'].get_group(group).values
        sollon_per_img = gb_['SUB_SOLAR_LONGITUDE'].get_group(group).values[0]
        img_prop.append([sollon_per_img] + [x if x in pix_per_img else 0 for x in range(num_pixels)])

    img_idx = dict(zip(range(len(gb_.groups)), list(gb_.groups.keys())))
    X = img_prop # first element of each row is sun_azimuth (deg), [1:] are instead the covered pixels

    n_clust = nimg_to_select
    kmedoids = KMedoids(n_clusters=n_clust, init='k-medoids++', max_iter=200000, metric=get_metric).fit(X) # method='pam',
    kmed = kmedoids

    selection = df_.loc[df_.img_id.isin([img_idx[x] for x in kmed.medoid_indices_])]['img_name'].unique()
    # print(f"Selected {len(selection)} img out of {len(df_['img_name'].unique())}.")

    return selection

########################################################

dempath = f"/home/sberton2/Lavoro/projects/DDAP22/proc/hurley_100mpp.tif"
# retrieve cell shapefile
tile = xr.open_dataset(dempath)

# Prepare "pixels" (sub-cells)
# Dividing each cell in a 50x50 grid of "pixels" to check coverage by images
pixels = new_grid(n_cells_per_side=50, bounds=tile.rio.bounds())
pixels = gpd.GeoDataFrame(pixels, columns=['geometry'],
                          crs=crs_stereo)

cumindex = pd.read_pickle(rootdir + filnam + '.pkl')

cumindex = cumindex[['FILE_NAME', 'SUB_SOLAR_LONGITUDE', 'INCIDENCE_ANGLE', 'HORIZONTAL_PIXEL_SCALE']]
cumindex['img_name'] = [x.split('.')[0] for x in cumindex['FILE_NAME'].values]

# only select useful images
print(cumindex['img_name'])
print(df.values)
cumindex = cumindex.loc[cumindex['img_name'].isin(df.values)]

cumindex['sol_lon'] = (cumindex['SUB_SOLAR_LONGITUDE'].values / 30).astype(int) * 30
cumindex.drop(['FILE_NAME'], axis='columns', inplace=True)
cumindex = cumindex.reset_index().rename({'index': 'img_id'}, axis=1)[:]

fig, axis = plt.subplots()

all_merged = []
for idx, row in tqdm(enumerate(cumindex.iterrows()), total=len(cumindex)):

    row_dict = pd.Series.to_dict(row[-1])
    img_name = row_dict['img_name']
    map_path = f"/home/sberton2/Lavoro/projects/DDAP22/data/prj/{img_name}_map.tif"

    # read image and clip to tile
    ds = xr.open_dataset(map_path, engine="rasterio")
    ds = ds.rio.clip_box(minx=tile.rio.bounds()[0], miny=tile.rio.bounds()[1],
                         maxx=tile.rio.bounds()[2], maxy=tile.rio.bounds()[3])
    # coarsen
    ds = ds.coarsen(x=3, boundary="trim").mean().coarsen(y=3, boundary="trim").mean()

    # remove shadows
    ds = ds.where(ds.band_data > 0.001)

    # plot test
    # ds.band_data.plot()
    # plt.title(img_name)
    # plt.show()

    df = ds.band_data.to_dataframe().dropna().reset_index()

    gdf = gpd.GeoDataFrame(
        df.band_data, geometry=gpd.points_from_xy(df.x, df.y), crs=crs_stereo)

    merged = gpd.sjoin(gdf, pixels, how='left', op='intersects').rename({'index_right': 'pixel'}, axis=1)
    merged = merged.dropna()

    merged['img_name'] = img_name
    merged['img_id'] = row_dict['img_id']
    merged['SUB_SOLAR_LONGITUDE'] = row_dict['SUB_SOLAR_LONGITUDE']

    all_merged.append(merged)

all_merged = pd.concat(all_merged)

final_selection = []
percent_covered_pixels_0 = 0
for i in tqdm(range(20)):
    # needs df with columns ['img_id', 'img_name', 'pixel', 'SUB_SOLAR_LONGITUDE/sollon'],
    selected_img_name = optim_imgsel_shadows(all_merged, len(pixels))

    all_merged_sel = all_merged.loc[all_merged['img_name'].isin(selected_img_name)]
    percent_covered_pixels = len(all_merged_sel.pixel.unique())/len(pixels) * 100.
    std_sol_long = all_merged_sel.groupby('img_name')[['SUB_SOLAR_LONGITUDE']].last().std().values[0]
    # print(i, percent_covered_pixels, std_sol_long)
    if percent_covered_pixels > percent_covered_pixels_0:
        final_selection = selected_img_name
        percent_covered_pixels_0 = percent_covered_pixels
    if percent_covered_pixels >= 98.:
        break

print(final_selection)
print(percent_covered_pixels_0)

# write selection to csv
cumindex = cumindex.loc[cumindex['img_name'].isin(final_selection)]
csv_name = f"/home/sberton2/Lavoro/projects/DDAP22/root/mdis_hurley_clean.in"
cumindex = cumindex.sort_values(by="SUB_SOLAR_LONGITUDE")
print(cumindex[['img_name', 'sol_lon', 'HORIZONTAL_PIXEL_SCALE', 'INCIDENCE_ANGLE']])
cumindex[['img_name', 'sol_lon', 'HORIZONTAL_PIXEL_SCALE', 'INCIDENCE_ANGLE']].to_csv(csv_name, index=None,
                                                                                      header=None, sep='\t')

final_selection = pd.read_csv(csv_name, header=None, index_col=None, sep='\t').values[:,0]

plt.clf()
fig, axis = plt.subplots()

ds_dict = {}
for (img_name, map_path) in [(x, f"/home/sberton2/Lavoro/projects/DDAP22/data/prj/{x}_map.tif")
                      for x in final_selection]:

    ds = xr.open_dataset(map_path, engine="rasterio")
    ds = ds.rio.clip_box(minx=tile.rio.bounds()[0], miny=tile.rio.bounds()[1],
                         maxx=tile.rio.bounds()[2], maxy=tile.rio.bounds()[3])
    ds = ds.where(ds.band_data > 0.001)
    ds_dict[img_name] = ds
    ds.band_data.plot(ax=axis, add_colorbar=False)

pixels.plot(ax=axis, alpha=0.4)
# size of plot defined by last plot, so if image is smaller, we need full dem to get what we'd like to
tile.band_data.plot(ax=axis, alpha=0.1)
plt.show()

# print(ds_dict)
exit()

