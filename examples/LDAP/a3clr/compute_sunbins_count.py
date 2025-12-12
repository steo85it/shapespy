import os.path
import time
import glob

import numpy as np
import pandas as pd
import xarray as xr
from rasterio._io import Resampling
from tqdm import tqdm
import matplotlib.pyplot as plt

def read_img_properties(imgs, cumindex, columns=['PRODUCT_ID', 'START_TIME']):

    cumindex_red = cumindex[columns]
    cumindex_red = cumindex_red.loc[cumindex.PRODUCT_ID.str.strip().isin(imgs)].reset_index(drop=True)
    cumindex_red.PRODUCT_ID = cumindex_red.PRODUCT_ID.str.strip()

    return cumindex_red

def fast_solar_bin_count(meas_stack_ssl, dem_crs):
    """
    Count how many 30°‐bins are hit at each (y,x) in meas_stack_ssl (img,y,x),
    where meas_stack_ssl values are either:
      -1      = invalid/missing
      [  0..360) = solar longitude in degrees
    """
    # 1) integer‐divide by 30 to get bin numbers; invalid -1//30 = -1
    bin_idx = (meas_stack_ssl // 30).astype('int8')  # dims (img,y,x)

    # 2) for each bin 0..11, test presence across 'img'
    pres = []
    for b in range(12):
        # this creates a boolean (y,x) chunked array
        presence_b = (bin_idx == b).any(dim='img')
        pres.append(presence_b)

    # 3) stack those 12 presence maps and sum
    solar_bin_count = xr.concat(pres, dim='bin').sum(dim='bin').astype('int16')
    solar_bin_count = solar_bin_count.rename("solar_bin_count")

    # 4) carry over the CRS
    solar_bin_count.rio.write_crs(dem_crs, inplace=True)
    return solar_bin_count

pdir = "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/"

for tile in np.arange(0, 13):
    print(f"processing tile {tile}")
    start = time.time()
    # meas_path = glob.glob(f"{procdir}prj/ba/*_map.tif") # ROUGH SELECTION (and not aligned to DEM)
    final_selection_path = f"{pdir}tile_{tile}/final_selection_{tile}_sel0.csv"
    final_selection = pd.read_csv(final_selection_path)
    meas_path = [f"{pdir}tile_{tile}/prj/ba_align/{x}_map.tif" for x in final_selection.img_name.values]
    sfsdem = xr.open_dataarray(glob.glob(f"{pdir}tile_{tile}/sel_0/products*/A3{int(tile):02}_GLDELEV_001.tif")[0])
    shadow_threshold = 0.001
    cumindex_path = f"{pdir}../root/CUMINDEX.parquet"
    filout = f"{pdir}tile_{tile}/sel_0/solar_bin_count_{tile}_sel0.tif"

    dem_crs = sfsdem.rio.crs

    # load all NACs
    # meas_path = meas_path[:5]
    # print(meas_path)
    meas = {}
    for i in tqdm(range(len(meas_path))):
        imgid = meas_path[i].split('/')[-1].split('_map')[0]

        # TWEAK TO GET FINAL SEL ONLY
        if not imgid in final_selection.img_name.values:
            continue
        ##
        if not os.path.exists(meas_path[i]):
            print(f"Skipping {meas_path[i]}.")
            continue

        tmp = xr.open_dataarray(meas_path[i]).rio.reproject_match(sfsdem, Resampling=Resampling.nearest, nodata=np.nan)
        # if use_rough_sel:
        #     tmp = tmp.coarsen(x=2, boundary='trim').mean().coarsen(y=2, boundary='trim').mean()
        cond = (tmp <= shadow_threshold) | (np.isnan(tmp))
        meas[imgid] = xr.where(cond, 0., 1.).astype('uint8')
        assert meas[imgid].rio.crs == dem_crs

    # stack along xarray new dimension
    meas_stack = xr.concat(meas.values(), pd.Index(meas.keys(), name='img'))
    del(meas)

    # (copy to and ) read INDEX info to dict
    cumindex = pd.read_parquet(cumindex_path)

    dict_cumindex = read_img_properties(meas_stack['img'].values,
                                        cumindex, columns=['PRODUCT_ID', 'SUB_SOLAR_LONGITUDE', 'RESOLUTION'])
    dict_cumindex = dict_cumindex.set_index('PRODUCT_ID').to_dict()

    # replace with subsolar longitudes and compute range of available angles
    meas_stack_ssl = meas_stack.copy().astype('int16')
    for imgid in meas_stack.img.values:
        meas_stack_ssl.loc[{'img': imgid}] = xr.where(meas_stack_ssl.loc[{'img': imgid}] == 0.,
                                                      -1.,  # meas_stack_ssl.loc[{'img': imgid}],
                                                      dict_cumindex['SUB_SOLAR_LONGITUDE'][imgid])
    meas_stack_ssl.rio.write_crs(dem_crs, inplace=True)

    solar_bin_count = fast_solar_bin_count(meas_stack_ssl, dem_crs)

    # Write CRS from your DEM or existing DataArray
    solar_bin_count.rio.write_crs(dem_crs, inplace=True)

    print("done after ", time.time() - start, " seconds.")

    # Plot the result
    plt.figure(figsize=(6, 5))
    solar_bin_count.plot(cmap="viridis")
    plt.title("Count of 30° Solar Longitude Bins per Pixel")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.show()

    solar_bin_count.rio.to_raster(filout)