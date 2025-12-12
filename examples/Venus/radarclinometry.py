import glob
import os
import shutil

import wget
import pandas as pd
import xarray as xr
import rioxarray
from matplotlib import pyplot as plt
from tqdm import tqdm
from rasterio._io import Resampling
from pyproj import Transformer

pd.set_option('display.max_columns', None)
pdir = "/home/sberton2/nobackup/FMAP/"
crs_lonlat = "+proj=lonlat +units=m +a=6051e3 +b=6051e3 +no_defs"


url_base = "https://planetarydata.jpl.nasa.gov/img/data/magellan/"
# for val in tqdm(range(1100, 1500)):
#
#     os.makedirs(f"{pdir}mg_{val}", exist_ok=True)
#
#     try:
#         wget.download(f"{url_base}mg_{val}/index/cumindex.tab", f"{pdir}mg_{val}/cumindex.tab")
#         if not os.path.exists(f"{pdir}cumindex.lbl"):
#             wget.download(f"{url_base}mg_{val}/index/cumindex.lbl", f"{pdir}cumindex.lbl")
#     except:
#         shutil.rmtree(f"{pdir}mg_{val}")
#         continue

if False:

    index = []
    for fil in glob.glob(f"{pdir}mg_*/cumindex.tab"):
        index.append(pd.read_csv(fil, header=None, on_bad_lines='skip'))
    # print(pd.concat(index))
    df = pd.concat(index).drop_duplicates()
    # exit()

    # Function to extract column names from the lbl file
    def extract_column_names(lbl_file_path):
        column_names = []
        with open(lbl_file_path, 'r') as lbl_file:
            lines = lbl_file.readlines()
            for i, line in enumerate(lines):
                if "OBJECT                        = COLUMN" in line:
                    name_line = lines[i+1]
                    if "NAME" in name_line:
                        name = name_line.split('=')[1].strip().strip('"')
                        column_names.append(name)
        return column_names

    # Extract column names
    lbl_file_path = f"{pdir}cumindex.lbl"
    column_names = extract_column_names(lbl_file_path)

    # Read the tab file into a pandas DataFrame
    # tab_file_path = f"{pdir}cumindex.tab"
    # df = pd.read_csv(tab_file_path, header=None, names=column_names)
    df.columns = column_names
    df.to_csv(pdir+"cumindex.tab")

# # Display the DataFrame
# print(df.sort_values(by='VOLUME_ID'))
# print(df.sort_values(by='VOLUME_ID').VOLUME_ID.unique())
# exit()

df = pd.read_csv(pdir+"cumindex.tab")
print(df.columns)
# df = df.loc[
#              (df.MAXIMUM_LATITUDE <= 42.8) &
#              (df.MINIMUM_LATITUDE >= 42.6) &
#              (df.EASTERNMOST_LONGITUDE <= 160.4) &
#              (df.WESTERNMOST_LONGITUDE >= 160)
#     ]

df = df.loc[
             (df.MAXIMUM_LATITUDE >= 50.) &
             (df.MINIMUM_LATITUDE <= 49.3) &
             (df.EASTERNMOST_LONGITUDE >= 165.8) &
             (df.WESTERNMOST_LONGITUDE <= 167.1)
    ]
print(df[['MAXIMUM_LATITUDE','MINIMUM_LATITUDE',
          'EASTERNMOST_LONGITUDE','WESTERNMOST_LONGITUDE']])
print(df[['VOLUME_ID', 'FILE_SPECIFICATION_NAME', 'MAXIMUM_LATITUDE', 'MINIMUM_LATITUDE',
          'EASTERNMOST_LONGITUDE', 'WESTERNMOST_LONGITUDE', 'CENTER_LONGITUDE']])

imgid = 17214 # 15861 # 23888 #
img_url = df.loc[imgid].VOLUME_ID.lower() + df.loc[imgid].FILE_SPECIFICATION_NAME.lower().replace('[', '/').replace(']', '/')
print(url_base+img_url, pdir+img_url)
# exit()
if not os.path.exists(pdir+img_url):
    os.makedirs(pdir+os.path.dirname(img_url), exist_ok=True)
    wget.download(url_base+img_url, pdir+img_url)

fmaps = glob.glob(pdir+img_url)

for fmap in fmaps:
    if os.path.basename(fmap).split('.')[-1] != 'img':
        print(f"- {fmap} not readable. skip.")
        continue
    da_ = xr.open_dataarray(fmap, mask_and_scale=False).squeeze()
    print(da_)
    # da_ = 5*(da_ + 20)
    print(da_.max(), da_.min(), da_.mean())
    exit()
    print(da_.rio.crs)
    da_ = da_.rio.clip_box(
                        minx=460000.,
                        miny=-5.39e6,
                        maxx=470000.,
                        maxy=-5.37e6,
                    )

    # da_ = da_.rio.reproject(crs_lonlat, resampling=Resampling.cubic_spline)
    print(da_)
    da_.plot(robust=True, cmap="Grays")
    plt.tight_layout()
    plt.show()

    outraster = "/explore/nobackup/people/sberton2/share/test_mgn.tif"
    da_.rio.to_raster(outraster)
    print(f"- File saved to {outraster}.")
