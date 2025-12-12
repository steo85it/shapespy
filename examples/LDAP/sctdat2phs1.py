import pickle

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from astro_trans import sph2cart
from tqdm import tqdm
from unproject_coord import unproject_stereographic

crs_moon_lonlat = "+proj=lonlat +units=m +a=1737.4e3 +b=1737.4e3 +no_defs"
region = 'SP' # 'SP'  #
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

# open map, import stereo coords and convert to lonlat
grdfil = '/home/sberton2/tmp/LDAP/illumNG/LDEM_75S_240M_Haworth.grd' #'/home/sberton2/tmp/LDAP/illumNG/incflx_Haworth_240m_SunDirect_00000.grd'


if __name__ == '__main__':

    pklfil = f'/home/sberton2/tmp/LDAP/illumNG/{region}_gpd_overlay.pkl'
    gpd_overlay = gpd.GeoDataFrame(pd.read_pickle(pklfil),crs=csr_stereo)
    print(gpd_overlay.columns)
    gpd_overlay = gpd_overlay.loc[gpd_overlay['PSR_ID']=='SP_874930_3578760']
    axi_in_img = np.unique(gpd_overlay['SUB_SOLAR_AZIMUTH'].round(0))
    print(axi_in_img)
    # gpd_overlay['SUB_SOLAR_AZIMUTH'].hist()
    # plt.show()

    import glob
    grdfil = glob.glob('/home/sberton2/tmp/LDAP/illumNG/incflx/incflx_Haworth_240m_SunDirect_*.grd')
    dfs = []
    if True:
        for f in tqdm(grdfil):
            az_df_nam = f.split('/')[-1].split('.')[0]
            az_ = int(az_df_nam[-3:])
            if az_ in axi_in_img:

                if False:
                    # # Visualization
                    fig = pygmt.Figure()
                    # fig.grdimage(grid='/home/sberton2/tmp/LDAP/illumNG/illum_Haworth_240m_SunDirect_00000.grd')
                    fig.grdimage(grid=f)
                    # fig.basemap(projection="s0/90/3i/81",region="0/360/81/90",frame="f10a60/5g90") #f10a60g90/g5::SWEN")
                    fig.colorbar(frame=["af", "y+lboh"])  # position="3i/7.5i/6i/0.15ih", frame="a")
                    fig.savefig(f"/home/sberton2/tmp/LDAP/illumNG/incflx/{az_df_nam}.png")

                ds = xr.open_dataset(f)
                # ds.to_array(dim='z').plot.imshow()
                # print(ds.data_vars['z'].shape)
                df = ds.to_dataframe().reset_index()  # .iloc[:10000]
                # if order supposed from top-left
                dfs.append(df.sort_values(by=['y', 'x'], ascending=[False, True]))

        with open('/home/sberton2/tmp/LDAP/illumNG/incflx_df.pkl', 'wb') as f:
            pickle.dump(dfs, f)
    else:
        with open('/home/sberton2/tmp/LDAP/illumNG/incflx_df.pkl', 'rb') as f:
            dfs = pickle.load(f)

    print(dfs)
    exit()

ds = xr.open_dataset(grdfil)
# ds.to_array(dim='z').plot.imshow()
print(ds.data_vars['z'].shape)
df = ds.to_dataframe().reset_index()#.iloc[:10000]
# if order supposed from top-left
df = df.sort_values(by=['y','x'],ascending=[False, True])
df['lon'],df['lat'] = unproject_stereographic(x=df.x,y=df.y,lon0=0.,lat0=-90.,R=1737.4)
df['x_pc'],df['y_pc'],df['z_pc'] = sph2cart(r=df.z+1737.4,lat=df.lat,lon=df.lon)
print(df)

# horizon binary (same as input GRD map + elev, az, norm vecs)
if False:
    horizfil = '/home/sberton2/tmp/LDAP/illumNG/LDEM_75S_240M_Haworth.horizon720'
    with open(horizfil, 'rb') as fid:
        nbp = np.fromfile(fid, count=1, dtype=np.int64)[0]
        nbaz=np.fromfile(fid, count=1,dtype=np.int64)[0]
        az_=np.fromfile(fid, count=nbaz,dtype=np.float)
        elev_=np.fromfile(fid, count=nbaz*nbp,dtype=np.float16).reshape([nbaz,nbp]).T
        xyz_=np.fromfile(fid, count=3*nbp,dtype=np.float).reshape([3,nbp]).T
        vecUNE_=np.fromfile(fid, count=9*nbp,dtype=np.float).reshape([9,nbp]).T

    # vecU_=vecUNE_[:,:2]
    # vecN_=vecUNE_[:,2:5]
    # vecE_=vecUNE_[:,5:8]

    cols = ['xMF','yMF','zMF']+[x+y for x in ['U','N','E'] for y in ['x','y','z']]
    df = pd.concat([df,pd.DataFrame(np.hstack([xyz_,vecUNE_]),columns=cols)],axis=1)
    print(df[['xMF','yMF','zMF']])
    exit()

# read Haworth polygon from PSR shpfil
psr_map=gpd.read_file(f'/home/sberton2/tmp/LDAP/LOLA_81{region[0]}_{region}_PSR_STEREOGRAPHIC_10KM2_20170227.shp') # LOLA_81S_SP_PSR_STEREOGRAPHIC_10KM2_20170227.shp')
# print(psr_map.head())
# print(psr_map.columns)
psr_map.crs = csr_stereo
psr_shp = psr_map.loc[psr_map['PSR_ID']=='SP_874930_3578760']
# psr_shp.plot()
# plt.show()
# exit()

# read evalpoints list and setup dict{sct_index:grd_index}
feval = "/home/sberton2/tmp/LDAP/illumNG/Haworth240m_polygon.ind"
evalpoints = pd.read_csv(feval,header=None)
nbp_check = len(evalpoints)
evalpoints = evalpoints[0].to_dict()
# print(evalpoints.values())
# exit()

# read binary stuff
bfilin = "/home/sberton2/tmp/LDAP/illumNG/Haworth240m_polygon.sctdat"
with open(bfilin, 'rb') as fid:
    data = np.fromfile(fid, np.int64)

# get number of points
nbp = data[0]
assert nbp == nbp_check
# the first value is useless now, remove
# we just want the nb of scatterpts per point and their indexes
data = data[1:]
# print(f"Last values in binary f:{data[-2:]}")

# loop to read, for each ipt, the number of scatter-points and retrieve the
# indexes of its scatterers as {pt index:list of scatterers}
lst = []
initpt = 0
for ipt in tqdm(range(nbp)[:]):
    lst.append({evalpoints[ipt]:data[initpt+1:initpt+data[initpt]+1]})
    initpt += data[initpt] +1
    # print(initpt,data[initpt])
    # print(lst)

evalpt2scat = np.array(lst)
# print(evalpt2scat)
# print(df.iloc[907462])
# exit()
# print(np.hstack([list(x.keys()) for x in evalpt2scat]))
evalidx = np.hstack([list(x.keys()) for x in evalpt2scat])
if False: # some plots to check read indices
    df_ = df.iloc[list(evalpoints.values())]
    df_.plot.scatter(x='lon',y='lat') #.loc[(df_.x > -1)&(df_.x < 1)]&(df_.y > 50)&(df_.y < 90)])
    plt.show()
    df_.plot.scatter(x='x',y='y') #.loc[(df_.x > -1)&(df_.x < 1)]&(df_.y > 50)&(df_.y < 90)])
    plt.show()
    exit()

evalpt = df.iloc[evalidx][['x_pc','y_pc','z_pc']]
print(df)