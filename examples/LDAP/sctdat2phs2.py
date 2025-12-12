import pickle
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import pygmt
import xarray as xr
from astro_trans import sph2cart
from matplotlib import pyplot as plt
from shapely.geometry import Point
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

compute_phs2 = True # False #
create_psr_clip = False # True
plot_sctphs = False

psrdict = {'Faustini':'SP_871460_0840750', 'Shackleton':'SP_896450_1282030', 'Haworth':'SP_874930_3578760',
           'Amundsen':'SP_835240_0910150'}
psrnam = 'Amundsen'

# open map, import stereo coords and convert to lonlat
grdfil = f'/home/sberton2/tmp/LDAP/illumNG/{psrnam}/LDEM_75S_240M_{psrnam}.grd' #'/home/sberton2/tmp/LDAP/illumNG/incflx_{psrnam}_240m_SunDirect_00000.grd'

if True:
    fig = pygmt.Figure()
    fig.grdimage(grid=grdfil,frame="af")
    fig.savefig(f'/home/sberton2/tmp/LDAP/illumNG/{psrnam}/plot_grd_{psrnam}.png')

ds = xr.open_dataset(grdfil)
# ds.to_array(dim='z').plot.imshow()
print(ds.data_vars['z'].shape)
df = ds.to_dataframe()
# df = df.rename({'x':'y','y':'x'},axis=1)
# df.x *=-1.
# if order supposed from top-left
df = df.sort_values(by=['y','x'],ascending=[False, True]).reset_index()#.iloc[:10000]
df['lon'],df['lat'] = unproject_stereographic(x=df.x,y=df.y,lon0=0.,lat0=-90.,R=1737.4)
df['x_pc'],df['y_pc'],df['z_pc'] = sph2cart(r=df.z+1737.4,lat=df.lat,lon=df.lon)
print(df)

# horizon binary (same as input GRD map + elev, az, norm vecs)
if False:
    horizfil = f'/home/sberton2/tmp/LDAP/illumNG/LDEM_75S_240M_{psrnam}.horizon720'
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

# read {psrnam} polygon from PSR shpfil
psr_map=gpd.read_file(f'/home/sberton2/tmp/LDAP/LOLA_81{region[0]}_{region}_PSR_STEREOGRAPHIC_10KM2_20170227.shp') # LOLA_81S_SP_PSR_STEREOGRAPHIC_10KM2_20170227.shp')
# print(psr_map.head())
# print(psr_map.columns)
psr_map.crs = csr_stereo
psr_shp = psr_map.loc[psr_map['PSR_ID']==psrdict[psrnam]]
# psr_shp.plot()
# plt.show()
# exit()

# read evalpoints list and setup dict{sct_index:grd_index}
feval = f"/home/sberton2/tmp/LDAP/illumNG/{psrnam}/{psrnam}240m_polygon.ind"
evalpoints = pd.read_csv(feval,header=None)
nbp_check = len(evalpoints)
evalpoints = evalpoints[0].to_dict()
# print(evalpoints.values())
# exit()

# read binary stuff
bfilin = f"/home/sberton2/tmp/LDAP/illumNG/{psrnam}/{psrnam}240m_polygon.sctdat"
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
if True: # some plots to check read indices
    df_ = df.iloc[list(evalpoints.values())]
    df_.plot.scatter(x='lon',y='lat') #.loc[(df_.x > -1)&(df_.x < 1)]&(df_.y > 50)&(df_.y < 90)])
    plt.savefig(f'/home/sberton2/tmp/LDAP/illumNG/{psrnam}/df_{psrnam}_lonlat.png')
    df_.plot.scatter(x='x',y='y') #.loc[(df_.x > -1)&(df_.x < 1)]&(df_.y > 50)&(df_.y < 90)])
    plt.savefig(f'/home/sberton2/tmp/LDAP/illumNG/{psrnam}/df_{psrnam}_strg.png')

evalpt = df.iloc[evalidx][['x_pc','y_pc','z_pc']]
print(df)

pklfil = f'/home/sberton2/tmp/LDAP/illumNG/{psrnam}/clip_{psrnam}.pkl'
if create_psr_clip:
    # remove scatterers in PSR from df
    start = time.time()
    gdf = gpd.GeoDataFrame(geometry=df.apply(lambda row: Point((row.x, row.y)), axis=1), crs=crs_stereo_km)
    print(f"gdf created after {time.time() - start}")
    clp_scatpts = gpd.clip(gdf=gdf, mask=psr_shp.to_crs(crs_stereo_km)).index
    print(f"clip created after {time.time() - start}")

    with open(pklfil, 'wb') as f:
        pickle.dump(clp_scatpts, f)
else:
    with open(pklfil, 'rb') as f:
        clp_scatpts = pickle.load(f)

df['inpsr'] = False
df.loc[clp_scatpts,'inpsr'] = True


# print(df.loc[clp_scatpts])
#
# # print(df.loc[df[:,'inpsr'] == True])
# exit()

# scatpts = []

# set true to make full computation, false to read from pre-processed pkl
if compute_phs2:
    phs2 = []
    nscat = []
    clp_scatpts = []
    scatpts_lst = []
    for i in tqdm(range(len(evalpt))[:]):
        # if evalpoint is in PSR
        if df.iloc[list(evalpt2scat[i].keys())[0]].inpsr == True:
            scatpts = df.iloc[list(evalpt2scat[i].values())[0]][['x_pc','y_pc','z_pc','inpsr']]
            scatpts = scatpts.loc[scatpts.inpsr == False][['x_pc','y_pc','z_pc']]
            scatpts_lst.append(scatpts.index)

            # compute normalized vectors and phase angle at PSR points
            r_evp2sct = scatpts - evalpt.iloc[i].values
            # print(np.linalg.norm(r_ev2sct,axis=1))
            r_evp2sct = r_evp2sct / np.linalg.norm(r_evp2sct, axis=1)[:, np.newaxis]
            # print(r_ev2sct)
            r_evp2sat = evalpt.iloc[i]/np.linalg.norm(evalpt.iloc[i])

            # check normalizations
            assert np.linalg.norm(r_evp2sct, axis=1).sum() == len(r_evp2sct)
            # assert np.linalg.norm(r_evp2sat).sum() == len(r_evp2sat)

            # print(r_evp2sct.values[0,:], r_evp2sat.values[:])
            dotp = np.einsum('kj,ji->k', r_evp2sct.values, r_evp2sat.values[:, np.newaxis])
            # print(dotp)
            # store number of scatterers for point
            nscat.append(len(scatpts))
            # store phs2 value
            phs2.append(np.rad2deg(np.arccos(dotp)))
        else:
            phs2.append([None])
            nscat.append(None)

    # save to pkl
    try:
        import pickle
        with open('/home/sberton2/tmp/LDAP/illumNG/phs2.pkl', 'wb') as f:
            pickle.dump(phs2, f)
        with open('/home/sberton2/tmp/LDAP/illumNG/scatlst.pkl', 'wb') as f:
            pickle.dump(scatpts_lst, f)
    except:
        print("Failed save to pkl")
else:
    with open('/home/sberton2/tmp/LDAP/illumNG/phs2.pkl', 'rb') as f:
        phs2 = pickle.load(f)
    with open('/home/sberton2/tmp/LDAP/illumNG/scatlst.pkl', 'rb') as f:
        scatpts_lst = pickle.load(f)

all_sctpts = np.unique(np.hstack(scatpts_lst))
# print(len(all_sctpts))
# print(all_sctpts)
all_sctpts = df.loc[all_sctpts][['x','y','z','lon','lat']]

fig, ax = plt.subplots()
all_sctpts['y']*=-1.
all_sctpts.plot.scatter(x='x', y='y',ax=ax)
evalpts_df = df.iloc[list(evalpoints.values())][['x','y','z','lon','lat']]
evalpts_df['y']*=-1.
evalpts_df.plot.scatter(x='x', y='y',c='k',ax=ax)
plt.savefig(f'/home/sberton2/tmp/LDAP/illumNG/{psrnam}/all_sctpts_{psrnam}.png')

if plot_sctphs:
    for i in tqdm(range(len(evalpt2scat))[:]):
        df_ = df.iloc[evalidx[i]][['x', 'y', 'z','lon','lat','inpsr']]
        # if evalpoint is in PSR
        if df_.inpsr == True:
            plot_phs2 = df.iloc[(list(evalpt2scat[i].values())[0])][['x','y','z','lon','lat','inpsr']]
            plot_phs2 = plot_phs2.loc[plot_phs2.inpsr==False][['x','y','z','lon','lat']]
            plot_phs2['phs2'] = phs2[i]
            # print(plot_phs2)

            fig, axs = plt.subplots(1, 2, figsize=(8, 4))
            st = fig.suptitle(f'Phase angles (deg) of scatterers for a point at {psrnam} PSR')

            # axs[0].set_title('Stereographic map of phase angles (deg)')
            plot_phs2.plot.scatter(x='x',y='y',c='phs2', cmap='viridis',ax=axs[0])
            axs[0].set_xlabel('dist from SP (x,km)')
            axs[0].set_ylabel('dist from SP (y,km)')
            cbar = axs[0].collections[0].colorbar
            cbar.set_label('')

            axs[0].scatter(x=df_.x,y=df_.y, c='k')
            axs[1].hist(plot_phs2.phs2,bins='auto',density=True)
            plt.xlabel("Phase angle (2nd scatter, deg)")
            plt.ylabel("Normalized frequency")
            plt.tight_layout()
            # shift subplots down:
            st.set_y(0.95)
            fig.subplots_adjust(top=0.85)
            plt.savefig(f'/home/sberton2/tmp/LDAP/illumNG/png/{psrnam}/{psrnam}_phs2_{i}.png')
            plt.close()
        # else:
        #     print(f"point {i} not in PSR")
    # exit()

# print(phs2)
phs2_dict = dict(zip(evalidx,phs2))

# remove empty or None elements
import seaborn as sns
plt.clf()
sns.set_context('talk')
phs2 = np.array([x for x in [y for y in phs2 if len(y)>0] if x[0] != None])
phs2_histo = np.histogram(np.hstack(phs2),bins=50, density=True)

with open(f'/home/sberton2/tmp/LDAP/illumNG/{psrnam}/phs2_histo_{psrnam}.pkl', 'wb') as f:
    pickle.dump(phs2_histo, f)

plt.step(phs2_histo[1][:-1], phs2_histo[0], color='purple') #, edgecolor='purple')
# plt.hist(np.hstack(phs2),bins=50)
plt.semilogy()
plt.xlabel("Phase angle (2nd scatter,deg)")
plt.ylabel("Number of scatterers (log)")
plt.title(f"Cumulative phase angles for {psrnam} PSR")
plt.tight_layout()
plt.savefig(f'/home/sberton2/tmp/LDAP/illumNG/{psrnam}/phs2_histo_{psrnam}.pdf')