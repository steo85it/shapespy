import geopandas as gpd
import numpy as np
import pygmt
import xarray as xr
from matplotlib import pyplot as plt
from shapely.geometry import Point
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

psrdict = {'Faustini':'SP_871460_0840750', 'Shackleton':'SP_896450_1282030', 'Haworth':'SP_874930_3578760',
           'Amundsen':'SP_835240_0910150'}
psr_reg_dict = {'Faustini':[-59,228,-135,153], 'Shackleton':[-120,120,-120,120], 'Haworth':[-175,170,-95,250],
           'Amundsen':[50,300,-150,150]}
psrnam = 'Shackleton'


# open map, import stereo coords and convert to lonlat
grdfil = '/home/sberton2/tmp/LDAP/illumNG/LDEM_75S_240M.grd' # '/home/sberton2/tmp/LDAP/illumNG/LDEM_75S_240M_Faustini.grd' # '/home/sberton2/tmp/LDAP/illumNG/LDEM_75S_240M_Haworth.grd' #'/home/sberton2/tmp/LDAP/illumNG/incflx_Haworth_240m_SunDirect_00000.grd'
outgrd = f'/home/sberton2/tmp/LDAP/illumNG/{psrnam}/LDEM_75S_240M_{psrnam}.grd'
pygmt.grdcut(grid=grdfil,outgrid= outgrd, region=psr_reg_dict[psrnam])
# else:
#     outgrd = f'/home/sberton2/tmp/LDAP/illumNG/LDEM_75S_240M_{psrnam}.grd'

if True:
    fig = pygmt.Figure()
    fig.grdimage(grid=outgrd,frame="af")
    fig.savefig(f'/home/sberton2/tmp/LDAP/illumNG/{psrnam}/{psrnam}_elev.png')

ds = xr.open_dataset(outgrd)
df = ds.to_dataframe()
# if order supposed from top-left
df = df.sort_values(by=['y','x'],ascending=[False, True]).reset_index()
df['lon'],df['lat'] = unproject_stereographic(x=df.x,y=df.y,lon0=0.,lat0=-90.,R=1737.4)
# df['x_pc'],df['y_pc'],df['z_pc'] = sph2cart(r=df.z+1737.4,lat=df.lat,lon=df.lon)
# print(df)

# read Haworth polygon from PSR shpfil
shpfil = f'/home/sberton2/tmp/LDAP/LOLA_81{region[0]}_{region}_PSR_STEREOGRAPHIC_10KM2_20170227.shp'
psr_map=gpd.read_file(shpfil) # LOLA_81S_SP_PSR_STEREOGRAPHIC_10KM2_20170227.shp')
psr_map.crs = csr_stereo
psr_shp = psr_map.loc[psr_map['PSR_ID']==psrdict[psrnam]]

# to gpd and clip
import pickle
pklfil = f'/home/sberton2/tmp/LDAP/illumNG/{psrnam}/clip_{psrnam}.pkl'
if True:
    gdf = gpd.GeoDataFrame(geometry=df.apply(lambda row: Point((row.x, row.y)), axis=1), crs=crs_stereo_km)
    clp_scatpts = gpd.clip(gdf=gdf, mask=psr_shp.to_crs(crs_stereo_km))
    clp_scatpts.plot()
    plt.savefig(f'/home/sberton2/tmp/LDAP/illumNG/{psrnam}/{psrnam}_clipped.png')
    clp_scatpts = clp_scatpts.index
    with open(pklfil, 'wb') as f:
        pickle.dump(clp_scatpts, f)
else:
    with open(pklfil, 'rb') as f:
        clp_scatpts = pickle.load(f)

clp_scatpts = np.unique(clp_scatpts.values)
np.savetxt(f'/home/sberton2/tmp/LDAP/illumNG/{psrnam}/{psrnam}240m_polygon.ind',clp_scatpts, fmt='%d')