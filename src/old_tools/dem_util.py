#!/usr/bin/env python3
# ----------------------------------
# dem_util.py
#
# Description: import and interpolate digital elevation maps
#
# ----------------------------------------------------
# Author: Stefano Bertone
# Created: 16-Aug-2019

import numpy as np
import xarray as xr
# from rasterio.warp import transform
from scipy.interpolate import RectBivariateSpline

# import pickleIO
# from prOpt import tmpdir, debug
debug = False

def import_tiff(filein):
    # Read the data
    da = xr.open_rasterio(filein)

    # Compute the x/y coordinates
    ny, nx = len(da['y']), len(da['x'])
    x, y = np.meshgrid(da['x'], da['y'])

    return da

    # Rasterio works with 1D arrays (but still need to pass whole mesh, flattened)
    # get (lon,lat) associated to each element in 2d data grid (cannot directly "split" in 2 vectors)
    import pyproj
    p = pyproj.Proj(da.crs)
    lon, lat = p(x.flatten(), y.flatten(), inverse=True)

    lon = np.asarray(lon).reshape((ny, nx))
    lat = np.asarray(lat).reshape((ny, nx))

    # this is probably a useless step...
    da.coords['lon'] = (('y', 'x'), lon)
    da.coords['lat'] = (('y', 'x'), lat)

    # flatten to get long series of (lon, lat, data_grid_cell)
    lon = da.coords['lon'].values.ravel()
    lat = da.coords['lat'].values.ravel()
    data = da.squeeze().data.ravel()
    # get couples of (lon,lat)
    coords = np.vstack([lon,lat]).T
    # print(np.max(points,axis=0),np.min(points,axis=0))

    # set new set of lat/lon for interpolation
    num_points = 100
    lats_i = np.linspace(np.min(lat), np.max(lat), num_points) # int((np.max(lat)-np.min(lat))*num_points))
    lons_i = np.linspace(np.min(lon), np.max(lon), num_points) # int((np.max(lon)-np.min(lon))*num_points))

    filetmp = filein.split('.')[0]+'_unproj.pkl'
    if False:
        # interpolate data at chosen sampling of lat/lon and save
        from scipy.interpolate import griddata
        grid_z0 = griddata(coords, data, (lons_i[:, None], lats_i[None, :]), method='cubic')

        df_ = pd.DataFrame(grid_z0)
        df_.columns = lats_i+np.rad2deg(np.pi/2)
        df_.index = lons_i+np.rad2deg(np.pi)
        df_ = df_.T
        df_.to_pickle(filetmp)
    else: # or read if existing
        df_ = pd.read_pickle('/home/sberton2/Downloads/Mercury_Messenger_USGS_DEM_NPole_665m_v2_unproj.pkl')
        df_.columns = [round(x,4) for x in df_.columns]
        df_1 = pd.read_pickle('/home/sberton2/Downloads/Mercury_Messenger_USGS_DEM_SPole_665m_v2_unproj.pkl')
        df_1.columns = [round(x,4) for x in df_1.columns]

        # concat
        df_ = pd.concat([df_1,df_],axis=0)
        print(df_.shape,df_1.shape)
        # print(df_)

    da = xr.Dataset(df_) #.rename({'dim_0':'lat','dim_1':'lon'})
    #
    # Take the following dataset as an example
    data_set = xr.Dataset(coords={'lon': (['x', 'y'], lon),
                                  'lat': (['x', 'y'], lat),
                                  'time': pd.date_range('2014-09-06', periods=3)})
    temp = np.array([[25, 24, 20, -12], [23, 21, 22, -11]])
    data_set["Temperature"] = (['x', 'y', 'time'], temp)
    print(data_set)
    exit()

    print(da)
    exit()

    return da


def import_dem(filein,filout):

    # Exclude last column because only 0<=lat<pi
    # and 0<=lon<pi are accepted (checked that lon=0 has same values)
    # print(data[:,0]==data[:,-1])
    # kx=ky=1 required not to mess up results!!!!!!!!!! Higher interp orders mess up...
    dem_interp_path = tmpdir + filout
    print(dem_interp_path)

    if True: #not os.path.exists(dem_interp_path):

        # open netCDF file
        # nc_file = "/home/sberton2/Downloads/sresa1b_ncar_ccsm3-example.nc"
        if filein.split('.')[-1] == 'GRD':
            nc_file = filein
            dem_xarr = xr.open_dataset(nc_file)
            # print(dem_xarr)
            # we need 0<lat<Pi, 0 < lon < 360
            lats = np.deg2rad(dem_xarr.lat.values)+np.pi/2.
            lons = np.deg2rad(dem_xarr.lon.values)#-np.pi
            data = dem_xarr.z.values
        else:
            dem_xarr = import_tiff(filein)
            # we need 0<lat<Pi, 0 < lon < 360
            lats = np.deg2rad(dem_xarr.lat.values) #+ np.pi / 2.
            lons = np.deg2rad(dem_xarr.lon.values) #+ np.pi
            data = dem_xarr.data*1.e-3 # convert to km

        # print(dem_xarr)
        # print(lats.shape)
        # print(lons.shape)
        # print(data.shape)
        #
        # print(np.max(lats),np.min(lats))
        # print(np.max(lons),np.min(lons))

        interp_spline = RectBivariateSpline(lats[:-1],
                                            lons[:-1],
                                            data[:-1,:-1], kx=1, ky=1)
        # print(get_demz_at(interp_spline,[-70.],[0.]))
        # exit()

        pickleIO.save(interp_spline, dem_interp_path)

    # if interpolation already exists
    else:
        interp_spline = pickleIO.load(dem_interp_path)

    return interp_spline


def get_demz_at(dem_xarr, lattmp, lontmp):
    # lontmp += 180.
    # lontmp[lontmp < 0] += 360.
    # print("eval")
    # print(np.sort(lattmp))
    # print(np.sort(lontmp))
    # print(np.sort(np.deg2rad(lontmp)))
    # exit()
    # print(dem_xarr)
    # print(lattmp)
    # print(lontmp)
    # print(dem_xarr.ev(np.deg2rad(lattmp), np.deg2rad(lontmp)))

    return dem_xarr.ev(np.deg2rad(lattmp)+np.pi/2., np.deg2rad(lontmp))


def get_demz_diff_at(dem_xarr, lattmp, lontmp, axis='lon'):
    lontmp[lontmp < 0] += 360.
    # print(dem_xarr)
    diff_dem_xarr = dem_xarr.differentiate(axis)

    lat_ax = xr.DataArray(lattmp, dims='z')
    lon_ax = xr.DataArray(lontmp, dims='z')

    return diff_dem_xarr.interp(lat=lat_ax, lon=lon_ax).z.to_dataframe().loc[:, 'z'].values

def get_demz_tiff(filin,lon,lat):

    import xarray as xr
    import pyproj

    # print("in get_demz",lon, lat)

    # Read the data
    da = xr.open_rasterio(filin)

    # Rasterio works with 1D arrays (but still need to pass whole mesh, flattened)
    # convert lon/lat to xy using intrinsic crs, then generate additional dimension for
    # advanced xarray interpolation
    p = pyproj.Proj(da.crs)
    xi, yi = p(lon, lat, inverse=False)
    xi = xr.DataArray(xi, dims="z")
    yi = xr.DataArray(yi, dims="z")

    if debug:
        print(da)
        print("x,y len:", len(xi),len(yi))

    da_interp = da.interp(x=xi,y=yi)

    # if df required (for testing)
    # df_ = da.interp(x=xi, y=yi).to_dataframe(name='boh')
    # df_['lon'] = lon
    # df_['lat'] = lat

    # print(filin)
    # print(da_interp.data)

    return da_interp.data*1.e-3 # convert to km for compatibility

def get_demz_grd(filin,lon,lat):

    import xarray as xr

    # print("in get_demz2",lon, lat)

    da = xr.open_dataset(filin)

    lon[lon < 0] += 360.
    lon = xr.DataArray(lon, dims="x")
    lat = xr.DataArray(lat, dims="x")

    if debug:
        print(da)
        print("lon,lat len:", len(lon),len(lat))

    da_interp = da.interp(lon=lon,lat=lat)

    # print(filin)
    # print(da_interp.z.values)

    return da_interp.z.values