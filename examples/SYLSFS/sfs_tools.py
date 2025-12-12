import numpy as np

def deriv_matrix(nrows):
    a = np.diag(np.repeat(1, nrows-1), 1)
    b = np.diag(np.repeat(-1, nrows-1), -1)
    c = a+b
    c[0, :3] = [-3, 4, -1]
    c[-1, -3:] = [1, -4, +3]

    return c

# def sind(x):
#     return np.sin(np.deg2rad(x))
#
# def cosd(x):
#     return np.cos(np.deg2rad(x))
#
# # transform spherical 9 (meters, degrees) to cartesian (meters)
# def sph2cart(r, lat, lon):
#     # print("sph2cart in",r,lat,lon)
#
#     x = r * cosd(lon) * cosd(lat)
#     y = r * sind(lon) * cosd(lat)
#     z = r * sind(lat)
#
#     return x, y, z