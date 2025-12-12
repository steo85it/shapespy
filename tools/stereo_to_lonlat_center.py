from pyproj import CRS, Transformer

# 1) Define your lunar South‐Polar Stereographic CRS (sphere R=1 737 400 m)
proj_crs = CRS.from_proj4(
    "+proj=stere +lat_0=-90 +lon_0=0 +k=1 "
    "+a=1737400 +b=1737400 +units=m +no_defs"
)

# 2) Define a geographic (lon/lat) CRS on the same lunar sphere
geo_crs = CRS.from_proj4(
    "+proj=longlat +a=1737400 +b=1737400 +no_defs"
)

# 3) Make a transformer
tf = Transformer.from_crs(proj_crs, geo_crs, always_xy=True)

# 4) Your regions in km
regions = {
    'Region1': dict(xmin=-182.83, xmax=-182.525, ymin= 72.595, ymax= 72.9),
    'Region2': dict(xmin= -52.24, xmax= -51.935, ymin= 88.535, ymax= 88.84),
    'Region3': dict(xmin=   67.8, xmax=   68.105, ymin=119.295, ymax=119.6),
}

# 5) Compute centers & reproject
for name, r in regions.items():
    # center in metres
    cx = (r['xmin'] + r['xmax']) / 2 * 1000
    cy = (r['ymin'] + r['ymax']) / 2 * 1000

    lon, lat = tf.transform(cx, cy)
    print(f"{name}:  lon = {lon:.6f}°,  lat = {lat:.6f}°")
