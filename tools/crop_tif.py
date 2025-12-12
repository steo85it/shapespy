import xarray as xr
import rioxarray  # adds .rio accessor
import sys

path_in = sys.argv[1]
path_out = sys.argv[2]
side_meters = float(sys.argv[3])

# 1) Open your GeoTIFF
#    (will load a DataArray with dims e.g. ('band','y','x'))
da = xr.open_dataarray(path_in)

# 2) Get full‐raster bounds (in projection coords)
minx, miny, maxx, maxy = da.rio.bounds()

# 3) Compute center point
cx = (minx + maxx) / 2.0
cy = (miny + maxy) / 2.0
print(cx, cy)

# 4) Define a 1 km box around center
half_side = side_meters / 2.0  # metres
minx2, maxx2 = cx - half_side, cx + half_side
miny2, maxy2 = cy - half_side, cy + half_side

# 5) Crop using rioxarray’s clip_box
da_crop = da.rio.clip_box(minx=minx2, miny=miny2, maxx=maxx2, maxy=maxy2)

# 6) Save out to a new GeoTIFF (inherits CRS/transforms)
da_crop.rio.to_raster(path_out)
