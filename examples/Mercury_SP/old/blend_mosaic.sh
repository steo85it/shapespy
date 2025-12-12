#!/usr/bin/env bash

for t in {0..25} # exclude/remove rm -r tile_[4,9,14,19]
do
#    for i in {1..5} # only if first aligned DEM was, e.g., USGS_665ppm
#    do
#	point2dem tile_$t/align--trans_cloud-$i.tif -o tile_$t/DEM-align-$i --nodata-value -3.40282e+38 # -999999
#    done
    
    dem_mosaic tile_$t/DEM-align-*.tif --use-centerline-weights -o tile_$t/blended.tif --tr 250 --weights-exponent 2 
done
