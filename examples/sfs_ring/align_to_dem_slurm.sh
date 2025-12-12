#!/usr/bin/env bash

rm runtmp
touch runtmp

for p in {0..25} # for step1
do
	echo python /att/nobackup/sberton2/RING/code/mercury_sp/examples/Mercury_SP/align_to_dem.py $p >> runtmp
#	echo python /att/nobackup/sberton2/RING/code/mercury_sp/examples/Mercury_SP/align_nodata_to_dem.py $p >> runtmp
done

/home/sberton2/launchLISTslurm runtmp alignSP 4 99:99:99 30Gb 20 &
wait

rm -f runtmp

# then, dem_mosaic (adapt input folder and names) - DO NOT use w/o adding --first if one of the DEMs is just to "fill holes"
dem_mosaic align_DEM/tile_*/DEM-align-*-DEM.tif --use-centerline-weights -o align_DEM/blended --tr 250 --weights-exponent 2

exit

# extract no-data mask
module load gdal-3.0.0-gcc-7.3.0-nynqnat
for p in {0..25}
	 do
	     # transform tile to GMT grd
	     gdal_translate tile_${p}/DEM-align*DEM.tif -of GMT tile_${p}/DEM-align-${p}.grd ;
	     # extract only nodata pixels
	     gmt grdmath tile_${p}/DEM-align-${p}.grd -999999 EQ = tile_${p}/mask-${p}.grd ;
	     # reconvert to geotiff
	     gdal_translate tile_${p}/mask-${p}.grd -of Gtiff tile_${p}/mask-${p}.tif -a_srs 'PROJCS["PolarStereographic Mercury",GEOGCS["GCS_Mercury",DATUM["D_Mercury",SPHEROID["Mercury",2439400,0]],PRIMEM["Reference_Meridian",0],UNIT["degree",0.0174532925199433]],PROJECTION["Polar_Stereographic"],PARAMETER["latitude_of_origin",-90],PARAMETER["central_meridian",0],PARAMETER["scale_factor",1],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1,AUTHORITY["EPSG","9001"]]]'
	     #'+proj=stere +lat_0=-90 +lon_0=0 +lat_ts=-90 +k=1 +x_0=0 +y_0=0 +units=m +a=2440000 +b=2440000 +no_defs';
done
