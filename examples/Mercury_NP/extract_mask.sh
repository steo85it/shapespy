# run within new subfolder, e.g., aling_mask, in main processing folder, e.g., NP_sfs 
mkdir tmp

for i in {0..25} #17 # 1 2 3 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 21 22 23 # 7 11 12 17 21 # {0..2}
do
    module purge
    module load gmt/6.2.0
    module load gdal/3.0.0

    echo "Processing ${i}..."
    # create and copy align transform from unmasked tile
    mkdir tile_${i}
    cp /att/nobackup/sberton2/RING/proc/NP_sfs/align_DEM/tile_${i}/align--inverse-transform.txt tile_${i}/.

    gdal_translate /att/nobackup/sberton2/RING/proc/NP_sfs/align_DEM/tile_${i}/DEM-align-${i}-DEM.tif -of GMT tmp/tmpDEM.grd
    #ll tile_${i}/DEM-align-${i}-*-DEM.tif | wc -l
    l=0
    for f in ../tile_${i}/sfs_run2.51e-06/tile_*; do
#    for l in {0..10}
#    do
		#	gdal_translate tile_${i}/DEM-align-${i}-${l}-DEM.tif -of GMT tmp/tmp.grd
	echo ${f}
	gdal_translate ${f}/run*-DEM-nodata-final.tif -of GMT tmp/tmp.grd
	# extract masks from nodata DEM
	gmt grdmath tmp/tmp.grd -10000 LT = tmp/tmp-mask.grd
	# transform masked areas to NANs
	gmt grdmath tmp/tmp-mask.grd 1 NAN = tmp/tmp-mask.grd
	# not sure if useful
	#gmt grdmath tmp/tmpDEM.grd tmp/tmp-mask.grd OR = tmp/tmp-mask.grd
	# reconvert to Tiff for further mosaic
	gdal_translate tmp/tmp-mask.grd -of GTiff tmp/DEM-align-${i}-${l}-DEM-mask.tif -a_srs 'PROJCS["PolarStereographic Mercury",GEOGCS["GCS_Mercury",DATUM["D_Mercury",SPHEROID["Mercury",2440000,0]],PRIMEM["Reference_Meridian",0],UNIT["degree",0.0174532925199433]],PROJECTION["Polar_Stereographic"],PARAMETER["latitude_of_origin",-90],PARAMETER["central_meridian",0],PARAMETER["scale_factor",1],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1,AUTHORITY["EPSG","9001"]]]' 
	rm tmp/tmp*
	l=$((${l}+1))
    done

    module load asp/2.7.0
    # mosaic sub-tiles, erode 1 pixel of "frame"
    dem_mosaic tmp/DEM-align-${i}-*-DEM-mask.tif -o tmp/blended_${i}-mask --tr 125 --erode-length 1 --max
    # use translation input from DEM pc_align to apply same translation to masks + point2dem
    pc_align tmp/blended_${i}-mask*.tif tmp/blended_${i}-mask*.tif --initial-transform tile_${i}/align--inverse-transform.txt --num-iterations 0 --max-displacement -1 --save-transformed-source-points -o tmp/align-${i}
    point2dem tmp/align-${i}-trans_source.tif -s 125 -o tmp/mask_${i}

    module unload asp/2.7.0
    gdal_translate tmp/mask_${i}*DEM.tif -of GMT tmp/mask_${i}.grd
    gmt grdclip tmp/mask_${i}.grd -Gtmp/mask_${i}.grd -Sa-10000/0
    gdal_translate tmp/mask_${i}.grd -of GTiff tile_${i}/mask_${i}-DEM.tif -a_srs 'PROJCS["PolarStereographic Mercury",GEOGCS["GCS_Mercury",DATUM["D_Mercury",SPHEROID["Mercury",2440000,0]],PRIMEM["Reference_Meridian",0],UNIT["degree",0.0174532925199433]],PROJECTION["Polar_Stereographic"],PARAMETER["latitude_of_origin",-90],PARAMETER["central_meridian",0],PARAMETER["scale_factor",1],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1,AUTHORITY["EPSG","9001"]]]'
    rm tmp/*
done

module load asp/2.7.0
# mosaic all mask DEMs
dem_mosaic tile_*/mask*DEM.tif --tr 125 --max -o blended

# cut blended DEM to same size as blended mask (eventually refine coords checking with gdalinfo)
rm blended-DEM-cut.tif
gdal_translate -projwin -431187.500 438187.500 436437,500 -443437.500 /att/nobackup/sberton2/RING/proc/NP_sfs/align_DEM/blended-tile-0-max.tif blended-mask-cut.tif

# add mask to DEM
image_calc -c "var_0+var_1" blended-DEM.tif blended-mask-cut.tif -o test.tif --output-nodata-value -3.40282e+38
