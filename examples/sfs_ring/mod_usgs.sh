srs=`gdalsrsinfo /att/nobackup/sberton2/RING/mercury_sp/aux/Mercury_Messenger_USGS_DEM_SPole_665m_v2_32bit.tif --single-line`
outfile="usgs_SP_250mpp_2440.tif"
gdalwarp -t_srs '+proj=stere +lat_0=-90 +lon_0=0 +k=1 +x_0=0 +y_0=0 +R=2440000 +units=m +no_defs' -r cubicspline -tr 250 250 -of GTiff /att/nobackup/sberton2/RING/mercury_sp/aux/Mercury_Messenger_USGS_DEM_SPole_665m_v2_32bit.tif ${outfile}

gdalsrsinfo ${outfile}  --single-line
