#!/bin/bash
# ./summaryPlots.sh w l
# e.g., ./summaryPlots.sh 1.6 0.00025 (if that folder/test exists)

module load gmt/5.4.2
module load isis/3.5.2.0
module load asp/2.7.0
module load gdal-3.0.0-gcc-7.3.0-nynqnat

BASEdir=`pwd`

# change dir and stem to match your output directory and final DEM
dir=sfs_run${1}${2} #1.60.00025
# final DEM:
stem=run${3}-DEM-final

# map project images onto final DEM, using camera adjustments found by SfS:
cd $BASEdir
for file in ?.cub ; 
do   
i=`echo ${file} | cut -f1 -d "."`;   
MPP=`awk '{printf"%-7.3f",$2}'  ${i}.mpp`;   
echo $MPP;   
mapproject -t isis ${dir}/${stem}.tif ${i}.cub ${dir}/${i}.prj.tif --mpp ${MPP} --bundle-adjust-prefix ${dir}/run${3}; 
done

# make a movie of hillshaded final DEM at all longitudes:
cd $dir
module unload gdal-3.0.0-gcc-7.3.0-nynqnat
for((i=0;i<360;i=i+5)); 
do 
echo $i ; 
is=`echo ${i} | awk '{printf"%04i",$1}'` ; 
hillshade ${stem}.tif -o ${stem}-hill${is}.tif -a ${i} -e 10 ; 
gdal_translate ${stem}-hill${is}.tif -of PNG ${stem}-hill${is}.png ; 
done

convert -delay 20 ${stem}-hill????.png ${stem}-hill-movie.gif
mkdir -p movie${3}
#mv -t movie ${stem}-hill?.tif ${stem}-hill??.tif ${stem}-hill???.tif 
mv ${stem}-hill????.tif movie
mv ${stem}-hill*.png movie
mv ${stem}-hill*.png.aux.xml movie
mv ${stem}-hill-movie.gif movie
module load gdal-3.0.0-gcc-7.3.0-nynqnat

# make hillshaded "images" to match sun azimuth in real images:
abc=( a b c d e f g h i j k l m n o p q r s t u v w x y z A B C D E F G H I J K L M N O P Q R S T U V W X Y Z )
i=0
while read file mpp lon junk ;
do
  is=${abc[${i}]}
  a=`echo ${lon} | awk '{printf"%9.4f",$1+90}'`
  hillshade ${stem}.tif -o ${stem}-hill-${is}.tif -a ${a} -e 10
  i=$(($i+1))
done < ${BASEdir}/all.mpp

cd $BASEdir

# hillshade the final DEM. Glob multiple directories if necessary:
dirlist=sfs_run*.*
#dirlist=sfs_runTestE1.60.00025
for FILEstem in run${3}-DEM-final run${3}-DEM-nodata-final ; 
do 
  for dir in $dirlist ; 
  do 
    echo $dir ; cd $dir ; 
    if [ -f ${FILEstem}.tif ]; then 
      gdal_translate ${FILEstem}.tif -of GMT ${FILEstem}.grd ; 
      grdmath ${FILEstem}.grd 1 MUL = ${FILEstem}.grd ; 
      grdmath ${FILEstem}.grd ${BASEdir}/DEMfile1.grd SUB ${FILEstem}.grd ABS 9e5 GT 1 NAN ADD = tmp.grd ; 
      echo -n "${dir} " ; 
      grdinfo -C -L2 tmp.grd ; rm tmp.grd ; 
      hillshade ${FILEstem}.tif -o ${FILEstem}-hill.tif -a 0 -e 10 ; 
      hillshade ${FILEstem}.tif -o ${FILEstem}-hill90.tif -a 90 -e 10 ; 
    fi ; 
    cd $BASEdir  ; 
  done ; 
done

if [ 1 -eq 0 ];
then
stem=run${3}-DEM-final
stem=DEMfile1
module unload gdal-3.0.0-gcc-7.3.0-nynqnat
for((i=0;i<360;i=i+5)); 
do 
echo $i ; 
is=`echo ${i} | awk '{printf"%04i",$1}'` ; 
hillshade ${stem}.tif -o ${stem}-hill${is}.tif -a ${i} -e 10 ; 
gdal_translate ${stem}-hill${is}.tif -of PNG ${stem}-hill${is}.png ; 
done

convert -delay 20 ${stem}-hill????.png ${stem}-hill-movie.gif
mkdir -p movie${3}
#mv -t movie ${stem}-hill?.tif ${stem}-hill??.tif ${stem}-hill???.tif 
mv ${stem}-hill????.tif movie
mv ${stem}-hill*.png movie
mv ${stem}-hill*.png.aux.xml movie
mv ${stem}-hill-movie.gif movie
module load gdal-3.0.0-gcc-7.3.0-nynqnat

fi
