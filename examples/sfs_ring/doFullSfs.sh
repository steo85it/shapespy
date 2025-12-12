#!/bin/bash 
#SBATCH --account=j1010                                                                                                
#SBATCH --job-name=SP_SFS
#SBATCH --nodes=1                                                                                                      
##SBATCH --ntasks-per-node=1                                                                                           
#SBATCH --cpus-per-task=10
#SBATCH --exclude=pgda201#,pgda103,pgda104,pgda105,pgda106#,pgda107,pgda108,pgda109#,pgda110,pgda111,pgda112,pgda113,pgda114,pgda115 
##SBATCH --share                                                                                                        
##SBATCH --mem=30GB                                                                                                    
                                                                                                                       
#module purge                                                                                                          
#module load gmt/5.4.2                                                                                                 
module load isis/6.0.0                                                                                              
module load asp/3.0.0
#module load gdal-3.0.0-gcc-7.3.0-nynqnat                                                                              
#export PATH=${PATH}:/home/sberton2/.local/opt/StereoPipeline-3.0.0-2021-07-27-x86_64-Linux/bin 
#export PATH=${PATH}:/att/nobackup/sberton2/.local/opt/StereoPipeline-3.0.0-2021-07-27-x86_64-Linux/bin

l=${1}                                                                                                                 
w=${2}

full_dem=../usgs_SP_250mpp_2440.tif #DEMfile_priori.tif
priori_dem=DEMfile1.tif
lowres_mpp=1000

# set up tile folder with IMG, full_dem, clip.in (area to cut)
if [ 1 == 1 ]; then

# set up .cal.cub
./doPrep4SfS.sh

# project cub on global map to get PI
./doMapproj.sh ${full_dem} prj_full/

# generate list of image' Sun azimuth/elev for BA order
rm -r q/
sfs -i DEMfile1.tif ?.cub -n 0 -o q/run --query
fi
# run bundle adjustment on FULL projected images (no cut to map)
./doBunAdj.sh ${l} ${w} ${full_dem}

rm DEMfile${w}${l}.tif DEMfile_${lowres_mpp}mpp.tif
gdal_translate ${priori_dem} -tr ${lowres_mpp} ${lowres_mpp} \
    -r cubicspline -of GTiff DEMfile${w}${l}.tif
cp DEMfile${w}${l}.tif DEMfile_${lowres_mpp}mpp.tif

# run low-res sfs 
./doLowResSfs.sh ${l} ${w}

./doMapproj.sh DEMfile${w}${l}.tif prj_sfs/ sfs_std/run

# visually check alignment (automatic option?)

# run full resolution parallel_sfs (fixed cameras)
rm DEMfile${w}${l}.tif
gdal_translate sfs_std/run-DEM-final.tif -tr 250 250 \
    -r cubicspline -of GTiff DEMfile${w}${l}.tif

./doParSfs.sh ${l} ${w}

# align to reference DEM before comparing
cp sfs_par_${w}${l}/run*-DEM-final.tif DEMfile_out.tif
#fi

pc_align ${priori_dem} DEMfile_out.tif --save-transformed-source-points -o align/run --max-displacement 1000 --highest-accuracy # --initial-transform-from-hillshading "rigid"
point2dem --tr 250 --search-radius-factor 2 align/run-trans_source.tif
