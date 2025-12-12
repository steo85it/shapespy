#!/bin/bash 
#SBATCH --account=j1010                                                                                                
#SBATCH --job-name=SP_SFS
#SBATCH --nodes=1                                                                                                      
##SBATCH --ntasks-per-node=1                                                                                           
#SBATCH --cpus-per-task=10
#SBATCH --exclude=pgda202,pgda203 #,pgda208,pgda209,pgda210,pgda211,pgda212,pgda213,pgda214,pgda215 
#SBATCH --time=99:00:00
##SBATCH --share                                                                                                        
##SBATCH --mem=30GB                                                                                                    
                                                                                                                       
#module purge                                                                                                          
#module load gmt/5.4.2                                                                                                 
module load isis #/6.0.0                                                                                              
module load asp #/3.0.0
#module load gdal-3.0.0-gcc-7.3.0-nynqnat                                                                              
export PATH=${PATH}:/home/sberton2/.local/opt/StereoPipeline-3.0.0-2021-07-27-x86_64-Linux/bin 
export PROJ_LIB=$SPACK_ROOT/opt/spack/linux-centos7-skylake/gcc-11.2.0/proj-8.1.0-e6kgsjrszqbkgrycrfhzjuzo35uqqdaa/share/proj
#export PATH=${PATH}:/att/nobackup/sberton2/.local/opt/StereoPipeline-3.0.0-2021-07-27-x86_64-Linux/bin

l=${1}                                                                                                                 
w=${2}

full_dem=../sfs_SP_250mpp_75_90_aligned_ext.tif # ../SP75b_sfs_250mpp_interpolated_v3.tif # usgs_SP_250mpp_2440.tif #Mercury_Messenger_USGS_DEM_SPole_665m_v2.tif #DEMfile_priori.tif
priori_dem=DEMfile1.tif
lowres_mpp=1000
nimg_sfs=17

# set up tile folder with IMG, full_dem, clip.in (area to cut)
if [ 2 == 1 ]; then

# set up .cal.cub
./doPrep4SfS.sh ${full_dem} 'tiff'
#fi

# project cub on global map to get PI
./doMapproj.sh ${full_dem} prj_full/ #adjust_files/run
#fi

# generate list of image' Sun azimuth/elev for BA order
rm -r q/
sfs -i DEMfile1.tif ?.cub -n 0 -o q/run --query
#fi
# run bundle adjustment on FULL projected images (no cut to map)
./doBunAdj.sh ${l} ${w} ${full_dem} ${nimg_sfs}
#exit
#fi

# only select the first nimg_sfs files for SfS
mkdir ba_files
head_cub=`head -n ${nimg_sfs} mdis.in | cut -f 1`
sfs_cub0=`for f in ${head_cub}; do find -type l -ilname "*$f*"; done`
sfs_cub=`for f in ${sfs_cub0}; do echo ${f: -5}; done`
mv ?.cub ba_files/.
for f in ${sfs_cub}; do mv ba_files/$f .; done

#fi

rm DEMfile${w}${l}.tif DEMfile_${lowres_mpp}mpp.tif
gdal_translate ${priori_dem} -tr ${lowres_mpp} ${lowres_mpp} \
    -r cubicspline -of GTiff DEMfile${w}${l}.tif
cp DEMfile${w}${l}.tif DEMfile_${lowres_mpp}mpp.tif

#fi

# run low-res sfs 
./doLowResSfs.sh ${l} ${w}

#exit

./doMapproj.sh DEMfile${w}${l}.tif prj_sfs/ sfs_std/run
#fi
# visually check alignment (automatic option?)

fi

# last full sfs iter with all images at 500 mpp
rm DEMfile${w}${l}.tif
gdalwarp -r cubicspline -tr 500 500 sfs_std/run-DEM-final.tif DEMfile${w}${l}.tif
./doHighResSfs.sh ${l} ${w}

# run full resolution parallel_sfs (fixed cameras)
rm DEMfile${w}${l}.tif
#gdal_translate sfs_std/run-DEM-final.tif -tr 250 250 \
#    -r cubicspline -of GTiff DEMfile${w}${l}.tif
#gdal_translate DEMfile1.tif -tr 250 250 \
#    -r cubicspline -of GTiff DEMfile${w}${l}.tif
gdalwarp -r cubicspline -tr 250 250 sfs_500/run-DEM-final.tif DEMfile${w}${l}.tif

# launch parallel sfs with fixed cameras
./doParSfs.sh ${l} ${w}

# align to reference DEM before comparing
cp sfs_par_${w}${l}/run*-DEM-final.tif DEMfile_out.tif
#fi

pc_align ${priori_dem} DEMfile_out.tif --save-transformed-source-points -o align/run --max-displacement 2000 --highest-accuracy # --initial-transform-from-hillshading "rigid"
point2dem --tr 250 --search-radius-factor 2 align/run-trans_source.tif

# the final DEM is actually align/run-trans_source.tif, not DEMfile_out.tif
