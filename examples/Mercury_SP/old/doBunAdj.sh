#!/bin/bash
#SBATCH --account=j1010
#SBATCH --job-name=ASP_BA
#SBATCH --nodes=1
##SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --exclude=pgda102,pgda103,pgda104,pgda105,pgda106#,pgda107,pgda108,pgda109#,pgda110,pgda111,pgda112,pgda113,pgda114,pgda115 #
#SBATCH --share
##SBATCH --mem=30GB

#module purge
#module load gmt/5.4.2
module load isis/6.0.0
module load asp/3.0.0
#module load gdal-3.0.0-gcc-7.3.0-nynqnat
#export PATH=${PATH}:/home/sberton2/.local/opt/StereoPipeline-3.0.0-2021-07-27-x86_64-Linux/bin
#export PATH=${PATH}:/att/nobackup/sberton2/.local/opt/StereoPipeline-3.0.0-2021-07-27-x86_64-Linux/bin

# calling sequence for slurm:
# sbatch doXXX.sh 1e-06 2.5

l=${1}
w=${2}
fulldem=${3}
nimg_sfs=${4}

# get images list sorted by Sun angle
imglist1=$( grep "Sun azimuth and elevation" q/run-log-sfs-*.txt | awk '{printf $20"\t"$22"\n"}' | sort -k2 -n | awk '{printf $1" "}' )
imglist0=(${imglist1[@]})

# if we want to remove images, at least make sure that the ones required for SfS are in the batch
head_cub=`head -n ${nimg_sfs} mdis.in | cut -f 1`                                                                                                            
sfs_cub0=`for f in ${head_cub}; do find -type l -ilname "*$f*" | grep .cub; done`
sfs_cub=(`for f in ${sfs_cub0}; do echo ${f: -5}; done`)

imglist_cut=(${imglist0[@]::25})
imglist0=($(printf "%s\n" "${imglist_cut[@]} ${sfs_cub[@]}" | sort -u))
imglist=($(printf "%s\n" "${imglist0[@]}" | sort -u))
#echo ${imglist[@]}
#echo ${#imglist[@]}

# get same list and order for projected prj.tif images
prjlist=(`echo ${imglist[@]} | sed 's/cub/prj.tif/g'`)
#echo ${prjlist[@]}
#echo ${#prjlist[@]}
#exit

echo "Bundle-adjusting ${#imglist[@]} images"
#exit
if [ 1 == 1 ]; then

# bundle adjust full images, results in consistent alignment
parallel_bundle_adjust "${imglist[@]}" --processes 10  \
		       --num-passes 50  \
		       -o ba/run --save-intermediate-cameras \
                       --overlap-limit 35 \
		       --min-matches 50 \
                       --match-first-to-last \
		       --camera-weight 0.001 --rotation-weight 1000 \
		       --mapprojected-data "$(printf "prj_full/%s "  "${prjlist[@]:0:${#imglist[@]}}") ${fulldem}" \
                       --robust-threshold 10 \
#                       --input-adjustments-prefix sfs_std/run \
#                       --heights-from-dem ${fulldem} --heights-from-dem-weight 1 \
#                       --ip-num-ransac-iterations 10000
#                       --ip-per-image 1000000000 
#                       --num-random-passes 2
#  		        --semi-major-axis 2440000. --semi-minor-axis 2440000. \
#                       --num-iterations 10000
#                       --match-first-to-last 
#                       --nodata-value 0.001 # this is not a shadow threshold!!!! 
#exit
#for f in {A..z}; do mapproject DEMfile2.51e-06.tif $f.cub prj_ba/$f.prj.tif --bundle-adjust-prefix ba/run ; done 
#exit
# Already filtered in doLowResSfs.sh
#imglist=$(more ba/run-final_residuals_no_loss_function_averages.txt | grep cub | awk '$3 < 100' | awk '{printf $1"\t"}')
#echo "Bundle-adjusting --> reduced to ${#imglist[@]} images"
fi
# align all images to DEM by removing single translational bias for all
which pc_align
pc_align --max-displacement 5000 --save-transformed-source-points \
         --csv-format '1:lon 2:lat 3:height_above_datum' --threads 10 \
         DEMfile1.tif ba/run-final_residuals_no_loss_function_pointmap_point_log.csv \
         --compute-translation-only -o ba/run
# if pc_align fails with "no points to minimize", probably BA went too far: play around with --camera_weight

# apply ba/transform.txt produced by pc_align to .adjust computed by parallelBA above
rm -r ba_align                                                                                                   
mkdir -p ba_align                                                                                                
/bin/cp -fv ba/run* ba_align                                                                                    

bundle_adjust --skip-matching --num-iterations 0 --force-reuse-match-files \
        --num-passes 1 --initial-transform ba/run-transform.txt \
        --input-adjustments-prefix ba/run "${imglist[@]}" -o ba_align/run
#fi

# the .adjust in ba_align can be passed to sfs in next step
for f in {A..z}; do mapproject DEMfile1.tif $f.cub prj_ba_align/$f.prj.tif --bundle-adjust-prefix ba_align/run ; done
