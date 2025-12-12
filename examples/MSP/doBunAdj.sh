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
module load isis
module load asp
#module load gdal-3.0.0-gcc-7.3.0-nynqnat
#export PATH=${PATH}:/home/sberton2/.local/opt/StereoPipeline-3.0.0-2021-07-27-x86_64-Linux/bin
#export PATH=${PATH}:/att/nobackup/sberton2/.local/opt/StereoPipeline-3.0.0-2021-07-27-x86_64-Linux/bin

# calling sequence for slurm:
# sbatch doXXX.sh 1e-06 2.5

#l=${1}
#w=${2}
fulldem=DEMfile1.tif
nimg_sfs=10

if true; then
# generate list of image' Sun azimuth/elev for BA order
rm -r q/
sfs -i ${fulldem} ?.cal.echo.ba.cub -n 0 -o q/run --query
fi

# get images list sorted by Sun angle
imglist1=$( grep "Sun azimuth and elevation" q/run-log-sfs-*.txt | awk '{printf $20"\t"$22"\n"}' | sort -k2 -n | awk '{printf $1" "}' )
imglist0=(${imglist1[@]})

# if we want to remove images, at least make sure that the ones required for SfS are in the batch
head_cub=`head -n ${nimg_sfs} mdis.in | cut -f 1`                                                                                                            
sfs_cub0=`for f in ${head_cub}; do find -type l -ilname "*$f*" | grep cal.echo.ba.cub; done`
sfs_cub=(`for f in ${sfs_cub0}; do echo ${f: -16}; done`)

imglist_cut=(${imglist0[@]::20})
imglist0=($(printf "%s\n" "${imglist_cut[@]} ${sfs_cub[@]}" | sort -u))
imglist=($(printf "%s\n" "${imglist0[@]}" | sort -u))
#echo ${imglist[@]}
#echo ${#imglist[@]}

# get same list and order for projected prj.tif images
prjlist=(`echo ${imglist[@]} | sed 's/.cal.echo.ba.cub/_map.tif/g'`)
#echo ${prjlist[@]}
#echo ${#prjlist[@]}

echo "Bundle-adjusting ${#imglist[@]} images"
#exit
if true; then

	# bundle adjust full images, results in consistent alignment
	# parallel_bundle_adjust "${imglist[@]}" --processes 10  \
	parallel_bundle_adjust "${imglist[@]}" \
		      -o ba/run --save-intermediate-cameras \
		      --overlap-limit 20 \
		      --min-matches 1 \
		      --match-first-to-last \
		      --mapprojected-data "$(printf "prj/%s "  "${prjlist[@]:0:${#imglist[@]}}") ${fulldem}" \
		      --threads 12
#		      --camera-weight 0.01 --rotation-weight 10000 \
#		      --robust-threshold 10 \
#		       --mapprojected-data "$(printf "prj_full/%s "  "${prjlist[@]:0:${#imglist[@]}}") ${fulldem}" \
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
#exit

if true; then
    # align all images to DEM by removing single translational bias for all
    which pc_align
    pc_align --max-displacement 400 --save-transformed-source-points \
         --csv-format '1:lon 2:lat 3:height_above_datum' \
         ${fulldem} ba/run-final_residuals_no_loss_function_pointmap_point_log.csv \
         --compute-translation-only -o ba/run
    # if pc_align fails with "no points to minimize", probably BA went too far: play around with --camera_weight

    # apply ba/transform.txt produced by pc_align to .adjust computed by parallelBA above
    rm -r ba_align
    mkdir -p ba_align
    /bin/cp -fv ba/run* ba_align

    bundle_adjust --skip-matching --num-iterations 0 --force-reuse-match-files \
	--num-passes 1 --initial-transform ba/run-transform.txt \
        --input-adjustments-prefix ba/run "${imglist[@]}" -o ba_align/run
fi

if true; then
    # the .adjust in ba_align can be passed to sfs in next step
    #for f in {A..z}; do mapproject ${fulldem} $f.cub prj/$f.prj.tif; done
    for f in {A..Z}; do mapproject ${fulldem} -tr 10 $f.cal.echo.ba.cub prj_ba_align/${f}_map.tif --bundle-adjust-prefix ba_align/run ; done
    # remove temporary files
    rm -rf ba/sub*
fi
