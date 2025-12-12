#!/bin/bash
#SBATCH --account=j1010
#SBATCH --job-name=ASP_SFS
#SBATCH --nodes=1
##SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --exclude=pgda102,pgda103,pgda104,pgda105,pgda106#,pgda107,pgda108,pgda109#,pgda110,pgda111,pgda112,pgda113,pgda114,pgda115 #
#SBATCH --share
##SBATCH --mem=30GB

module purge
module load gmt/5.4.2
module load isis/3.5.2.0
module load asp/2.7.0
module load gdal-3.0.0-gcc-7.3.0-nynqnat

# calling sequence for slurm:
# sbatch doSmoothSweep.sh 0.00025 0.1

l=${1}
w=${2}
imglist=( ?.cub ) # don't use *, only use 'one char name' .cub 
#echo ${imglist[*]}
#echo ${#imglist[@]}
prjlist=( ?.prj.tif DEMfile${w}${l}.tif )
#echo ${prjlist[@]}

#echo \'$(printf "%s "  "${prjlist[@]}"  | xargs)\'
#exit
# normal stuff to do
s=$(printf "%0.s0.002 " $(seq 1 ${#imglist[@]}) | xargs) # repeat same value as many times as there are images available

# trick to assign different threshold to long exp
#delete=(O.cub P.cub Q.cub)
#for del in ${delete[@]}
#do
#    tmp=(${imglist[@]/$del})
#done
#echo ${tmp[@]} ${delete[@]}
#imglist=()
#imglist=("${tmp[@]}" "${delete[@]}")
#echo ${imglist[@]}
#echo ${#imglist[@]}

#s=$(printf "%0.s0.002 " $(seq 1 $((${#imglist[@]}-3))) | xargs) # repeat same value as many times as there are images available
#s_le=$(printf "%0.s0.0004 " $(seq 1 3) | xargs)
#s=$(echo ${s} ${s_le})
# end of trick

#imglist=( C.cub h.cub ) #c.cub d.cub )
#echo ${s}
#echo "${#s[@]}"
#echo ${prjlist[@]}
#for w in 2.5 3.0 3.5 #1.6
#do

#cp -s DEMfile1.tif DEMfile${w}${l}.tif
# update nodata for sfs to be happy
gdal_translate DEMfile${w}${l}.tif -a_nodata -3.40282e+38 DEMfile${w}${l}_.tif
mv DEMfile${w}${l}_.tif DEMfile${w}${l}.tif

parallel_bundle_adjust --processes 8 --ip-per-tile 10000 --overlap-limit 30 --num-iterations 500 \
		       --num-passes 5 --min-matches 1 "${imglist[@]}"  \
		       --mapprojected-data "$(printf "%s "  "${prjlist[@]:0:${#imglist[@]}}") DEMfile${w}${l}.tif" \
		       -o ba/run \
#\'$(printf "%s "  "${prjlist[@]}"  | xargs)\' \
		       #		       --semi-major-axis 2440000. --semi-minor-axis 2440000. \		       

#geodiff --absolute \
#	--csv-format '1:lon 2:lat 3:height_above_datum' DEMfile1.tif \
#	ba_align_ref/run-final_residuals_no_loss_function_pointmap_point_log.csv \
#	-o ba/run

pc_align --max-displacement 5000 --save-transformed-source-points \
	 --csv-format '1:lon 2:lat 3:height_above_datum' \
	 DEMfile${w}${l}.tif ba/run-final_residuals_no_loss_function_pointmap_point_log.csv \
	 -o ba/run --highest-accuracy --max-num-reference-points 10000000 --outlier-ratio 0.5 \
	 --compute-translation-only \

rm -r ba_align
mkdir -p ba_align
cp -fv ba/run* ba_align
bundle_adjust --skip-matching --num-iterations 0 --force-reuse-match-files \
	      --num-passes 1 --initial-transform ba/run-transform.txt \
	      --input-adjustments-prefix ba/run "${imglist[@]}" -o ba_align/run

touch doBunAdj${w}${l}.done

exit

#parallel_sfs -i DEMfile${w}${l}.tif "${imglist[@]}" -o sfs_run${w}${l}/run${#imglist[@]} --reflectance-type 2 \
#  --smoothness-weight ${w} --initial-dem-constraint-weight ${l} --max-iterations 20 \
#  --float-all-cameras --coarse-levels 2 --max-coarse-iterations 30 \
#  --camera-position-step-size 10.0 --model-shadows \
#  --use-approx-camera-models --shadow-thresholds "${s}" \
#  --bundle-adjust-prefix ba_align/run --crop-input-images --blending-dist 10 --min-blend-size 100 --save-sparingly \
#  --save-dem-with-nodata

#sfs -i DEMfile${w}${l}.tif "${imglist[@]}" -o sfs_run${w}${l}/run${#imglist[@]} --threads 8 --reflectance-type 2 \
#  --smoothness-weight ${w} --initial-dem-constraint-weight ${l} --max-iterations 15 \
#  --float-all-cameras --coarse-levels 2 --max-coarse-iterations 20 \
#  --camera-position-step-size 10.0 --model-shadows \
#  --use-approx-camera-models --shadow-thresholds "${s}" \
#  --save-dem-with-nodata \
#  --fix-dem
# --float-all-cameras
#  --bundle-adjust-prefix sfs_run/run
#  --float-albedo --albedo-constraint-weight ${wA} 

  #done

#touch doSweep${w}${l}.done
