#!/bin/bash
#SBATCH --account=j1010
#SBATCH --job-name=ASP_PSFS
#SBATCH --nodes=1
##SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --exclude=pgda102,pgda103,pgda104,pgda105,pgda106#,pgda107,pgda108,pgda109#,pgda110,pgda111,pgda112,pgda113,pgda114,pgda115 #
#SBATCH --share
##SBATCH --mem=30GB

module purge
module load isis/6.0.0
module load asp/3.0.0
#export PATH=${PATH}:/att/nobackup/sberton2/.local/opt/StereoPipeline-3.0.0-2021-07-27-x86_64-Linux/bin

# calling sequence for slurm:
# sbatch doSmoothSweep.sh 0.00025 0.1

l=${1}
w=${2}
#imglist=( ?.cub ) # (${3}) # don't use *, only use 'one char name' .cub 
#lowres_mpp=1000
#imglist=( A.cub c.cub C.cub d.cub e.cub f.cub F.cub h.cub H.cub I.cub j.cub k.cub K.cub l.cub L.cub M.cub n.cub o.cub O.cub P.cub q.cub r.cub t.cub T.cub U.cub v.cub x.cub X.cub Y.cub z.cub Z.cub )
#imglist1=$(more ba/run-final_residuals_no_loss_function_averages.txt | grep cub | awk '$3 != 0' | awk '{printf $1"\n"}' | sed -E 's/(.{0,5}).*/\1/')
#imglist=(${imglist1})
# check available images and intersect with good ones
avail_img=(?.cub)
# only process images that were aligned by BA
imglist0=$(more ba/run-final_residuals_no_loss_function_averages.txt | grep cub | awk '$3 >= 500 && $2 < 0.5' | awk '{printf $1"\n"}' | sed -E 's/(.{0,5}).*/\1/')
imglist1=(${imglist0})
echo ${imglist1[@]}
echo ${avail_img[@]}
# intersection of good and available images
imglist=($(echo ${imglist1[@]} ${avail_img[@]} | sed 's/ /\n/g' | sort | uniq -d))
echo ${imglist[@]}

parallel_sfs -i DEMfile${w}${l}.tif "${imglist[@]}" -o sfs_par_${w}${l}/run${#imglist[@]} --reflectance-type 2 \
  --smoothness-weight ${w} --initial-dem-constraint-weight ${l} \
  --max-iterations 50 \
  --model-shadows \
  --use-approx-camera-models \
  --bundle-adjust-prefix sfs_500/run \
  --save-dem-with-nodata \
  --image-exposures-prefix sfs_500/run \
  --crop-input-images --blending-dist 10 --min-blend-size 100 \
  --num-processes 10 \
  --suppress-output \
  --shadow-threshold 0.001 \
  --save-sparingly

#  --tile-size 450 \
#   --blending-dist 10 --min-blend-size 100 \
#  --robust-threshold 0.05 \
#  --save-sparingly
# --camera-position-step-size 10.0 
#  --tile-size 200 --padding 50 --num-processes 8 \
#  --coarse-levels 2 --max-coarse-iterations 5 \
# --shadow-thresholds "${s}" \
# --bundle-adjust-prefix ba_align/run \

touch doParSweep${w}${l}.done
