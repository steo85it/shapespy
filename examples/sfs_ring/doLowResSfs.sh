#!/bin/bash
#SBATCH --account=j1010
#SBATCH --job-name=ASP_SFS
#SBATCH --nodes=1
##SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --exclude=pgda102,pgda103#,pgda104,pgda105,pgda106#,pgda107,pgda108,pgda109#,pgda110,pgda111,pgda112,pgda113,pgda114,pgda115 #
#SBATCH --share
##SBATCH --mem=30GB

#export PATH=${PATH}:/home/sberton2/.local/opt/StereoPipeline-3.0.0-2021-07-27-x86_64-Linux/bin
export PATH=${PATH}:/att/nobackup/sberton2/.local/opt/StereoPipeline-3.0.0-2021-07-27-x86_64-Linux/bin

# calling sequence for slurm:
# sbatch doSmoothSweep.sh 0.00025 0.1

l=${1}
w=${2}
#imglist=( ?.cub ) # (${3}) # don't use *, only use 'one char name' .cub 
#echo ${imglist2[@]}
#imglist=( A.cub c.cub C.cub d.cub e.cub f.cub F.cub h.cub H.cub I.cub j.cub k.cub K.cub l.cub L.cub M.cub n.cub o.cub O.cub P.cub q.cub r.cub t.cub T.cub U.cub v.cub x.cub X.cub Y.cub z.cub Z.cub )

# only process images that were aligned by BA
imglist1=$(more ba/run-final_residuals_no_loss_function_averages.txt | grep cub | awk '$3 >= 50' | awk '{printf $1"\n"}' | sed -E 's/(.{0,5}).*/\1/')
imglist=(${imglist1})
#imglist=( ?.cub ) # exception for weird tiles

echo "Processing ${#imglist[@]} images ..."

sfs "${imglist[@]}" -i DEMfile${w}${l}.tif -o sfs_std/run \
	--reflectance-type 2  --threads 10  \
	--smoothness-weight ${w} --initial-dem-constraint-weight ${l} --max-iterations 50 \
	--coarse-levels 0 --max-coarse-iterations 0 \
	--camera-position-step-size 20.0 --model-shadows \
	--use-approx-camera-models  \
	--save-sparingly \
        --bundle-adjust-prefix ba_align/run \
        --float-all-cameras \
#        --image-exposures-prefix q/run \
#        --bundle-adjust-prefix ba_align/run \
#  	 --save-dem-with-nodata \

touch doLowResSfs.done
