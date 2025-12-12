#!/bin/bash
#SBATCH --account=j1010
#SBATCH --job-name=LR_SFS
#SBATCH --nodes=1
##SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
##SBATCH --exclude=pgda102,pgda103#,pgda104,pgda105,pgda106#,pgda107,pgda108,pgda109#,pgda110,pgda111,pgda112,pgda113,pgda114,pgda115 #
##SBATCH --share
##SBATCH --mem=30GB

#export PATH=${PATH}:/home/sberton2/.local/opt/StereoPipeline-3.0.0-2021-07-27-x86_64-Linux/bin
#export PATH=${PATH}:/att/nobackup/sberton2/.local/opt/StereoPipeline-3.0.0-2021-07-27-x86_64-Linux/bin
module load asp #/3.0.0
module load isis #/6.0.0

# calling sequence for slurm:
# sbatch doSmoothSweep.sh 0.00025 0.1

l=${1}
w=${2}
#imglist=( ?.cub ) # (${3}) # don't use *, only use 'one char name' .cub 
#echo ${imglist2[@]}
#imglist=( A.cub c.cub C.cub d.cub e.cub f.cub F.cub h.cub H.cub I.cub j.cub k.cub K.cub l.cub L.cub M.cub n.cub o.cub O.cub P.cub q.cub r.cub t.cub T.cub U.cub v.cub x.cub X.cub Y.cub z.cub Z.cub )

# check available images and intersect with good ones
avail_img=(?.cub)
# only process images that were aligned by BA
imglist0=$(more ba/run-final_residuals_no_loss_function_averages.txt | grep cub | awk '$3 >= 500 && $2 < 0.5' | awk '{printf $1"\n"}' | sed -E 's/(.{0,5}).*/\1/')
imglist1=(${imglist0})
#echo ${#imglist1[@]}
#echo ${#avail_img[@]}
# intersection of good and available images
imglist=($(echo ${imglist1[@]} ${avail_img[@]} | sed 's/ /\n/g' | sort | uniq -d))
#echo ${imglist[@]}
#imglist=( p.cub f.cub n.cub ) # p.cub ) # exception for weird tiles
#exit

echo "Processing ${#imglist[@]} images ..."

mkdir sfs_std
cp ba_align/run-?.adjust sfs_std/.

for (( i=1; i<=${#imglist[@]}+2; i+=2 )); do

    echo "Processing SfS with ${#imglist[@]::i} images: ${imglist[@]::i}"

    if [ ${i} == 1 ]; then
	camera_mode=--float-all-cameras
    else
	camera_mode=--float-all-cameras
    fi

    sfs "${imglist[@]::i}" -i DEMfile${w}${l}.tif -o sfs_std/run \
	--reflectance-type 2  --threads 10  \
	--smoothness-weight ${w} --initial-dem-constraint-weight ${l} --max-iterations 50 \
	--coarse-levels 0 --max-coarse-iterations 0 \
	--crop-input-images --blending-dist 1 \
	--camera-position-step-size 10.0 --model-shadows \
	--use-approx-camera-models  \
	--save-sparingly \
        --bundle-adjust-prefix sfs_std/run \
        ${camera_mode} \
        --shadow-threshold 0.001 \
	--robust-threshold 0.01
#        --image-exposures-prefix q/run \
#        --bundle-adjust-prefix ba_align/run \
#  	 --save-dem-with-nodata \

    cp sfs_std/run-DEM-final.tif sfs_std/run${i}-DEM-final.tif

    cp sfs_std/run-DEM-final.tif DEMfile${w}${l}.tif

done

touch doLowResSfs.done
