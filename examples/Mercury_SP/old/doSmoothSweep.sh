#!/bin/bash
#SBATCH --account=j1010
#SBATCH --job-name=ASP_SFS
#SBATCH --nodes=1
##SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --exclude=pgda102,pgda103,pgda104#,pgda105,pgda106#,pgda107,pgda108,pgda109#,pgda110,pgda111,pgda112,pgda113,pgda114,pgda115 #
#SBATCH --share
##SBATCH --mem=30GB

module purge
module load gmt/5.4.2
module load isis/3.5.2.0
#module load asp/2.7.0
module load gdal-3.0.0-gcc-7.3.0-nynqnat
export PATH=${PATH}:/att/nobackup/sberton2/.local/opt/StereoPipeline-3.0.0-2021-07-27-x86_64-Linux/bin

# calling sequence for slurm:
# sbatch doSmoothSweep.sh 0.00025 0.1

l=${1}
w=${2}
imglist=(${3}) #( ?.cub ) #  don't use *, only use 'one char name' .cub 
#echo ${imglist[*]}
#echo ${#imglist[@]}

# normal stuff to do
#s=$(printf "%0.s0.0001 " $(seq 1 ${#imglist[@]}) | xargs) # repeat same value as many times as there are images available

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

gdal_translate DEMfile1.tif -a_nodata -3.40282e+38 DEMfile${w}${l}_.tif
mv DEMfile${w}${l}_.tif DEMfile${w}${l}.tif

#for w in 2.5 3.0 3.5 #1.6
#do

sfs -i DEMfile${w}${l}.tif "${imglist[@]}" -o sfs_run${w}${l}/run${#imglist[@]} --threads 8 --reflectance-type 2 \
  --smoothness-weight ${w} --initial-dem-constraint-weight ${l} --max-iterations 50 \
  --float-all-cameras --coarse-levels 2 --max-coarse-iterations 20 \
  --camera-position-step-size 10.0 --model-shadows \
  --use-approx-camera-models \
  --robust-threshold 0.01
 # --shadow-thresholds "${s}" \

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

touch doSweep${w}${l}.done
