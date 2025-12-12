#!/bin/bash
#SBATCH --account=j1010
#SBATCH --job-name=ASP_SFS
#SBATCH --nodes=1
##SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --exclude=pgda102,pgda103,pgda104,pgda105#,pgda106,pgda107,pgda108,pgda109
#SBATCH --share
#SBATCH --mem=30GB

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
#imglist=( a.cub b.cub c.cub d.cub )
#s=( 0.002 0.002 0.002 0.002 )

#for w in 2.5 3.0 3.5 #1.6
#do

sfs -i DEMfile1.tif "${imglist[@]}" -o sfs_run${w}${l}/run --reflectance-type 2 \
  --smoothness-weight ${w} --initial-dem-constraint-weight ${l} --max-iterations 15 \
  --float-all-cameras --coarse-levels 0 --max-coarse-iterations 10 \
  --camera-position-step-size 10.0 --use-approx-camera-models --model-shadows 
#  --bundle-adjust-prefix sfs_run/run
#  --float-albedo --albedo-constraint-weight ${wA} 
#  --shadow-thresholds "${s[*]}" \

#done

touch doSweep${w}${l}.done
