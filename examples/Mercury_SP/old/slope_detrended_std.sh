#!/bin/bash
#SBATCH --account=j1010
#SBATCH --job-name=msp_rough
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --exclude=pgda202,pgda203,pgda204,pgda205,pgda206,pgda207
##SBATCH --share
#SBATCH --mem=40GB

module purge
module load py/python
source /adapt/nobackup/people/sberton2/RING/ring_env/bin/activate

python slope_detrended_std.py ${1}



