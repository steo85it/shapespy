#!/bin/bash
#SBATCH --account=j1010
#SBATCH --job-name=par_sfs
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --exclude=pgda102,pgda103,pgda104,pgda105#,pgda106,pgda107,pgda108
#SBATCH --share
#SBATCH --mem=50GB

module purge
#module load gmt/5.4.2
#module load isis/3.5.2.0
#module load asp/2.7.0
#module load gdal-3.0.0-gcc-7.3.0-nynqnat

# calling sequence for slurm:
# sbatch doAllcal.slurm.sh
# or, for multiple calls from SPX_sfs dir:
# for f in tile_{3,4,5,6,7,8,9,11,12,13,17,20,22,23,24}; do cd $f; sbatch doParSfs.sh 1e-06 2.5; cd /att/nobackup/sberton2/RING/proc/SP75_sfs/ ; done

#./doParSfs.sh 0 0
./doParSfs.sh 1e-06 2.5
#./doParHgtErr.sh 1e-06 2.5



