#!/bin/bash
#SBATCH --account=j1010
#SBATCH --job-name=par_SfS
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --exclude=pgda102,pgda103,pgda104,pgda105,pgda106,pgda107,pgda108
#SBATCH --share
#SBATCH --mem=30GB

module purge
#module load gmt/5.4.2
#module load isis/3.5.2.0
#module load asp/2.7.0
#module load gdal-3.0.0-gcc-7.3.0-nynqnat

# calling sequence for slurm:
# sbatch doAllcal.slurm.sh

./doParSfs.sh 1e-06 2.5



