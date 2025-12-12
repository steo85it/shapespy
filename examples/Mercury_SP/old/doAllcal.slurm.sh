#!/bin/bash
#SBATCH --account=j1010
#SBATCH --job-name=pre_SfS
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --exclude=pgda102,pgda103
#SBATCH --share
#SBATCH --mem=20GB

module purge
#module load gmt/5.4.2
#module load isis/3.5.2.0
#module load asp/2.7.0
#module load gdal-3.0.0-gcc-7.3.0-nynqnat

# calling sequence for slurm:
# sbatch doAllcal.slurm.sh

./doAllcal.sh



