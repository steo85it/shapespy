#!/bin/bash
#SBATCH --account=j1010
#SBATCH --job-name=post_SfS
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --exclude=pgda102,pgda103
#SBATCH --share
#SBATCH --mem=10GB

module purge
module load gdal-3.2.0-gcc-9.3.0-wgfxgcy # it has the png support needed for the movie... if not working, place directly inside summaryPlot.sh
#module load gmt/5.4.2
#module load isis/3.5.2.0
#module load asp/2.7.0
#module load gdal-3.0.0-gcc-7.3.0-nynqnat

# calling sequence for slurm:
# sbatch summaryPlot.slurm.sh w l

./summaryPlots.sh ${1} ${2} ${3}



