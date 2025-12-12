#!/usr/bin/env bash
#SBATCH --account=j1010
#SBATCH --job-name=sunbin_mos
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
##SBATCH --cpus-per-task=1 #
#SBATCH --exclude=pgda202 #,pgda211,pgda212#,pgda203,pgda204,pgda205,pgda206,pgda207,pgda208,pgda209 #pgda217,pgda218,pgda219,pgda220 #pgda205,pgda206,pgda207,pgda208#,pgda109#,pgda110,pgda111,pgda112,pgda113,pgda114,pgda115 #
##SBATCH --share
##SBATCH --mem=90GB # 
#SBATCH --time=150:00:00

source ~/.bashrc

#module --ignore_cache load symlinks-1.4-gcc-11.1.0-6t7udsh
#module load isis
module load asp/3.4.0

module load python
#source ${NOBACKUP}/RING/ring_env/bin/activate

# CHOOSE THE RIGHT ENV FOR YOU!! (you need 755)
source /explore/nobackup/people/sberton2/RING/ring_env/bin/activate
#source /home/tmckenna/nobackup/sfs_env/bin/activate

#which stereo_gui
#which lronac2isis
which python

reg=${1}
tid=${2}

#for f in {0..6}; do python sunbin_mosaic.py ${reg} ${f}; done
python sunbin_mosaic.py ${reg} ${tid}
#python test_mapproj.py
