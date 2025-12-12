#! /bin/bash
#SBATCH --account=j1010
#SBATCH --job-name=align_sfs
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4 #${THREADSALIGN}
#SBATCH --exclude=pgda102,pgda103
#SBATCH --share
#SBATCH --mem=10GB

#source /Volumes/disk1/jbnicholas/usr/Modules/default/init/bash
#module load isis/3 
module load asp/2.7.0

THREADSALIGN=${1:?"give number of threads!"}
MAXDISPALIGN=${2:?"give maximum expected displacement!"}
#IDMDIS=${3:?"give MDIS ID!"}

#MLADATA="/Volumes/disk2/mazarico/MLA/data/ultimateXYZcloud/elevation/ap*.d"
MLADATA="/att/nobackup/emazaric/ASP/MDIS_slurm/allMLApoints.xyz"
#BIFLAG="bi3"
w=${3}
l=${4}
PREFIX='pc_align_MLA/'${w}${l}

date

# prepare mladata_latlonrad.csv
#if test -r mladata_latlonrad.csv; then
#  echo "mladata_latlonrad.csv already exists!"
#else
#  echo "creating mladata_latlonrad.csv ..."
#  /att/nobackup/emazaric/ASP/MDIS_slurm/convert2sph stereo-PC-center.txt  | awk '{ printf "gmtselect -'${BIFLAG}' '${MLADATA}' -R%3.3f/%3.3f/%3.3f/%3.3f | awk \047{ print $2, $1, $3*1000.0 }\047 > mladata_latlonrad.csv \n", $1-1, $1+1, $2-1, $2+1 }' | sh
#fi

#pc_align --threads ${THREADSALIGN} --max-displacement ${MAXDISPALIGN}  --save-transformed-source-points sfs_run2.50.0001/run-DEM-final.tif  DEMfile1.tif -o pc_align_res5/tile-align-PC --semi-major-axis 2440000.0 --semi-minor-axis 2440000.0 --save-inv-trans
pc_align --threads ${THREADSALIGN} --max-displacement ${MAXDISPALIGN}  --save-transformed-source-points sfs_run${w}${l}/run-DEM-final.tif mladata_latlonrad.csv -o ${PREFIX} --semi-major-axis 2440000.0 --semi-minor-axis 2440000.0 --save-inv-trans
# sfs_run2.50.0001/run-DEM-final.tif
#--csv-format '1:lat 2:lon 3:radius_m'

# --initial-transform-from-hillshading 'rigid' --hillshade-options '--azimuth 90 --elevation 20'
#pc_align --threads ${THREADSALIGN} --max-displacement ${MAXDISPALIGN} stereo-PC.tif mladata_latlonrad.csv -o stereo-alignedMLA-PC --semi-major-axis 2440000.0 --semi-minor-axis 2440000.0 --save-inv-trans

mv ${PREFIX}-trans_reference.tif ${PREFIX}-alignedMLA.tif

point2dem ${PREFIX}-alignedMLA.tif --semi-major-axis 2440000.0 --semi-minor-axis 2440000.0

touch doalign${w}${l}.done

date

