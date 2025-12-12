#!/usr/bin/env bash

# Check that exactly one argument was passed
if [ "$#" -ne 1 ]; then
  echo "Usage: $0 <parameter>"
  exit 1
fi

# Grab the first positional parameter
tileid="$1"

source /explore/nobackup/people/sberton2/RING/ring_env/bin/activate
python crop_tif.py "/explore/nobackup/people/sberton2/RING/dems/A3_sites/ldem5mpp_tile_${tileid}.tif" "/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3RED/dems/ldem5mpp_tile_${tileid}.tif" 2500

mkdir /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3RED/proc/
mkdir /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3RED/proc/tile_${tileid}
cd /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3RED/proc/tile_${tileid} || exit

ln -s /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_${tileid}/*.cub /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3RED/proc/tile_${tileid}/.
ln -s /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_${tileid}/*.json /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3RED/proc/tile_${tileid}/.
ln -s /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_${tileid}/ba_align /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3RED/proc/tile_${tileid}/.
ln -s /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_${tileid}/prj /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3RED/proc/tile_${tileid}/.
ln -s /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_${tileid}/filtered_selection_A3CLS_${tileid}.csv /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3RED/proc/tile_${tileid}/filtered_selection_A3RED_${tileid}.csv
ln -s /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_${tileid}/bad_images.csv /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3RED/proc/tile_${tileid}/.
ln -s /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_${tileid}/ba_iter0 /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3RED/proc/tile_${tileid}/.
ln -s /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/root/lnac_A3${tileid}.in /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3RED/root/.
ln -s /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3RED/dems/ldem5mpp_tile_${tileid}.tif /panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3RED/proc/tile_${tileid}/ldem_${tileid}.tif
