
pdir=/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_11/sfs5_sel0_0.1_1e-3/test_bw_albedo/tile_1150_1750_1550_2150/
dem=${pdir}run-DEM-final.tif
dirout=${pdir}photom_e_sfs_alb/
image_name=${1}
camera=/panfs/ccds02/nobackup/people/sberton2/RING/code/sfs_helper/examples/HLS/A3CLS/proc/tile_11
#radf_meas=${pdir}run-${image_name}-final-meas-intensity.tif

# set your base dirs
CAMS_DIR="${camera}"
RADF_DIR="${pdir}"

cam_out=${pdir}cameras-list.txt
img_out=${pdir}images-list.txt
radf_out=${pdir}radf-list.txt

awk -v C="$CAMS_DIR" -v R="$RADF_DIR" -v CAM="$cam_out" -v IMG="$img_out" -v RADF="$radf_out" '
BEGIN {
  camout=CAM; imgout=IMG; radfout=RADF
  # truncate by writing nothing, then close
  printf "" > camout;  close(camout)
  printf "" > imgout;  close(imgout)
  printf "" > radfout; close(radfout)
}
{
  if (match($1, /M[0-9]+[LR]E/)) {
    id = substr($1, RSTART, RLENGTH)
    printf "%s/%s.json\n", C, id >> camout
    printf "%s\n", id           >> imgout
    printf "%s/run-%s-final-meas-intensity.tif\n", R, id >> radfout
  }
}' ${pdir}run-exposures.txt

python get_normalized_reflectance.py --pdir ${pdir} --dem ${dem} --dirout ${dirout} --image_name ${img_out} --camera ${cam_out} --radf_meas ${radf_out}
