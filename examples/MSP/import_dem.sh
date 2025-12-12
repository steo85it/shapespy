#!/usr/bin/env bash
module load isis
module load asp

# run in proc/subdir
demfile=LDEM_60S_120M

wget http://imbrium.mit.edu/DATA/LOLA_GDR/POLAR/IMG/${demfile}.IMG
wget http://imbrium.mit.edu/DATA/LOLA_GDR/POLAR/IMG/${demfile}.LBL

pds2isis from = ${demfile}.LBL to = ${demfile}.cub
image_calc -c "0.5*var_0" ${demfile}.cub -o ${demfile}_scale.tif
cp -s ${demfile}_scale.tif DEMref.tif