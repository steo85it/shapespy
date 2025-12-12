 #!/bin/bash
#
#

USAGE="USAGE: download_IMG.sh -t TARGET_DIR"
while [ $# -ge 1 ]; do
    case $1 in 
    -t)    shift; $TARGET=$1 ;;
    -*)    echo $USAGE; exit 1 ;;
    esac
    shift
done

CURRENTDIR=`pwd`
if [ "$TARGET" != "" ]; then
    cd $TARGET
fi

wget -nd https://pdsimage.wr.usgs.gov/Missions/Lunar_Reconnaissance_Orbiter/LROC/EDR/LROLRC_0004/DATA/MAP/2010226/NAC/M136465172LE.IMG
wget -nd https://pdsimage.wr.usgs.gov/Missions/Lunar_Reconnaissance_Orbiter/LROC/EDR/LROLRC_0027/DATA/ESM2/2016094/NAC/M1214331442RE.IMG


cd $CURRENTDIR
