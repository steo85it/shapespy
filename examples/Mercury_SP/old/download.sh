#!/bin/bash
#
# Pull UPC Query results generated on 20211014
# questions: mbailen@usgs.gov
#

USAGE="USAGE: upcget-20211014.sh -t TARGET_DIR"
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

wget -nd http://pdsimage.wr.usgs.gov/Missions/MESSENGER/MSGRMDS_1001/DATA/2011_089/EN0209943742M.IMG
wget -nd http://pdsimage.wr.usgs.gov/Missions/MESSENGER/MSGRMDS_1001/DATA/2012_235/EN0254144265M.IMG
wget -nd http://pdsimage.wr.usgs.gov/Missions/MESSENGER/MSGRMDS_1001/DATA/2015_051/EN1066760278M.IMG




cd $CURRENTDIR
