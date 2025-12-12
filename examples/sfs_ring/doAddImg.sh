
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

wget -nd http://pdsimage.wr.usgs.gov/Missions/MESSENGER/MSGRMDS_1001/DATA/2011_328/EN0230625005M.IMG
wget -nd http://pdsimage.wr.usgs.gov/Missions/MESSENGER/MSGRMDS_1001/DATA/2011_340/EN0231617242M.IMG
wget -nd http://pdsimage.wr.usgs.gov/Missions/MESSENGER/MSGRMDS_1001/DATA/2011_328/EN0230666197M.IMG
wget -nd http://pdsimage.wr.usgs.gov/Missions/MESSENGER/MSGRMDS_1001/DATA/2011_330/EN0230839161M.IMG




cd $CURRENTDIR

# reorganize stuff
mv old oldold

mkdir old
mv ba* old/.
mv prj_* old/.
mv sfs_* old/.
mv align* old/.
rm *.cub *.mpp

mv DEMfile_out.tif old/.
