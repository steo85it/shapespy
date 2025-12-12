

fil=`cut -f 1 mdis_0.in`
for f in $fil; do echo wget -nd http://pdsimage.wr.usgs.gov/Missions/MESSENGER/MSGRMDS_1001/DATA/*/$f; done
