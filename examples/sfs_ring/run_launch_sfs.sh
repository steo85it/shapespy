#!/usr/bin/env bash

for p in 1 2 3 5 6 8 9 10 14 15 16 18 19 21 22 23 # for step1
do
	nohup python /att/nobackup/sberton2/RING/code/mercury_sp/examples/sfs_ring/launch_sfs.py $p &
	sleep 5s
done
exit 0
