#!/usr/bin/env bash

for p in {0..24} # 0 1 2 3 4 5 6 7 8 9 10 11 13 14 15 16 17 18 19 20 21 22 23 24 # for step1
do
	nohup python /att/nobackup/sberton2/RING/code/mercury_sp/examples/Mercury_NP/launch_sfs.py $p &
	sleep 5s
done
exit 0
