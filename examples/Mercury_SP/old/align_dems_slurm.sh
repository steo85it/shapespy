#!/usr/bin/env bash

rm runtmp
touch runtmp

for p in {0..25} # for step1 # 0 2 10 12 # for step2 # 
do
	echo python /att/nobackup/sberton2/RING/code/mercury_sp/examples/Mercury_SP/align_dems.py $p >> runtmp
done

/home/sberton2/launchLISTslurm runtmp alignSP 4 99:99:99 10Gb 20 &
wait

rm -f runtmp
