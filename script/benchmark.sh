#!/bin/bash

#compilation
gcc -O3 -march=native -fopenmp ../src/count.c -o triangle_counting

#check binding
export OMP_PROC_BIND=true
export OMP_PLACES=cores

#header csv
echo "dataset,threads,schedule,algorithm,run,time_s" > ../results/raw_timings.csv

#config list -> all the datasets, number of threads, scheduling policies needed for the examples
#they will be chosen by passing them tot the c file or by setting them as environment variables
DATASETS=("../datasets/Amazon0601_converted.txt" "../datasets/CA-AstroPh_converted.txt" "../datasets/facebook_combined_converted.txt" "../datasets/p2p-Gnutella04_converted.txt" "../datasets/web-NotreDame_modif.txt" "../datasets/com-lj.txt")
THREADS=(1 2 4 8 16 32 64)
SCHEDULES=("static" "dynamic,1" "dynamic,2" "dynamic,8"  "dynamic,64" "guided");

#exe cicle
for graph in "${DATASETS[@]}"; do
	for sched in "${SCHEDULES[@]}"; do
		#set the schedule
		export OMP_SCHEDULE="$sched"

		for t in "${THREADS[@]}"; do
			#set the number of threads
			export OMP_NUM_THREADS="$t"
			#just for debug
			echo "Running: $graph | Threads: $t | Schedule: $sched"

			#run
			./triangle_counting "$graph" "$sched"
		done
	done
done
#remove the triangle counting file
rm triangle_counting
#change the ',' in the schedule name to '_' to avoid problems during the reading
sed -i 's/dynamic,\([0-9]\+\)/dynamic_\1/g' ../results/raw_timings.csv
#debug notification -> end of the program
echo "Benchmark completed! Data saved into raw_timings.csv"
