#!/bin/bash

set -e

alphas=(0.2)
nodes=(
    4 
    6
    8
    10
    12
    14
)

# small 
for a in "${alphas[@]}"; do
    for n in "${nodes[@]}"; do
        b=$(echo "1 - $a" | bc)

        args=() # Initialize an empty array for arguments
        args+=(-f data/topo-example -n "$n" --parallel 4 2 --spread 2 -a "$a" -b "$b" -t)

        if [ "$n" -lt 20 ]; then
            args+=(--dfs)
        fi
        python3 scheduler/cluster_sched/scheduler.py "${args[@]}"
    done
done

nodes=(
    4 
    6
    8
    10
    12
    32
    64
    128
)

# medium
for a in "${alphas[@]}"; do
    b=$(echo "1 - $a" | bc)
    for n in "${nodes[@]}"; do
        args=() # Initialize an empty array for arguments
        args+=(-f data/topo-1216 -n "$n" --parallel 4 2 --spread 2 -a "$a" -b "$b" -t --drop 0.8)
        
        if [ "$n" -lt 12 ]; then
            args+=(--dfs)
        fi
        python3 scheduler/cluster_sched/scheduler.py "${args[@]}"
    done
done

nodes=(
    4 
    8
    16
    32
    64
    128
    256
    512
)

# large
for a in "${alphas[@]}"; do
    b=$(echo "1 - $a" | bc)
    for n in "${nodes[@]}"; do
        args=() # Initialize an empty array for arguments
        args+=(-f data/topo-1216 -n "$n" --parallel 4 2 --spread 2 -a "$a" -b "$b" -t --drop 0.5)
        python3 scheduler/cluster_sched/scheduler.py "${args[@]}"
    done
done