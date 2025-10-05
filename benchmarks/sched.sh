#!/bin/bash

set -e

alphas=(0.2 0.5 0.8)

# small 
for a in "${alphas[@]}"; do
    b=$(echo "1 - $a" | bc)
    # python3 scheduler/cluster_sched/scheduler.py \
    # -f data/topo-example \
    # -n 12 \
    # --parallel 4 2 \
    # --spread 2 \
    # -a $a \
    # -b $b 

    python3 scheduler/cluster_sched/scheduler.py \
    -f data/topo-example \
    -n 12 \
    --parallel 4 2 \
    --spread 2 \
    -a $a \
    -b $b \
    -t
done

# medium
for a in "${alphas[@]}"; do
    b=$(echo "1 - $a" | bc)

    # python3 scheduler/cluster_sched/scheduler.py \
    # -f data/topo-1216 \
    # -n 96 \
    # --parallel 4 8 \
    # --spread 2 \
    # --drop $d \
    # -a $a \
    # -b $b 

    python3 scheduler/cluster_sched/scheduler.py \
    -f data/topo-1216 \
    -n 96 \
    --parallel 4 8 \
    --spread 2 \
    --drop 0.8 \
    -a $a \
    -b $b \
    -t 
done


# big
for a in "${alphas[@]}"; do
    echo "Alpha: $a, Beta: $b, Drop: $d:"

    b=$(echo "1 - $a" | bc)
    # python3 scheduler/cluster_sched/scheduler.py \
    # -f data/topo-1216 \
    # -n 400 \
    # --parallel 8 8 \
    # --spread 2 \
    # --drop 0.5 \
    # -a $a \
    # -b $b 

    python3 scheduler/cluster_sched/scheduler.py \
    -f data/topo-1216 \
    -n 368 \
    --parallel 8 8 \
    --spread 2 \
    --drop 0.5 \
    -a $a \
    -b $b \
    -t 
done