Efficient Pre-Training of LLMs via Topology-Aware Communication Alignment on More Than 9600 GPUs

# build 

pip install networkx matplotlib pandas ortools scikit-learn

pip install -e scheduler/

# use

python3 scheduler/cluster_sched/scheduler.py -f data/topo-example --parallel 4 2 -n 12 -t

python3 scheduler/cluster_sched/scheduler.py -f data/topo-1216 --parallel 4 8 -n 96 --drop 0.8 -a 0.8  -t

python3 scheduler/cluster_sched/scheduler.py -f data/topo-1216 --parallel 8 8 -n 368 --drop 0.5 -a 0.8  -t