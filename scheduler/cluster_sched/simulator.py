import os
import inspect
from time import perf_counter
import yaml

import os
import argparse

from sched.cluster_topo import read_topo, Cluster
from sched.scheduler import Scheduler
from sched.utils import parse_trace, Job


def parse_args():
    parser = argparse.ArgumentParser(description='Process some integers.')
    parser.add_argument('-t',
                        '--topo_file',
                        type=str,
                        default=None,
                        help='Path to the file.')
    parser.add_argument('-j',
                        '--job_file',
                        type=str,
                        default=None,
                        help='Path to the file.')
    parser.add_argument(
        '-c',
        '--configs',
        type=str,
        default=None,
    )
    return parser.parse_args()


def read_scheduler_configs(file_path):
    with open(file_path, 'r') as file:
        configs = yaml.safe_load(file)
    return configs


def read_job(job_file):
    jobs = {}
    df = parse_trace(job_file)
    for index, row in df.iterrows():
        job_id = row['trial_id']
        start_time = row['start_time']
        duration = row['duration']
        request_gpus = row['request_gpus']

        jobs[job_id] = Job(
            job_id,
            start_time,
            duration,
            request_gpus,
        )
    return jobs


def main():
    args = parse_args()
    jobs = read_job(args.job_file)

    configs = read_scheduler_configs(args.configs)

    cluster = Cluster(args.topo_file)
    scheduler = Scheduler(jobs, cluster, configs)

    # schedule loop
    while True:

        break


if __name__ == "__main__":
    main()
