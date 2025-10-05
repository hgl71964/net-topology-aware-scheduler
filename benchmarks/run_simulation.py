import os
import random
import numpy as np
import warnings
import inspect
from time import perf_counter
import yaml

import argparse
import pandas as pd

from cluster_sched.cluster_topo import read_topo, Cluster
from cluster_sched.scheduler import Scheduler
from cluster_sched.predictor import (
    read_data,
    select_col_by,
    Predictor,
    transform_priority,
    transform_and_filter_target,
    categoricalize,
    encode_label,
    filter_cols,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-t',
                        '--topo_file',
                        type=str,
                        default='data/topo-1216',
                        help='Path to the file.')
    parser.add_argument(
        '-j',
        type=str,
        default='cluster_data/dataset/',
    )
    parser.add_argument('-m',
                        '--model_path',
                        type=str,
                        #default='lgb_cache',
                        default=None,
                        help='Path to the file.')
    parser.add_argument(
        '-c',
        '--configs',
        type=str,
        default='benchmarks/configs.yaml',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=0,
    )
    parser.add_argument('-q', type=float, default=0.86)
    parser.add_argument('--interval', type=int, default=None)
    return parser.parse_args()


def transform_duration_seconds(df):

    def f(val):
        try:
            v = float(val)
        except:
            v = -1
        return v

    df['duration_second'] = df['duration_second'].apply(f)
    df = df[df['duration_second'] >= 0]
    return df


def transform_time(df):
    # def f(val):
    #     return datetime.strptime(val, '%Y-%m-%d %H:%M:%S')
    # df['time'] = df['time'].apply(f)
    df['time'] = pd.to_datetime(df['time'])
    return df


def read_scheduler_configs(file_path):
    with open(file_path, 'r') as file:
        configs = yaml.safe_load(file)
    return configs


def truncate_time(df, st, et):
    if st is not None:
        df = df[df['time'] >= st]
    if et is not None:
        df = df[df['time'] <= et]
    return df


def main():
    args = parse_args()
    np.random.seed(args.seed)
    warnings.filterwarnings("ignore", category=FutureWarning)
    jobs = read_data(args.j)
    configs = read_scheduler_configs(args.configs)

    # transform df
    jobs = select_col_by(jobs, 'status', 'finished')
    jobs = transform_priority(jobs)
    jobs = transform_and_filter_target(jobs, args.q, args.interval)
    jobs = encode_label(jobs)
    jobs = categoricalize(jobs)
    jobs = transform_time(jobs)
    jobs = transform_duration_seconds(jobs)
    jobs = truncate_time(
        jobs,
        configs['cluster']['start_time'],
        configs['cluster']['end_time'],
    )
    jobs.reset_index(drop=True, inplace=True)

    # make feat
    feats = filter_cols(jobs)
    print(f'features: {feats.columns}')

    # add debug utils
    jobs['sched_time'] = 0

    # prepare
    X = feats.drop('duration_second', axis=1).drop('target', axis=1)
    # X = encode_label(X, load_path='lgb_cache/onehot_encoder.pkl')
    #X = X.to_numpy()

    cluster = Cluster(args.topo_file, {})
    predictor = Predictor(args.model_path)
    scheduler = Scheduler(jobs, X, cluster, predictor, configs)
    scheduler.run('gpu_pack')


if __name__ == "__main__":
    main()
