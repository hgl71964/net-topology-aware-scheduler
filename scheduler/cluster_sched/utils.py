import os

import numpy as np
import pandas as pd
from dataclasses import dataclass, field

from pandas import Timestamp

import logging


class ColorFormatter(logging.Formatter):

    grey = "\x1b[38;20m"
    yellow = "\x1b[33;20m"
    green = "\x1b[1;32m"
    purple = "\x1b[1;35m"
    blue = "\x1b[1;34m"
    red = "\x1b[31;20m"
    bold_red = "\x1b[31;1m"
    reset = "\x1b[0m"
    # fformat = "%(asctime)s - %(name)s - %(levelname)s - %(message)s (%(filename)s:%(lineno)d)"
    #fformat = "%(asctime)s - %(levelname)s - %(message)s (%(filename)s:%(lineno)d)"
    fformat = "%(message)s"

    FORMATS = {
        logging.DEBUG: blue + fformat + reset,
        logging.INFO: green + fformat + reset,
        logging.WARNING: yellow + fformat + reset,
        logging.ERROR: red + fformat + reset,
        logging.CRITICAL: bold_red + fformat + reset
    }

    def format(self, record):
        log_fmt = self.FORMATS.get(record.levelno)
        formatter = logging.Formatter(log_fmt)
        return formatter.format(record)


def get_logger(name: str):
    logger = logging.getLogger(name)
    logger.setLevel(
        logging.INFO)  # CRITICAL, ERROR, WARNING, INFO, DEBUG, NOTSET
    handler = logging.StreamHandler()
    handler.setFormatter(ColorFormatter())
    logger.addHandler(handler)
    logger.propagate = False
    return logger


@dataclass
class SchedulingOutput:
    algo: str
    allocation: list[int] = field(default_factory=list)
    time: int = 0  # in seconds


class DictDotAccessor:

    def __init__(self, dictionary):
        for key, value in dictionary.items():
            if isinstance(value, dict):
                setattr(self, key, DictDotAccessor(value))
            else:
                setattr(self, key, value)


def request_gpu_to_nodes(n_gpus, gpu_per_node):
    nodes = n_gpus // gpu_per_node
    residule = (n_gpus % gpu_per_node == 0)
    if residule:
        nodes += 1
    if nodes == 0:
        nodes = 1
    return nodes


def get_score(
    nodes: int,
    n_row: int,
    n_col: int,
    topo: dict[str, list[int]],
    scheduling_output: SchedulingOutput,
    verbose: bool,
):
    algo = scheduling_output.algo
    if algo == 'dfs':
        row_major_row, row_major_col, row_major_grid, col_major_row, col_major_col, col_major_grid = scheduling_output.allocation
        return (
            row_major_row,
            row_major_col,
            scheduling_output.time,
        )
    elif algo == 'mip_dp' or algo == 'dual_mip' or algo == 'mip_pp' or algo == 'dual_mip_heuristic':
        dp_group, pp_group = scheduling_output.allocation

    elif algo == 'random_fit' or algo == 'best_fit' or algo == 'gpu_pack' or algo == 'graph_mapping':
        allocation = scheduling_output.allocation
        assert len(allocation) == nodes, f'{len(allocation)}!= {nodes}'

        # sort based on switch idx; node_idx -> switch_idx
        sorted_nodes = sorted(allocation)

        # NOTE: dp_group, pp_group: group id -> list of switches for each node
        dp_group = {}
        dp_cnt = 0
        switchs = []
        for switch in sorted_nodes:
            dp_cnt += 1
            switchs.append(switch)

            if dp_cnt == n_row:
                dp_group[len(dp_group)] = switchs
                dp_cnt = 0
                switchs = []

        pp_group = {}
        for row_id in range(n_row):
            start_node = sorted_nodes[row_id]
            switchs_collector = [start_node]
            start_id = n_row + row_id
            while start_id < len(sorted_nodes):
                switchs_collector.append(sorted_nodes[start_id])
                start_id += n_row
            pp_group[row_id] = switchs_collector

    else:
        raise RuntimeError(f'invalid algo: {algo}')

    unique_switchs = set()
    for idx, switch in dp_group.items():
        for s in switch:
            unique_switchs.add(s)
    for idx, switch in pp_group.items():
        for s in switch:
            unique_switchs.add(s)

    if verbose:
        print(f'unique_switchs: {len(unique_switchs)}')
        print(f'dp_group: ({len(dp_group)})')
        for idx, switch in dp_group.items():
            print(f'{idx}: {len(set(switch))}')
        print()
        print(f'pp_group: ({len(pp_group)})')
        for idx, switch in pp_group.items():
            print(f'{idx}: {len(set(switch))}')
        print()

    return (
        max([len(set(v)) for k, v in dp_group.items()]),
        max([len(set(v)) for k, v in pp_group.items()]),
        scheduling_output.time,
    )


def linear_interpolate(data, num_points):
    if len(data) < 2:
        raise ValueError("Need at least two data points to interpolate.")
    return np.linspace(data[0], data[1], num_points)


def exponential_decay_interpolate(data, target_length=100, decay_factor=3.0):
    from scipy import interpolate
    """
    Interpolate an array with exponential decay pattern (faster initially, then slower)
    while preserving original data points.
    
    Parameters:
    data (list or array): Original data array
    target_length (int): Desired length of interpolated array (default: 100)
    decay_factor (float): Controls the decay curve (higher = more exponential, default: 2.0)
    
    Returns:
    numpy.ndarray: Interpolated array with exponential decay pattern
    """
    data = np.array(data)
    n_original = len(data)
    
    # Create non-linear spacing using exponential function
    # This creates faster decay initially, then slower
    linear_space = np.linspace(0, 1, target_length)
    
    # Apply exponential transformation for decay pattern
    # Using (1 - exp(-decay_factor * x)) / (1 - exp(-decay_factor))
    exponential_space = (1 - np.exp(-decay_factor * linear_space)) / (1 - np.exp(-decay_factor))
    
    # Scale to target indices
    target_indices = exponential_space * (target_length - 1)
    
    # Original data indices (linear spacing)
    original_indices = np.linspace(0, target_length - 1, n_original)
    
    # Use scipy's interpolation for smoother results
    interpolator = interpolate.interp1d(original_indices, data, kind='linear')
    interpolated_data = interpolator(target_indices)
    
    return interpolated_data


def score2throughput(scores, a, b, n):
    print('estimated throughput: ')
    h100_tensor_score = 989 # tflops
    mfu = 0.2
    penalty = 0.1
    theoretical_max = n*8*h100_tensor_score*mfu*penalty/1000
    print(f'theoretical max (Pflops): {theoretical_max}')

    # ar = [174.18, 173.9, 174.08, 173.94, 173.21]
    # ag = [174.74, 173.1, 173.59, 151.72, 150.96]
    # rs = [172.07, 169.18, 169.46, 165.78, 165.12]

    ag = [174.74, 150.96]
    norm_ag = [i/ag[0] for i in ag]
    # rs = [172.07, 165.12]
    # norm_rs = [i/rs[0] for i in rs]
    sr = [14.86, 6.47]
    norm_sr = [i/sr[0] for i in sr]
    s1, s2, _ = scores

    # decay factor from communication factors
    # f = [(i+j+z)/(norm_ag[0]+norm_rs[0]+norm_sr[0]) for i,j,z in zip(norm_ag, norm_rs, norm_sr)]
    f = [(i+z)/(norm_ag[0]+norm_sr[0]) for i,z in zip(norm_ag, norm_sr)]
    # ff = linear_interpolate(f,150)
    ff = exponential_decay_interpolate(f,150, 5)
    # print(f)
    # print(ff)


    est_throughput = b * theoretical_max * ff[round(s1 * 10)] + a * theoretical_max * ff[round(s2 * 10)]
    # est_throughput = theoretical_max * ff[round(b*s1 * 10)] + theoretical_max * ff[round(a*s2 * 10)]
    print(f'estimated throughput: {est_throughput}')