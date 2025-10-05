import os
import inspect
import yaml
from collections import defaultdict

import argparse


def parse_args():
    parser = argparse.ArgumentParser(description='Process some integers.')
    parser.add_argument('-f',
                        type=str,
                        default='benchmarks/log.txt',
                        help='Path to the file.')
    return parser.parse_args()


def main():
    args = parse_args()

    with open(f'{args.f}', 'r') as file:
        lines = file.read().splitlines()

    weighted_sum = defaultdict(list)
    time = defaultdict(list)
    for line in lines:
        if "scheduler:" in line:
            parts = line.split(" - ")
            scheduler_name = parts[0].split(": ")[1]
            weighted_value_str = parts[-1].split("weighted: ")[1]
            weighted_value = float(weighted_value_str)
            weighted_sum[scheduler_name].append(weighted_value)

            score_info = parts[1].split(":")[1].strip()[1:-1]
            score_info = score_info.split(",")
            time_value = float(score_info[-1].strip())
            time[scheduler_name].append(time_value)

    for scheduler_name, weighted_values in weighted_sum.items():
        print(f"'{scheduler_name}': {weighted_values},")

    print()
    print()
    for scheduler_name, weighted_values in time.items():
        print(f"'{scheduler_name}': {weighted_values},")


if __name__ == '__main__':
    main()
