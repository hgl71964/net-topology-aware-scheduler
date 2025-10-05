import os
from dataclasses import dataclass

# topo file format:
# 08b817d71a68709baea2d076bb881e1a: (6) -> ['10.122.200.186', '10.122.200.184', '10.122.200.207', '10.122.200.195', '10.122.200.187', '10.122.200.197']
# 8465ff4250b84465702b60b59f81788d: (6) -> ['10.122.200.240', '10.122.200.233', '10.122.200.215', '10.122.200.238', '10.122.200.224', '10.122.200.218']
# d6785d355cff1824fd1a9b6d79249e1f: (6) -> ['10.122.233.224', '10.122.233.225', '10.122.233.226', '10.122.235.234', '10.122.235.233', '10.122.235.223']
#

from collections import Counter, defaultdict
import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-f', type=str, default=None, help='Path to the file.')
    args = parser.parse_args()
    return args


def read_topo(file_path):
    ret = {}
    try:
        ## all
        with open(file_path, 'r') as file:
            for line in file:
                if line.strip().startswith('#'):
                    continue
                if line.strip() == '':
                    continue

                parts = line.strip().split(":")
                hash_value = parts[0]
                number = int(parts[1].strip())
                ret[hash_value] = number

                # hash_value_end_index = line.find(":")
                # hash_value = line[1:hash_value_end_index].strip()
                # ip_list_start_index = line.find("[")
                # ip_list_str = line[ip_list_start_index:].rstrip("]").strip()
                # ip_list_str = ip_list_str.lstrip("[").rstrip("]")
                # ip_list = ip_list_str.replace("'", "").split(", ")
                # ret[hash_value] = ip_list

    except FileNotFoundError:
        print(f"File '{file_path}' not found.")
    return ret


@dataclass
class Cluster:
    topo_file: str
    topo: dict

    def __post_init__(self):
        self.topo = read_topo(self.topo_file)
        print(f'cluster topo is: ')
        for k, v in self.topo.items():
            print(f'{k} -> {v}')
        print()


def main():
    args = parse_args()
    topo = read_topo(args.f)
    for k, v in topo.items():
        print(f'{k} -> {v}')


if __name__ == "__main__":
    main()
