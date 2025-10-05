import sys; sys.path.insert(0, '.')

import os
import inspect
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from time import perf_counter
import random
import argparse
from copy import deepcopy
from collections import deque, Counter

from ortools.linear_solver import pywraplp

from cluster_sched.cluster_topo import read_topo, Cluster
from cluster_sched.utils import SchedulingOutput, get_score, DictDotAccessor, request_gpu_to_nodes, get_logger, score2throughput
from cluster_sched.predictor import Predictor, filter_cols, categoricalize, encode_label
from cluster_sched.graph_mapping import build_job_graph, build_topo_graph, hierarchical_static_mapping
from cluster_sched.graph_mapping import plot as plot_graph

LOG = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='Process some integers.')
    parser.add_argument('-f', type=str, default=None, help='topo file')
    parser.add_argument('-n', type=int, default=None, help='num of nodes')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--parallel',
                        metavar='N',
                        type=int,
                        nargs='*',
                        default=None,
                        help='')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('-t',
                        action='store_true',
                        help='transform to pp-major')

    parser.add_argument('--dfs', action='store_true')

    # mip
    parser.add_argument('--spread', type=int, default=2)
    parser.add_argument('--timeout',
                        type=int,
                        default=10,
                        help='timeout miniute')

    parser.add_argument(
        '--drop',
        type=float,
        default=None,
        help='percentage of switch to drop',
    )

    # dual_mip
    parser.add_argument('-a', type=float, default=0.5)

    return parser.parse_args()


class Scheduler:

    def __init__(
        self,
        jobs: pd.DataFrame,
        X,
        cluster: Cluster,
        predictor: Predictor,
        configs: dict,
    ):
        self.raw_jobs = jobs
        self.X = X
        self.cluster = cluster
        self.predictor = predictor
        self.configs = configs
        self.algo = ''

        # runtime states
        self.jobs = None
        self.running_jobs = []
        self.preemptable_jobs = []
        self.delayed_queue = []
        self.preemptable_queue = []

        self.job2switch = {}
        self.switch = {}
        self.switch_names = []
        self.total_node = None

        self.plan = None
        self.pretraining_schedule = None
        self.pretraining_arrival = None
        self.arrived = False

    def run(self, algo):
        jobs = self.reset(algo)
        while len(jobs) > 0:
            job = jobs.popleft()
            self._cal_metrics(job)

            # tic: on new job arrival
            t0 = perf_counter()
            self.tic(job)
            t1 = perf_counter()

            # add new task to queue
            if self.jobs.loc[job]['priority'] == 800:
                self.preemptable_queue.append(job)
            else:
                self.delayed_queue.append(job)

            # schedule
            t2 = perf_counter()
            cnt1, cnt2 = self.schedule_jobs()
            t3 = perf_counter()

            LOG.info(
                f'scheduled {cnt1}, {cnt2}; update & scheduling latency {t1-t0:.2f}s, {t3-t2:.2f}s'
            )
            print()

    def reset(self, algo) -> deque:
        self.algo = algo
        self.jobs = deepcopy(self.raw_jobs)
        if not hasattr(self, self.algo):
            raise RuntimeError(f'invalid algo: {self.algo}')

        # reset internal states
        self.time = self.configs['cluster']['start_time']
        self.running_jobs = []
        self.preemptable_jobs = []
        self.delayed_queue = []
        self.preemptable_queue = []

        self.plan = None
        self.pretraining_schedule = self.configs['pretraining']['schedule']
        self.pretraining_arrival = self.configs['pretraining']['arrival']
        # self.pretraining_schedule = datetime.strptime(self.configs['pretraining']['schedule'], '%Y-%m-%d %H:%M:%S')
        # self.pretraining_arrival = datetime.strptime(self.configs['pretraining']['arrival'], '%Y-%m-%d %H:%M:%S')

        self.job2switch = {}
        self.switch = {}
        self.switch_names = []
        for topo, capacity in self.cluster.topo.items():
            self.switch[topo] = capacity
            self.switch_names.append(topo)
        self.total_node = sum(self.switch.values())

        jobs = list(range(len(self.jobs)))
        jobs = deque(jobs)
        return jobs

    def tic(self, job):
        # update time
        last_time = self.time
        self.time = self.jobs.loc[job].time
        time_delta = self.time - last_time
        time_delta_second = time_delta.total_seconds()

        # update jobs
        self.running_jobs = self._update_jobs(
            self.running_jobs,
            time_delta_second,
        )
        self.preemptable_jobs = self._update_jobs(
            self.preemptable_jobs,
            time_delta_second,
        )
        # preempt
        for job_idx in self.preemptable_jobs:
            switches = self.job2switch[job_idx]
            for switch, num_alloc_nodes in switches:
                self.switch[switch] += num_alloc_nodes
            self.job2switch.pop(job_idx)
        self.preemptable_queue.extend(self.preemptable_jobs)
        self.preemptable_jobs = []

    def _update_jobs(self, job_list, time_delta_second):
        remain = []
        finished = []

        # in-place update
        self.jobs.loc[job_list, 'duration_second'] -= time_delta_second

        for _, job_idx in enumerate(job_list):
            job = self.jobs.loc[job_idx]
            # LOG.warning(f'{job_idx}, {job.duration_second}, {time_delta_second}')
            # if job.duration_second <= time_delta_second:
            #     finished.append(job_idx)
            # else:
            #     # inplace update
            #     self.jobs.loc[job_idx, 'duration_second'] -= time_delta_second
            #     remain.append(job_idx)
            if job.duration_second <= 0:
                finished.append(job_idx)
            else:
                remain.append(job_idx)
        # free
        for job_idx in finished:
            switches = self.job2switch[job_idx]
            for switch, num_alloc_nodes in switches:
                self.switch[switch] += num_alloc_nodes
            self.job2switch.pop(job_idx)
        return remain

    def _cal_metrics(self, job: int):
        total = len(self.jobs)
        if self.plan is None:
            empty_node = sum(self.switch.values())
        else:
            empty_node = sum(self.switch.values()) + sum(self.plan.values())

        time_to_arrival = self.pretraining_arrival - self.time
        total_seconds = int(time_to_arrival.total_seconds())
        days, remainder = divmod(total_seconds, 86400)
        hours, remainder = divmod(remainder, 3600)
        minutes, seconds = divmod(remainder, 60)
        LOG.info(
            f'Job {job}/{total}; time: {self.jobs.loc[job].time}; available: {empty_node}/{self.total_node}; occupancy: {(self.total_node-empty_node)/self.total_node:.2f}; time-to-arrival: {days}d {hours}h {minutes}m {seconds}s'
        )

    def schedule_jobs(self):
        LOG.info(
            f'Queue: {len(self.delayed_queue)}, {len(self.preemptable_queue)}; Running: {len(self.running_jobs)}, {len(self.preemptable_jobs)}'
        )
        self._plan_for_pretraining()

        # high priority
        job_cnt = 0
        fail_cnt = 0
        to_remove = []
        for job_idx in self.delayed_queue:
            if self.schedule(job_idx, False):
                to_remove.append(job_idx)
                self.running_jobs.append(job_idx)
                job_cnt += 1
            else:
                fail_cnt += 1

            # early stop
            if fail_cnt > 10:
                break

        for job_idx in to_remove:
            self.delayed_queue.remove(job_idx)

        # debug
        self.jobs.loc[to_remove, 'sched_time'] = self.time

        # low priority
        preemptable_cnt = 0
        to_remove = []
        for job_idx in self.preemptable_queue:
            if self.schedule(job_idx, True):
                to_remove.append(job_idx)
                self.preemptable_jobs.append(job_idx)
                preemptable_cnt += 1
            else:
                fail_cnt += 1

            # early stop
            if fail_cnt > 15:
                break

        for job_idx in to_remove:
            self.preemptable_queue.remove(job_idx)
        return job_cnt, preemptable_cnt

    def schedule(self, job_idx: int, preempt: bool) -> bool:
        job = self.jobs.loc[job_idx]
        sched_fn = getattr(self, self.algo)
        args = DictDotAccessor(self.configs['scheduler_args'])
        n_row, n_col = 1, 1  # useless

        n_nodes = request_gpu_to_nodes(
            int(job.request_gpus),
            self.configs['cluster']['gpu_per_node'],
        )

        # NOTE: if JCT < arrival or preempt or before llm schedule; schedule with full capacity
        # otherwise cannot
        topo_size = []
        if self.plan is None:
            for _, size in self.switch.items():
                topo_size.append(size)
        #elif preempt:
        #    for k, size in self.switch.items():
        #        topo_size.append(size + self.plan[k])
        #elif sum(self.switch.values()) > n_nodes:
        #    # enough resources
        #    for k, size in self.switch.items():
        #        topo_size.append(size)
        #else:
        #    # jct_pred = self.predictor.predict(
        #    #     self.X[job_idx].reshape(1, -1),
        #    #     conf=self.configs['predictor']['conf'],
        #    # )
        #    jct_pred = self.predictor.predict(
        #        self.X.loc[job_idx].to_frame().T,
        #        conf=self.configs['predictor']['conf'],
        #    )
        #    if self.time + timedelta(minutes=float(jct_pred)*10) \
        #                + timedelta(minutes=float(self.configs['cluster']['margin'])) \
        #                < self.pretraining_arrival:
        #        for k, size in self.switch.items():
        #            topo_size.append(size + self.plan[k])
        #    else:
        #        for _, size in self.switch.items():
        #            topo_size.append(size)

        ## no jct
        elif preempt:
            for k, size in self.switch.items():
                topo_size.append(size + self.plan[k])
        elif sum(self.switch.values()) > n_nodes:
            # enough resources
            for k, size in self.switch.items():
                topo_size.append(size)
        else:
            for _, size in self.switch.items():
                topo_size.append(size)

        ## no reserve
        # else:
        #     for k, size in self.switch.items():
        #         topo_size.append(size + self.plan[k])

        # schedule
        try:
            output = sched_fn(
                n_nodes,
                n_row,
                n_col,
                topo_size,
                args,
            )
            self.post_process(job_idx, output)
        except RuntimeError as e:
            # LOG.warning(f'schedule job {job_idx} failed: {e}')
            return False

        return True

    def post_process(self, job_idx: int, output: SchedulingOutput):
        algo = output.algo
        if algo == 'random_fit' or algo == 'best_fit' or algo == 'gpu_pack':
            allocation = output.allocation
            self.job2switch[job_idx] = []

            # alloc
            for switch_id, num_alloc_nodes in Counter(allocation).items():
                switch_name = self.switch_names[switch_id]
                self.switch[switch_name] -= num_alloc_nodes
                self.job2switch[job_idx].append((switch_name, num_alloc_nodes))
        else:
            raise ValueError(f'invalid algo: {algo}')

    def _plan_for_pretraining(self):
        if self.arrived:
            # TODO
            pass
        if self.time > self.pretraining_arrival and not self.arrived:
            # first arrival
            self.arrived = True
            # TODO some metrics?

            occupied_switch = []
            for k, v in self.plan.items():
                if v > 0:
                    desired = v
                    avail = self.switch[k] + v
                    if avail < desired:
                        occupied_switch.append(k)

            occupy = []
            for job_idx in self.running_jobs:
                for (switch_name, num) in self.job2switch[job_idx]:
                    if switch_name in occupied_switch:
                        occupy.append(job_idx)
                        break

            print(f'occupy list: {occupy}')
            cnt = 0
            for job_idx in occupy:
                for (switch_name, num) in self.job2switch[job_idx]:
                    if self.plan[switch_name] > 0:
                        cnt += num

                jct_pred = self.predictor.predict(
                    self.X.loc[job_idx].to_frame().T,
                    conf=self.configs['predictor']['conf'],
                )
                sched_time = self.jobs.loc[job_idx, 'sched_time']
                jct = self.raw_jobs.loc[job_idx, 'duration_second']
                jct_min = jct // 60

                diff = jct_min - float(jct_pred)

                finished_time = sched_time + timedelta(seconds=float(jct))

                print(
                    f'job {job_idx}; sched_time: {sched_time}; pred: {jct_pred};  jct: {jct_min}; diff: {diff}; finished_time: {finished_time}'
                )

            print(f'cnt: {cnt}')

            # queuing delay?

            raise RuntimeError('pretraining arrived')

        if self.time < self.pretraining_schedule:
            LOG.warning(f'Retention rate: {0}±{0}')
            return
        if self.plan is not None:
            retention_rate = []
            for k, v in self.switch.items():
                avail = v + self.plan[k]
                desired = self.plan[k]
                if desired == 0:
                    continue

                rate = (desired - avail) / desired
                rate = max(0, rate)
                retention_rate.append(rate)
            mean_rate = np.mean(retention_rate)
            std_rate = np.std(retention_rate)
            LOG.warning(f'Retention rate: {mean_rate:.2f}±{std_rate:.2f}')
            return

        # solve for pretraining
        sched_fn = getattr(self, self.configs['pretraining']['algo'])
        args = DictDotAccessor(self.configs['scheduler_args'])

        tp = self.configs['pretraining']['tp']
        pp = self.configs['pretraining']['pp']
        n_nodes = self.configs['pretraining']['n_nodes']
        assert (n_nodes * 8) % (tp * pp) == 0, f'{n_nodes*8} % {tp*pp}!= 0'
        dp = n_nodes * 8 // tp // pp
        assert tp in [2, 4, 8], f'invalid tp: {tp}'
        n_row, n_col = dp // (8 // tp), pp

        plan_swtich = {}
        for topo, capacity in self.cluster.topo.items():
            plan_swtich[topo] = capacity

        topo_size = []
        for _, size in plan_swtich.items():
            topo_size.append(size)

        print()
        LOG.warning(f'plan for pretraining {n_nodes=}, {n_row=}, {n_col=}')
        output = sched_fn(
            n_nodes,
            n_row,
            n_col,
            topo_size,
            args,
        )

        # post-process
        dp_group, pp_group = output.allocation
        cnt = Counter()
        for group_idx, switches in dp_group.items():
            # switchID -> cnt
            cnt.update(switches)

        # NOTE: this causes it to be negative
        plan = {}
        for idx, (k, _) in enumerate(self.switch.items()):
            self.switch[k] -= cnt[idx]
            plan[k] = cnt[idx]
        self.plan = plan

        for k, v in self.switch.items():
            LOG.info(f'{k} -> {v}')
        LOG.warning(f'planned; time {output.time:.2f}s')
        print()

    # =====================================
    # schedule algorithm
    # =====================================

    @staticmethod
    def best_fit(
        nodes,
        n_row: int,  # dp group size // (8//tp)
        n_col: int,  # pp group size
        topo_size: list[int],
        args,
    ):
        assert nodes > 0
        allocation = [-1] * nodes
        for i in range(nodes):
            best_idx = -1
            best_fit_size = float('inf')
            for j, available_node_size in enumerate(topo_size):
                if available_node_size > 0:
                    if available_node_size - 1 < best_fit_size:
                        best_fit_size = available_node_size - 1
                        best_idx = j

            if best_idx == -1:
                raise RuntimeError(
                    f'unable to allocate node {i}; \n{topo_size}')
            allocation[i] = best_idx
            topo_size[best_idx] -= 1

        return SchedulingOutput(
            algo='best_fit',
            allocation=allocation,
        )

    @staticmethod
    def random_fit(
        nodes,
        n_row: int,  # dp group size // (8//tp)
        n_col: int,  # pp group size
        topo_size: list[int],
        args,
    ):
        assert nodes > 0
        allocation = [-1] * nodes

        # Iterate over each process
        for i in range(nodes):
            # Find all blocks that can accommodate the current process
            suitable_blocks = [
                j for j, block_size in enumerate(topo_size) if block_size >= 1
            ]

            # If there are no suitable blocks, the process cannot be allocated
            if not suitable_blocks:
                raise RuntimeError(
                    "Unable to allocate process {}: No suitable block found.".
                    format(i))

            # Randomly select one of the suitable blocks
            selected_block = random.choice(suitable_blocks)

            # Allocate the block to the process
            allocation[i] = selected_block
            # Reduce the size of the allocated block
            topo_size[selected_block] -= 1

        return SchedulingOutput(
            algo='random_fit',
            allocation=allocation,
        )

    @staticmethod
    def gpu_pack(
        nodes,
        n_row: int,  # dp group size // (8//tp)
        n_col: int,  # pp group size
        topo_size: list[int],
        args,
    ):
        assert nodes > 0
        allocation = [-1] * nodes

        # idx = 0
        # for i, topo in enumerate(topo_size):
        #     j = 0
        #     while j < topo and idx < nodes:
        #         allocation[idx] = i
        #         j += 1
        #         idx += 1

        cnt = 0
        indices = np.argsort(topo_size)[::-1]
        for idx in indices:
            topo = topo_size[idx]
            if topo <= 0:
                continue
            for _ in range(topo):
                allocation[cnt] = idx
                cnt += 1
                if cnt == nodes:
                    break
            if cnt == nodes:
                break

        if cnt != nodes:
            #raise RuntimeError(f'unable to allocate node {cnt}; \n{topo_size}')
            raise RuntimeError(f'unable to allocate node {cnt}/{nodes}')

        return SchedulingOutput(
            algo='gpu_pack',
            allocation=allocation,
        )

    @staticmethod
    def mip_dp(
        nodes,
        n_row: int,  # dp group size // (8//tp)
        n_col: int,  # pp group size
        topo_size: list[int],
        args,
    ):
        assert nodes > 0
        assert n_row * n_col == nodes, f'{n_row} * {n_col} != {nodes}'
        data = {}

        # each dp group as an item
        data['items'] = list(range(n_col))

        # switch as bins
        data['bins'] = list(range(len(topo_size)))

        # switch has sizes
        data['bin_capacity'] = [size / n_row for size in topo_size]

        # print(data['bin_capacity'])

        solver = pywraplp.Solver.CreateSolver("SCIP")
        if not solver:
            raise RuntimeError("SCIP solver unavailable.")

        # Var
        x = {}
        for i in data["items"]:
            for j in data["bins"]:
                x[(i, j)] = solver.IntVar(0, 1, "x_%i_%i" % (i, j))
        s = {}
        for i in data["items"]:
            for j in data["bins"]:
                s[(i, j)] = solver.NumVar(0, 1, "s_%i_%i" % (i, j))
        y = {}
        for j in data["bins"]:
            y[j] = solver.IntVar(0, 1, "y[%i]" % j)

        # Constraint
        ## 1. spread control
        for i in data["items"]:
            items_in_bin = []
            for j in data["bins"]:
                items_in_bin.append(x[(i, j)])

            constraint1 = sum(items_in_bin) <= args.spread
            solver.Add(constraint1)

        ## 2. items should sum up to 1
        for i in data["items"]:
            items_in_bin = []
            for j in data["bins"]:
                items_in_bin.append(s[(i, j)])

            constraint2 = sum(items_in_bin) == 1
            solver.Add(constraint2)

        ## 3. each bin must not exceed its capacity
        for j in data["bins"]:
            items_in_bin = []
            for i in data["items"]:
                items_in_bin.append(s[(i, j)])

            constraint3 = sum(items_in_bin) <= y[j] * data["bin_capacity"][j]
            solver.Add(constraint3)

        ## 4. only allocation percentage when x is 1
        for i in data["items"]:
            for j in data["bins"]:
                constraint = s[(i, j)] <= x[(i, j)]
                solver.Add(constraint)

        obj = solver.Sum([y[j] for j in data["bins"]])

        t1 = perf_counter()
        solver.Minimize(obj)
        status = solver.Solve()
        t2 = perf_counter()
        # print(f"Solving with {solver.SolverVersion()} - status {status}")

        if status != pywraplp.Solver.OPTIMAL:
            raise RuntimeError(
                "The problem does not have an optimal solution.")

        # num_bins = 0
        # for j in data["bins"]:
        #     if y[j].solution_value() > 0:
        #         bin_items = []
        #         percentages = []
        #         for i in data["items"]:
        #             if x[i, j].solution_value() > 0:
        #                 bin_items.append(i)
        #                 percentage = s[i, j].solution_value()
        #                 percentages.append(percentage)

        #         if bin_items:
        #             num_bins += 1
        #             print("Bin number", j)
        #             print("  Items packed:", bin_items)
        #             print("  percentage:", percentages)
        #             print()
        # print()
        # print("Number of bins used:", num_bins)
        # print("Time = ", solver.WallTime(), " milliseconds")

        dp_group = []
        for i in data["items"]:
            tmp = []
            for j in data["bins"]:
                if x[(i, j)].solution_value() > 0 \
                    and s[(i, j)].solution_value() > 0:
                    tmp.append(s[(i, j)].solution_value())
                else:
                    tmp.append(0)

            # stacked a list of percentage
            dp_group.append(tmp)

        # NOTE this only change the order of group id
        dp_group = sorted(dp_group, reverse=True)

        #
        # e.g. id -> [0, 0, 0, 1]
        dp_group = {i: arr for i, arr in enumerate(dp_group)}

        # e.g. id -> [0, 0, 0, 76]
        dp_group_allocated = {}
        for idx, allocation_percentage in dp_group.items():

            # NOTE assume packing dp group
            allocation = [
                int(n_row * percentage) for percentage in allocation_percentage
            ]

            # NOTE deal with rounding error?
            while sum(allocation) != n_row:
                for i in range(len(allocation)):
                    if allocation[i] < n_row and allocation[
                            i] > 0 and allocation[i] + 1 < topo_size[i]:
                        allocation[i] += 1
                        if sum(allocation) == n_row:
                            break
            dp_group_allocated[idx] = allocation

        # flatten to ordered_node
        ordered_node = []
        node2switch = {}
        idx = 0
        for _, allocation in dp_group_allocated.items():
            for switch_idx, node_to_add in enumerate(allocation):
                for _ in range(node_to_add):
                    ordered_node.append(idx)
                    node2switch[idx] = switch_idx
                    idx += 1
        # pp group
        pp_group = {}
        for row_id in range(n_row):
            start_node = ordered_node[row_id]
            swtiches_collector = [node2switch[start_node]]
            start_id = n_row + row_id
            while start_id < len(ordered_node):
                swtiches_collector.append(node2switch[ordered_node[start_id]])
                start_id += n_row

            # NOTE: this includes repeated switchs
            pp_group[row_id] = swtiches_collector

        # print(f'order node: ')
        # print(ordered_node)
        # print(f'pp group: ')
        # print(pp_group)

        dp_group_to_switch_id = {}
        for idx, allocation in dp_group_allocated.items():
            accu = []
            for switch_idx, alloc in enumerate(allocation):
                if alloc > 0:
                    accu.extend([switch_idx] * alloc)
            dp_group_to_switch_id[idx] = accu

        return SchedulingOutput(
            algo='mip_dp',
            allocation=(
                dp_group_to_switch_id,
                pp_group,
            ),
            time=t2 - t1,
        )


    @staticmethod
    def dual_mip(
        nodes,
        n_row: int,  # dp group size // (8//tp)
        n_col: int,  # pp group size
        topo_size: list[int],
        args,
    ):
        assert nodes > 0
        assert n_row * n_col == nodes, f'{n_row} * {n_col} != {nodes}'
        data = {}

        # each dp group as an item
        data['items'] = list(range(n_col))

        # switch as bins
        data['bins'] = list(range(len(topo_size)))

        # switch has sizes
        data['bin_capacity'] = [size / n_row for size in topo_size]

        solver = pywraplp.Solver.CreateSolver("SCIP")
        if not solver:
            raise RuntimeError("SCIP solver unavailable.")

        # Var
        s = {}
        for i in data["items"]:
            for j in data["bins"]:
                s[(i, j)] = solver.IntVar(0, 1, "x_%i_%i" % (i, j))
        p = {}
        for i in data["items"]:
            for j in data["bins"]:
                p[(i, j)] = solver.NumVar(0, 1, "s_%i_%i" % (i, j))
        y = {}
        for j in data["bins"]:
            y[j] = solver.IntVar(0, 1, "y[%i]" % j)

        # aux var
        max_val = solver.NumVar(0, solver.infinity(), 'max_val')

        # Constraint
        ## items should sum up to 1
        for i in data["items"]:
            items_in_bin = []
            for j in data["bins"]:
                items_in_bin.append(p[(i, j)])

            constraint = sum(items_in_bin) == 1
            solver.Add(constraint)

        ## each bin must not exceed its capacity
        for j in data["bins"]:
            items_in_bin = []
            for i in data["items"]:
                items_in_bin.append(p[(i, j)])

            constraint = sum(items_in_bin) <= y[j] * data["bin_capacity"][j]
            solver.Add(constraint)

        ## only allocation percentage when x is 1
        for i in data["items"]:
            for j in data["bins"]:
                constraint = p[(i, j)] <= s[(i, j)]
                solver.Add(constraint)

        # obj
        ## find max
        for i in data["items"]:
            accu = []
            for j in data["bins"]:
                accu.append(s[(i, j)])

            constraint = max_val >= sum(accu)
            solver.Add(constraint)

        ## find y
        obj_y = sum([y[j] for j in data["bins"]])

        ## joint
        obj = args.a * obj_y + args.b * max_val

        t1 = perf_counter()
        time_limit_seconds = args.timeout * 60
        solver.SetTimeLimit(time_limit_seconds * 1000)  # SetTimeLimit需要毫秒为单位
        solver.Minimize(obj)
        status = solver.Solve()
        t2 = perf_counter()

        if status == pywraplp.Solver.OPTIMAL:
            print('optimal')
        elif status == pywraplp.Solver.FEASIBLE:
            print('feasible')
        else:
            print(
                'The problem does not have a feasible solution within the given time limit.'
            )

        dp_group = []
        for i in data["items"]:
            tmp = []
            for j in data["bins"]:
                if p[(i, j)].solution_value() > 0 \
                    and s[(i, j)].solution_value() > 0:
                    tmp.append(p[(i, j)].solution_value())
                else:
                    tmp.append(0)

            # stacked a list of percentage
            dp_group.append(tmp)

        # NOTE this only change the order of group id
        dp_group = sorted(dp_group, reverse=True)

        #
        # e.g. id -> [0, 0, 0, 1]
        dp_group = {i: arr for i, arr in enumerate(dp_group)}

        # e.g. id -> [0, 0, 0, 76]
        dp_group_allocated = {}
        for idx, allocation_percentage in dp_group.items():

            # NOTE assume packing dp group
            allocation = [
                int(n_row * percentage) for percentage in allocation_percentage
            ]

            # NOTE deal with rounding error?
            while sum(allocation) != n_row:
                for i in range(len(allocation)):
                    if allocation[i] < n_row and allocation[
                            i] > 0 and allocation[i] + 1 < topo_size[i]:
                        allocation[i] += 1
                        if sum(allocation) == n_row:
                            break
            dp_group_allocated[idx] = allocation

        # flatten to ordered_node
        ordered_node = []
        node2switch = {}
        idx = 0
        for _, allocation in dp_group_allocated.items():
            for switch_idx, node_to_add in enumerate(allocation):
                for _ in range(node_to_add):
                    ordered_node.append(idx)
                    node2switch[idx] = switch_idx
                    idx += 1
        # pp group
        pp_group = {}
        for row_id in range(n_row):
            start_node = ordered_node[row_id]
            swtiches_collector = [node2switch[start_node]]
            start_id = n_row + row_id
            while start_id < len(ordered_node):
                swtiches_collector.append(node2switch[ordered_node[start_id]])
                start_id += n_row

            # NOTE: this includes repeated switchs
            pp_group[row_id] = swtiches_collector

        # print(f'order node: ')
        # print(ordered_node)
        # print(f'pp group: ')
        # print(pp_group)

        dp_group_to_switch_id = {}
        for idx, allocation in dp_group_allocated.items():
            accu = []
            for switch_idx, alloc in enumerate(allocation):
                if alloc > 0:
                    accu.extend([switch_idx] * alloc)
            dp_group_to_switch_id[idx] = accu

        return SchedulingOutput(
            algo='dual_mip',
            allocation=(
                dp_group_to_switch_id,
                pp_group,
            ),
            time=t2 - t1,
        )

    def dfs(
        nodes,
        n_row: int,  # dp group size // (8//tp)
        n_col: int,  # pp group size
        topo_size: list[int],
        args,
    ):
        assert n_row * n_col == nodes, f'{n_row} * {n_col}!= {nodes}'
        print(f'enumerate - {n_row=} {n_col=} {len(topo_size)=}')

        #if n_row + n_col > 8:
        #    raise RuntimeError('n_row + n_col > 8')

        grid = [[-1 for _ in range(n_col)] for _ in range(n_row)]
        ans = []

        class TimeoutError(Exception):
            pass

    
        # Timeout setup (10 minutes = 600 seconds)
        timeout_duration = 600
        start_time = perf_counter()
        
        def check_timeout():
            if perf_counter() - start_time > timeout_duration:
                raise TimeoutError(f"Function timed out after {timeout_duration}")
        
        def f(i, j):
            nonlocal ans, grid, n_row, n_col
            
            # Check timeout at the beginning of each recursive call
            check_timeout()
            
            for k, size in enumerate(topo_size):
                if size > 0:
                    grid[i][j] = k
                    topo_size[k] -= 1
                    if j < n_col - 1:
                        f(i, j + 1)
                    elif i < n_row - 1:
                        f(i + 1, 0)
                    else:
                        assert i == n_row - 1 and j == n_col - 1, f'{i}; {j} - {n_row}; {n_col}'
                        ans.append(deepcopy(grid))
                    topo_size[k] += 1

        t1 = perf_counter()
        try:
            f(0, 0)
            t2 = perf_counter()
            print(f'enumerate - results: {len(ans)}')
            print(f'enumerate - completed in {t2 - t1:.2f} seconds')
        except TimeoutError as e:
            t2 = perf_counter()
            print(f'enumerate - timed out after {t2 - t1:.2f} seconds')
            print(f'enumerate - partial results: {len(ans)}')
            raise e

        # def f(i, j):
        #     nonlocal ans, grid, n_row, n_col
        #     for k, size in enumerate(topo_size):
        #         if size > 0:
        #             grid[i][j] = k
        #             topo_size[k] -= 1

        #             if j < n_col - 1:
        #                 f(i, j + 1)
        #             elif i < n_row - 1:
        #                 f(i + 1, 0)
        #             else:
        #                 assert i == n_row - 1 and j == n_col - 1, f'{i}; {j} - {n_row}; {n_col}'
        #                 ans.append(deepcopy(grid))
        #             topo_size[k] += 1

        # t1 = perf_counter()
        # f(0, 0)
        # t2 = perf_counter()
        # print(f'enumerate - results: {len(ans)}')

        def score(grid):
            max_elem_row = max([len(set(row)) for row in grid])
            max_elem_col = -float('inf')
            for j in range(n_col):
                col = [grid[i][j] for i in range(n_row)]
                max_elem_col = max(max_elem_col, len(set(col)))
            return max_elem_row, max_elem_col

        row_major_row, row_major_col = float('inf'), float('inf')
        col_major_row, col_major_col = float('inf'), float('inf')
        row_major_grid = None
        col_major_grid = None

        for grid in ans:
            row, col = score(grid)
            if row < row_major_row:
                row_major_row = row
                row_major_col = col
                row_major_grid = grid
            if col < col_major_col:
                col_major_row = row
                col_major_col = col
                col_major_grid = grid

        print(f'scoring: ')
        print(f'row major: {row_major_row}; {row_major_col}')
        print(f'col major: {col_major_row}; {col_major_col}')
        return SchedulingOutput(
            algo='dfs',
            allocation=(
                row_major_row,
                row_major_col,
                row_major_grid,
                col_major_row,
                col_major_col,
                col_major_grid,
            ),
            time=t2 - t1,
        )

    def graph_mapping(
        nodes,
        n_row: int,  # dp group size // (8//tp)
        n_col: int,  # pp group size
        topo_size: list[int],
        args,
    ):
        topo = {i: size for i, size in enumerate(topo_size)}
        job_graph = build_job_graph(n_row, n_col)
        topo_graph, topo_node_to_s1ID = build_topo_graph(topo)

        # plot_graph(job_graph, n_col, f'/Users/bytedance/Desktop/tmp/job_graph.png')
        # plot_graph(topo_graph, f'/Users/bytedance/Desktop/tmp/topo_graph.png')
        mapping = hierarchical_static_mapping(
            job_graph,
            topo_graph,
            topo_node_to_s1ID,
        )

        # print("Node to Processor Mapping:")
        # for node, processor in mapping.items():
        #     print(f"Node {node} -> Processor {processor}")

        # node idx -> switch idx
        allocation = [-1] * nodes
        for job_node, topo_node in mapping.items():
            s1ID = topo_node_to_s1ID[topo_node]
            allocation[job_node] = s1ID

        #print(allocation)
        return SchedulingOutput(
            algo='graph_mapping',
            allocation=allocation,
            time=0,
        )


def main():
    # NOTE: this schedule a single task
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    assert 1 >= args.a >= 0
    args.b = 1 - args.a

    # topo
    topo = read_topo(args.f)
    #topo_and_nodes = sorted(topo.items(), key=lambda x: x[0])
    topo_and_nodes = topo.items()
    topo_size = []
    for j, (s1_name, available_node_list) in enumerate(topo_and_nodes):
        topo_size.append(available_node_list)

    if args.drop is not None:
        print(
            f'before dropping {len(topo_size)} - {sum(topo_size)}: {[i for i in topo_size]}'
        )
        num_to_drop = int(len(topo_size) * args.drop)
        indices_to_drop = random.sample(range(len(topo_size)), num_to_drop)
        topo_size = [
            elem for index, elem in enumerate(topo_size)
            if index not in indices_to_drop
        ]
        print(
            f'after dropping {len(topo_size)} - {sum(topo_size)}: {[i for i in topo_size]}'
        )

    # print(f'topo size: {topo_size}')

    # parallel
    tp, pp = args.parallel
    assert args.n * 8 % (tp * pp) == 0, f'{args.n*8=} {tp=} {pp=}'
    assert tp in [2, 4, 8], f'invalid tp: {tp}'
    dp = args.n * 8 // (tp * pp)
    n_row, n_col = dp // (8 // tp), pp

    if args.t:
        n_row, n_col = n_col, n_row

    # sched
    #algos = ['graph_mapping']
    algos = [
        'best_fit',
        'random_fit',
        'mip_dp',
        #'mip_pp',
        'gpu_pack',
        'graph_mapping',
    ]
    algos += ['dual_mip']
    if args.dfs:
        algos += ['dfs']

    print(
        f'scheduling {args.n} nodes with {dp=} {tp=} {pp=} | {args.a} {args.b}; and {algos=}'
    )
    print()
    for algo in algos:
        if not hasattr(Scheduler, algo):
            raise RuntimeError(f'invalid algo: {algo}')

        schedule_output = getattr(Scheduler, algo)(
            args.n,
            n_row,
            n_col,
            topo_size[:],  # deep copy
            args,
        )

        score = get_score(
            args.n,
            n_row,
            n_col,
            topo,
            schedule_output,
            args.verbose,
        )
        if args.t:
            print(
                f'scheduler: {algo} - score (spread of PP, DP, time): {score} - weighted: {score[0]*args.b+score[1]*args.a}\n'
                f'{args.b}, {score[0]} | {args.a}, {score[1]}'
            )
            score2throughput(score, args.a, args.b, args.n)
        else:
            print(
                f'scheduler: {algo} - score (spread of DP, PP, time): {score} - weighted: {score[0]*args.b+score[1]*args.a}\n'
                f'{args.b}, {score[0]} | {args.a}, {score[1]}'
            )
            score2throughput(score, args.a, args.b, args.n)
        print(f'+++++++++++++++++++++++')


if __name__ == "__main__":
    main()
