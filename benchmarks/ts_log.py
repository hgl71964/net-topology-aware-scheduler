import os
import inspect
import yaml
from collections import defaultdict
import re

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from datetime import datetime

import argparse


def parse_args():
    parser = argparse.ArgumentParser(description='Process some integers.')
    parser.add_argument(
        '-f',
        type=str,
        default=None,
    )
    return parser.parse_args()


def main():
    args = parse_args()

    with open(f'{args.f}', 'r') as file:
        lines = file.read().splitlines()

    # Regular expression patterns to extract the relevant information
    job_pattern = re.compile(
        r'Job (\d+)/\d+; time: (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}); available: \d+/\d+; occupancy: ([\d.]+); time-to-arrival: [\ddhms ]+'
    )
    queue_pattern = re.compile(r'Queue: ([\d, ]+); Running: ([\d, ]+)')
    retention_pattern = re.compile(r'Retention rate: ([\d.±]+)')
    scheduled_pattern = re.compile(
        r'scheduled ([\d, ]+); update & scheduling latency ([\d.]+)s, ([\d.]+)s'
    )

    # Dictionary to store the job information
    job_lookup = {}

    # Open the log file for reading
    for line in lines:
        # Extract job ID, time, and occupancy
        job_match = job_pattern.search(line)
        if job_match:
            job_id = int(job_match.group(1))
            time = job_match.group(2)
            occupancy = float(job_match.group(3))
            current_job = job_id + 1
            job_lookup[current_job] = {
                'time': time,
                'occupancy': occupancy,
                'queue_info': [],
                'running_info': [],
                'retention_rate': None,
                'scheduled_info': [],
                'update_latency': None,
                'scheduling_latency': None
            }

        # Extract queue and running information
        queue_match = queue_pattern.search(line)
        if queue_match and current_job:
            queue_info = list(map(int, queue_match.group(1).split(', ')))
            running_info = list(map(int, queue_match.group(2).split(', ')))
            job_lookup[current_job]['queue_info'] = queue_info
            job_lookup[current_job]['running_info'] = running_info

        # Extract retention rate
        retention_match = retention_pattern.search(line)
        if retention_match and current_job:
            retention_rate = retention_match.group(1)
            job_lookup[current_job]['retention_rate'] = retention_rate

        # Extract scheduled info and latency
        scheduled_match = scheduled_pattern.search(line)
        if scheduled_match and current_job:
            scheduled_info = list(
                map(int,
                    scheduled_match.group(1).split(', ')))
            update_latency = float(scheduled_match.group(2))
            scheduling_latency = float(scheduled_match.group(3))
            job_lookup[current_job]['scheduled_info'] = scheduled_info
            job_lookup[current_job]['update_latency'] = update_latency
            job_lookup[current_job]['scheduling_latency'] = scheduling_latency

    # Print the lookup table
    # for job_id, info in job_lookup.items():
    #     print(f"Job ID: {job_id}")
    #     for key, value in info.items():
    #         print(f"  {key}: {value}")
    #     print()

    print(f'')
    print(f'plotting {len(job_lookup)}')
    print(f'')

    times = [
        datetime.strptime(info['time'], '%Y-%m-%d %H:%M:%S')
        for idx, info in job_lookup.items()
    ]
    occu = [info['occupancy'] for idx, info in job_lookup.items()]

    retention_times = [
        datetime.strptime(info['time'], '%Y-%m-%d %H:%M:%S')
        for idx, info in job_lookup.items()
    ]
    retention = [info['retention_rate'] for idx, info in job_lookup.items()]
    idx = None

    # truncate
    retention_start = datetime(2024, 11, 4, 18, 0, 0)
    print(f'retention truncate start: {retention_start}')
    for i, val in enumerate(retention_times):
        if val > retention_start:
            idx = i
            break

    retention_times = retention_times[idx + 1:-1]
    retention = retention[idx + 1:-1]
    retention = [float(val.split('±')[0]) for val in retention]

    #print(len(retention_times), len(retention))
    #print(retention_times)
    #print(retention)

    data_occu = pd.DataFrame({'Time': times, 'Occupancy': occu})
    data_retention = pd.DataFrame({
        'Time': retention_times,
        'Retention': retention
    })

    #print(data_occu)
    #print(data_retention)

    # Create the plot
    plt.figure(figsize=(10, 6))

    plt.plot(data_occu['Time'],
             data_occu['Occupancy'],
             marker='o',
             linestyle='-',
             color='#1f77b4',
             label='Occupancy',
             linewidth=2,
             markersize=8)
    #plt.plot(data_occu['Time'], data_occu['Occupancy'], marker='o', linestyle='-', color='b', label='Occupancy', linewidth=2)

    # Plot data retention
    plt.plot(data_retention['Time'],
             data_retention['Retention'],
             marker='s',
             linestyle='--',
             color='#d62728',
             label='Data Retention',
             linewidth=2,
             markersize=8)
    #plt.plot(data_retention['Time'], data_retention['Retention'], marker='s', linestyle='--', color='r', label='Data Retention', linewidth=2)

    start_highlight = datetime.strptime('2024-11-04 18:00:00',
                                        '%Y-%m-%d %H:%M:%S')
    end_highlight = datetime.strptime('2024-11-04 22:00:00',
                                      '%Y-%m-%d %H:%M:%S')
    print(f'uncertain time: {start_highlight}, {end_highlight}')
    plt.axvspan(start_highlight,
                end_highlight,
                color='lightblue',
                alpha=0.3,
                label='Imminent Time')

    # Add text annotation
    #plt.text(datetime.strptime('2024-09-02 19:30:00', '%Y-%m-%d %H:%M:%S'), 0.12, 'Scheduling time',
    #        fontsize=12, color='blue', ha='center', va='center', bbox=dict(facecolor='white', alpha=0.8, edgecolor='blue'))

    plt.xlabel('Time', fontsize=14, fontweight='bold')
    plt.ylabel('rate', fontsize=14, fontweight='bold')
    plt.yticks([i / 10 for i in range(11)], fontsize=12)
    plt.title('Occupancy and Data Retention Over Time',
              fontsize=16,
              fontweight='bold')

    # Format the x-axis to show time neatly
    plt.gcf().autofmt_xdate()  # Rotate date labels
    plt.gca().xaxis.set_major_formatter(
        plt.matplotlib.dates.DateFormatter('%H:%M'))  # Format as hours:minutes

    # Add grid for better readability
    plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)

    # Add legend
    plt.legend(loc='upper left', fontsize=12, frameon=False)

    # Customize spines (borders)
    for spine in plt.gca().spines.values():
        spine.set_linewidth(1.5)

    plt.tight_layout()
    #plt.savefig('occupancy_and_retention_combined_plot.png', dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == '__main__':
    main()
