#!/usr/bin/env python
'''
ex12: CPU times for the Ch. 9 runtime figure from its own batch (results/approximations/ex12_runtime_sampled_hybrids).
Writes sampled/hy-s-vs-hy-times.csv in the format of fig_progress_and_runtime.py
(columns class, instance, repl, algorithm, wall, cpu), so that fig_runtime_by_class.py can be used unchanged.
Fig. 5.3 and Ch. 7 keep ex10 (analysis/data_ex10_runtime_times.py).

  python3 analysis/data_ex12_runtime_times.py --out figures/paper/ex12_runtime_sampled_hybrids
'''
import argparse
import os

from data_ex10_runtime_times import load_times

REGISTRY = 'results/approximations/ex12_runtime_sampled_hybrids'
CONFIGS = ['HYB-UCX-S', 'HYB-XCX-S', 'HYB-XCX', 'USGS-PRE']


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--registry', default = REGISTRY)
    parser.add_argument('--out', required = True)
    args = parser.parse_args()
    times = load_times(args.registry)
    assert len(times) == 3200 and times['cpu'].notna().all(), 'ex12 incomplete'
    assert sorted(times['algorithm'].unique()) == sorted(CONFIGS)
    path = os.path.join(args.out, 'sampled', 'hy-s-vs-hy-times.csv')
    os.makedirs(os.path.dirname(path), exist_ok = True)
    times.to_csv(path, index = False)
    print(path, len(times), times['algorithm'].value_counts().to_dict())


if __name__ == '__main__':
    main()
