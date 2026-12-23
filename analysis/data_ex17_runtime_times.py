#!/usr/bin/env python
'''
ex17: CPU times for the Ch. 9 runtime figure from its own batch (results/approximations/ex17_runtime_ch9).
Writes ch9_sampled/hy-s-vs-hy-times.csv in the format of fig_progress_and_runtime.py
(columns class, instance, repl, algorithm, wall, cpu), so that fig_runtime_by_class.py can be used unchanged.
Fig. 5.3 and Ch. 7 keep ex15 (analysis/data_ex15_runtime_times.py).

  python3 analysis/data_ex17_runtime_times.py --out figures/thesis/ex17_runtime_ch9
'''
import argparse
import os

from data_ex15_runtime_times import load_times

REGISTRY = 'results/approximations/ex17_runtime_ch9'
CONFIGS = ['HYB-UCX-S', 'HYB-XCX-S', 'HYB-XCX', 'USGS-PRE']


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--registry', default = REGISTRY)
    parser.add_argument('--out', required = True)
    args = parser.parse_args()
    times = load_times(args.registry)
    assert len(times) == 3200 and times['cpu'].notna().all(), 'ex17 incomplete'
    assert sorted(times['algorithm'].unique()) == sorted(CONFIGS)
    path = os.path.join(args.out, 'ch9_sampled', 'hy-s-vs-hy-times.csv')
    os.makedirs(os.path.dirname(path), exist_ok = True)
    times.to_csv(path, index = False)
    print(path, len(times), times['algorithm'].value_counts().to_dict())


if __name__ == '__main__':
    main()
