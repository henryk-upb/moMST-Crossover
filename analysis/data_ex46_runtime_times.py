#!/usr/bin/env python
'''
ex46: CPU times for the Ch. 7 runtime figure (Fig. 7.4) from its own batch
(results/approximations/ex46_runtime_ch7_rerun, the complete rerun).
Writes ch7_hybrid/hybrid-vs-pure-times.csv in the format of fig_progress_and_runtime.py
(columns class, instance, repl, algorithm, wall, cpu; HYB-XCX named HYBRID-0.4 as in ex19 and ex44),
so that fig_runtime_by_class.py can be used unchanged. Fig. 5.3 keeps ex44, Ch. 9 uses ex45.

  python3 analysis/data_ex46_runtime_times.py --out figures/thesis/ex46_runtime_ch7
'''
import argparse
import os

from data_ex44_runtime_times import load_times

REGISTRY = 'results/approximations/ex46_runtime_ch7_rerun'
CONFIGS = ['UNION', 'INTER', 'XOR', 'USGS-PRE', 'HYB-XCX']


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--registry', default = REGISTRY)
    parser.add_argument('--out', required = True)
    args = parser.parse_args()
    times = load_times(args.registry)
    assert len(times) == 4000 and times['cpu'].notna().all(), 'ex46 incomplete'
    assert sorted(times['algorithm'].unique()) == sorted(CONFIGS)
    times['algorithm'] = times['algorithm'].replace({'HYB-XCX': 'HYBRID-0.4'})
    path = os.path.join(args.out, 'ch7_hybrid', 'hybrid-vs-pure-times.csv')
    os.makedirs(os.path.dirname(path), exist_ok = True)
    times.to_csv(path, index = False)
    print(path, len(times), times['algorithm'].value_counts().to_dict())


if __name__ == '__main__':
    main()
