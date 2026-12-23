#!/usr/bin/env python
'''
ex11: CPU times for the Ch. 7 runtime figure (Fig. 7.4) from its own batch
(results/approximations/ex11_runtime_hybrid, the complete rerun).
Writes hybrid/hybrid-vs-pure-times.csv in the format of fig_progress_and_runtime.py
(columns class, instance, repl, algorithm, wall, cpu; HYB-XCX named HYBRID-0.4 as in ex02 and ex10),
so that fig_runtime_by_class.py can be used unchanged. Fig. 5.3 keeps ex10, Ch. 9 uses ex12.

  python3 analysis/data_ex11_runtime_times.py --out figures/paper/ex11_runtime_hybrid
'''
import argparse
import os

from data_ex10_runtime_times import load_times

REGISTRY = 'results/approximations/ex11_runtime_hybrid'
CONFIGS = ['UNION', 'INTER', 'XOR', 'USGS-PRE', 'HYB-XCX']


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--registry', default = REGISTRY)
    parser.add_argument('--out', required = True)
    args = parser.parse_args()
    times = load_times(args.registry)
    assert len(times) == 4000 and times['cpu'].notna().all(), 'ex11 incomplete'
    assert sorted(times['algorithm'].unique()) == sorted(CONFIGS)
    times['algorithm'] = times['algorithm'].replace({'HYB-XCX': 'HYBRID-0.4'})
    path = os.path.join(args.out, 'hybrid', 'hybrid-vs-pure-times.csv')
    os.makedirs(os.path.dirname(path), exist_ok = True)
    times.to_csv(path, index = False)
    print(path, len(times), times['algorithm'].value_counts().to_dict())


if __name__ == '__main__':
    main()
