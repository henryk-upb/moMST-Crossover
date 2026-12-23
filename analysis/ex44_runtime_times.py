#!/usr/bin/env python
'''
ex44: CPU times of all runtime figures from ONE batch (results/approximations/ex44_runtime_one_batch).
Writes the three <prefix>-times.csv files in the same format as analyze_progress_and_runtime.py
(columns class, instance, repl, algorithm, wall, cpu), so that plot_runtime_by_class.py can be
used unchanged:
  ch5_pure_cx/pure-cx-vs-usgs-pre-times.csv   UNION, INTER, XOR, USGS-PRE          (Fig. 5.3)
  ch7_hybrid/hybrid-vs-pure-times.csv         + HYB-XCX (named HYBRID-0.4 as in ex19)  (Ch. 7)
  ch9_sampled/hy-s-vs-hy-times.csv            HYB-UCX-S, HYB-XCX-S, HYB-XCX, USGS-PRE  (Ch. 9)

  python3 analysis/ex44_runtime_times.py --out figures/thesis/ex44_runtime_one_batch
'''
import argparse
import os

import pandas as pd

from analyze_hypervolume import infer_instance_class

REGISTRY = 'results/approximations/ex44_runtime_one_batch'
FIGURES = {
    'ch5_pure_cx/pure-cx-vs-usgs-pre-times.csv': (['UNION', 'INTER', 'XOR', 'USGS-PRE'], {}),
    'ch7_hybrid/hybrid-vs-pure-times.csv': (['UNION', 'INTER', 'XOR', 'USGS-PRE', 'HYB-XCX'],
                                            {'HYB-XCX': 'HYBRID-0.4'}),
    'ch9_sampled/hy-s-vs-hy-times.csv': (['HYB-UCX-S', 'HYB-XCX-S', 'HYB-XCX', 'USGS-PRE'], {}),
}


def load_times(registry):
    design = pd.read_csv(os.path.join(registry, 'design.csv'))
    rows = []
    for _, r in design.iterrows():
        path = os.path.join(registry, 'experiments', str(r['jobid']))
        rows.append({'class': infer_instance_class(r['instance']), 'instance': r['instance'], 'repl': int(r['repl']),
                     'algorithm': r['config'],
                     'wall': float(open(os.path.join(path, 'runtime.csv')).read()),
                     'cpu': float(open(os.path.join(path, 'cpu_time.csv')).read())})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--registry', default = REGISTRY)
    parser.add_argument('--out', required = True)
    args = parser.parse_args()
    times = load_times(args.registry)
    assert len(times) == 5600 and times['cpu'].notna().all(), 'ex44 incomplete'
    for rel, (configs, rename) in FIGURES.items():
        sub = times[times['algorithm'].isin(configs)].copy()
        sub['algorithm'] = sub['algorithm'].replace(rename)
        path = os.path.join(args.out, rel)
        os.makedirs(os.path.dirname(path), exist_ok = True)
        sub.to_csv(path, index = False)
        print(path, len(sub), sub['algorithm'].value_counts().to_dict())


if __name__ == '__main__':
    main()
