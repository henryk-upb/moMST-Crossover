#!/usr/bin/env python
'''
ex28: figures comparing the sampled CX operators with sigma = 100 (ex28) against sigma = 50
(pure: ex18, hybrids: ex20). Same seeds, so the runs can be combined. Ranks are recomputed among
the configurations of each group in every (instance, repl, gen) block. No runtime figures: ex28
ran under different machine conditions than ex18/ex20.

Usage:
  python analysis/plot_sigma100_comparison.py
'''

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_progress_and_runtime import load, line_panels, final_boxplot, final_ecdf
from analyze_hypervolume import archive_generic_run

R = 'results/approximations/'
OUT = 'figures/thesis/ex28_sampled_sigma100'
GROUPS = {
    'sampled-cx-sigma100': [('ex28_sampled_sigma100', 'config', ['UNION-S100', 'INTER-S100', 'XOR-S100']),
                            ('ex18_sampled_cx_vs_hybrid', 'operator', ['UNION-S', 'INTER-S', 'XOR-S'])],
    'hy-s-sigma100': [('ex28_sampled_sigma100', 'config', ['HYB-UCX-S100', 'HYB-XCX-S100']),
                      ('ex20_sampled_hybrids', 'config', ['HYB-UCX-S', 'HYB-XCX-S', 'USGS-PRE'])],
}


def main():
    os.makedirs(OUT, exist_ok = True)
    written = []
    for prefix, sources in GROUPS.items():
        df = pd.concat([load(R + reg, col, only)[0] for reg, col, only in sources], ignore_index = True)
        df['rank'] = df.groupby(['instance', 'repl', 'gen'])['rel_hv'].rank(ascending = False, method = 'average')
        base = lambda name: os.path.join(OUT, f'{prefix}-{name}')
        line_panels(df, 'rel_hv', 'Relative HV (%)', base('rel-hv-progress'), start_gen = 10)
        line_panels(df, 'rank', 'Mean rank', base('rank-progress'), band = False, start_gen = 10, invert = True)
        final_boxplot(df, base('final-boxplot'))
        final_ecdf(df, base('final-ecdf'))
        df.to_csv(base('checkpoint-hv') + '.csv', index = False)
        written += [f'{base(n)}.{e}' for n in ('rel-hv-progress', 'rank-progress', 'final-boxplot', 'final-ecdf')
                    for e in ('pdf', 'png')] + [base('checkpoint-hv') + '.csv']
    print('written:', *written, sep = '\n  ')
    entry = archive_generic_run(
        'analysis_log', 'ex28_sampled_sigma100', 'sigma100_comparison',
        title = 'Sampled CX sigma = 100 vs. 50: progress, ranks, final HV', note = 'figures for the WMW comparison',
        copy_paths = written,
        changelog_header = '| Datum | Commit | Abbildungen | Notiz |\n|---|---|---|---|\n',
        row_template = '| [{timestamp}]({rel_dir}/summary.md) | {commit_label} | {figures} | {note} |',
        changelog_rows = [{'figures': 'rel-hv-progress, rank-progress, final-boxplot, final-ecdf'}])
    print(f'archived in: {entry}')


if __name__ == '__main__':
    main()
