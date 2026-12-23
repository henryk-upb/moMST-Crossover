#!/usr/bin/env python
'''
Fig. A.1 with the Bossek & Grimme mutation operators only (no crossover, no hybrid).
Uses progress() from plot_bg_comparison.py on the same checkpoint-hv csv, so the curves are
identical to the full figure. All lines are solid, since no own operator is shown.

Usage:
  python analysis/plot_bg_mutation_only.py --base <folder with bg-comparison-checkpoint-hv.csv>
'''

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_bg_comparison as bg
from analyze_hypervolume import archive_generic_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required = True)
    ap.add_argument('--archive-dir', default = 'analysis_log')
    ap.add_argument('--note', default = '')
    args = ap.parse_args()
    out_dir = os.path.join(args.base, 'mutation_only')
    os.makedirs(out_dir, exist_ok = True)
    df = pd.read_csv(os.path.join(args.base, 'bg-comparison-checkpoint-hv.csv'))
    bg.OURS = list(bg.BG)   # solid lines for all shown operators
    out_base = os.path.join(out_dir, 'bg-rel-hv-progress-mutation-only')
    bg.progress(df, bg.BG, out_base, zoom = False)
    written = [f'{out_base}.{e}' for e in ('pdf', 'png')]
    print('written:', *written, sep = '\n  ')
    entry = archive_generic_run(
        args.archive_dir, os.path.basename(os.path.normpath(args.base)), 'bg_mutation_only',
        title = 'Fig. A.1: Bossek & Grimme mutation operators only', note = args.note,
        copy_paths = written,
        changelog_header = '| Datum | Commit | Notiz |\n|---|---|---|\n',
        row_template = '| [{timestamp}]({rel_dir}/summary.md) | {commit_label} | {note} |',
        changelog_rows = [{}])
    print(f'archived in: {entry}')


if __name__ == '__main__':
    main()
