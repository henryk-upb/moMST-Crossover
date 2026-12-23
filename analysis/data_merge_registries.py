#!/usr/bin/env python
'''
Merges repetitions 1-10 and 11-20 of the thesis experiments into one registry each (2026-12-09),
so that every analysis script works unchanged on 20 repetitions.

Output: results/approximations_20reps/<name>/design.csv + experiments/<jobid> as relative symlinks
to the original job folders (no copies, originals untouched). The folder is outside
results/approximations/, so data_reference_fronts.py does not scan the jobs twice.

The design.csv keeps the algorithm column name of the main registry (e.g. 'operator' in ex10);
configuration names of the extra registry are mapped with RENAME (only mapped ones are taken).

  python analysis/data_merge_registries.py            # all merges whose sources exist
  python analysis/data_merge_registries.py ex10 ex20  # only these
'''
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'results', 'approximations')
DST = os.path.join(ROOT, 'results', 'approximations_20reps')

EX26 = 'ex26_twenty_repetitions'
SAME = lambda *names: {n: n for n in names}

# name: (main registry reps 1-10, extra registry reps 11-20, {extra name -> main name} or None = all)
MERGES = {
    'ex10': ('ex10_pure_cx_vs_usgs_pre', EX26, SAME('UNION', 'INTER', 'XOR', 'USGS-PRE')),
    'ex18': ('ex18_sampled_cx_vs_hybrid', EX26, {**SAME('UNION-S', 'INTER-S', 'XOR-S', 'USGS-PRE', 'XOR'),
                                                 'HYB-XCX': 'HYBRID-0.4'}),
    'ex19': ('ex19_hybrid_vs_pure_runtime', EX26, {**SAME('UNION', 'INTER', 'XOR', 'USGS-PRE'),
                                                   'HYB-XCX': 'HYBRID-0.4'}),
    'ex20': ('ex20_sampled_hybrids', EX26, SAME('HYB-UCX-S', 'HYB-XCX-S', 'HYB-XCX', 'USGS-PRE')),
    'ex17': ('ex17_pc_sweep_exact_xor_all', 'ex39_pc_sweep_exact_xor_all_r11_20', None),
    'ex30': ('ex30_bossek_grimme_comparison', 'ex40_bossek_grimme_comparison_r11_20', None),
    'ex32': ('ex32_long_run_all_instances', 'ex41_long_run_all_instances_r11_20', None),
    'ex36': ('ex36_long_run_hy_xcx', 'ex42_long_run_hy_xcx_r11_20', None),
}


def algo_col(df):
    cols = [c for c in df.columns if c not in ('jobid', 'instance', 'repl')]
    assert len(cols) == 1, f'expected one algorithm column, got {cols}'
    return cols[0]


def done(reg, jobid):
    return os.path.isfile(os.path.join(SRC, reg, 'experiments', str(jobid), 'pf.csv'))


def merge(name, main, extra, rename):
    d_main = pd.read_csv(os.path.join(SRC, main, 'design.csv'))
    d_extra = pd.read_csv(os.path.join(SRC, extra, 'design.csv'))
    col, col_x = algo_col(d_main), algo_col(d_extra)
    if rename is not None:
        d_extra = d_extra[d_extra[col_x].isin(rename)].copy()
        d_extra[col_x] = d_extra[col_x].map(rename)
    d_extra = d_extra.rename(columns = {col_x: col})
    # dtype of p_crossover etc.: compare as strings
    d_main[col], d_extra[col] = d_main[col].astype(str), d_extra[col].astype(str)

    # main configurations without reps 11-20 (e.g. HYB-ICX-S in ex20) are dropped, so every
    # configuration in the merged registry has the same number of repetitions
    keep = set(d_extra[col])
    dropped = sorted(set(d_main[col]) - keep)
    d_main = d_main[d_main[col].isin(keep)]

    assert set(d_main['repl']).isdisjoint(d_extra['repl']), 'repetitions overlap'
    assert set(d_main['instance']) == set(d_extra['instance']), 'different instance sets'

    missing = [(r, j) for r, d in ((main, d_main), (extra, d_extra)) for j in d['jobid'] if not done(r, j)]
    if missing:
        print(f'  ! {len(missing)} jobs without pf.csv (still running or failed), e.g. {missing[:3]}')

    out = os.path.join(DST, f'{name}_20reps')
    os.makedirs(os.path.join(out, 'experiments'), exist_ok = True)
    rows, new_id = [], 0
    for reg, d in ((main, d_main), (extra, d_extra)):
        for r in d.itertuples(index = False):
            if not done(reg, r.jobid):
                continue
            new_id += 1
            link = os.path.join(out, 'experiments', str(new_id))
            target = os.path.relpath(os.path.join(SRC, reg, 'experiments', str(r.jobid)), os.path.dirname(link))
            if os.path.lexists(link):
                os.unlink(link)
            os.symlink(target, link)
            rows.append({'jobid': new_id, 'instance': r.instance, col: getattr(r, col), 'repl': r.repl,
                         'source': f'{reg}/{r.jobid}'})
    design = pd.DataFrame(rows)
    design[['jobid', 'instance', col, 'repl']].to_csv(os.path.join(out, 'design.csv'), index = False)
    design.to_csv(os.path.join(out, 'sources.csv'), index = False)

    reps = design.groupby([col, 'instance'])['repl'].nunique()
    print(f'{name}: {len(design)} jobs -> {os.path.relpath(out, ROOT)}  '
          f'(repetitions per configuration and instance: min {reps.min()}, max {reps.max()})'
          + (f', dropped (no reps 11-20): {dropped}' if dropped else ''))


if __name__ == '__main__':
    names = sys.argv[1:] or list(MERGES)
    for n in names:
        main, extra, rename = MERGES[n]
        if not all(os.path.isfile(os.path.join(SRC, r, 'design.csv')) for r in (main, extra)):
            print(f'{n}: skipped, {extra} not there yet')
            continue
        merge(n, main, extra, rename)
