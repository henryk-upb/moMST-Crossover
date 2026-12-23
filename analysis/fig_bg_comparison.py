#!/usr/bin/env python
'''
ex09: readable figures and WMW tables for the comparison of all Bossek & Grimme mutation
operators against UCX, XCX-S and HY-UCX-S. Reads the outputs of fig_progress_and_runtime.py
(checkpoint-hv csv) and stats_wilcoxon_per_instance.py (tests csv, Holm over all 11 configurations),
so the test results are exactly the archived ones.

Writes to figures/thesis/ex09_bossek_grimme_comparison/readable/:
  * bg-rel-hv-progress-all:   mean relative HV over the generations, all 11 operators
                              (own operators solid, Bossek & Grimme dashed)
  * bg-rel-hv-progress-top:   the same for the six strongest operators only, zoomed in
  * bg-wmw-summary-table:     per class: on how many of the 10 instances each own operator is
                              significantly better / worse than each Bossek & Grimme operator
  * bg-wmw-table-part1/part2: per-instance table (mean, sd, X^+) split into two parts with the
                              numbering of all 11 configurations kept

Usage:
  python analysis/fig_bg_comparison.py
'''

import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats_render_wmw_table import render as render_table
from lib_hypervolume import archive_generic_run

BASE = 'figures/thesis/ex09_bossek_grimme_comparison'
OUT = os.path.join(BASE, 'readable')
CSV_HV = os.path.join(BASE, 'bg-comparison-checkpoint-hv.csv')
CSV_TESTS = os.path.join(BASE, 'wmw', 'bg-comparison-wmw-tests.csv')

OURS = ['HYB-UCX-S', 'XCX-S', 'UCX']
BG = ['USGS-PRE', 'USGS-F', 'USGS', 'IF-G', 'IF-L', 'SGS', 'EX', 'RW']
ORDER = OURS + BG
TOP = ['HYB-UCX-S', 'XCX-S', 'UCX', 'USGS-PRE', 'IF-G', 'SGS']
NAMES = {'HYB-UCX-S': 'HY-UCX-S$_{0.4}$', 'XCX-S': 'XCX-S', 'UCX': 'UCX'}
NAME = lambda a: NAMES.get(a, a)
STYLE = {   # colour, marker; own operators solid, Bossek & Grimme dashed
    'HYB-UCX-S': ('#2a78d6', 'o'), 'XCX-S': ('#1baf7a', 's'), 'UCX': ('#4a3aa7', '^'),
    'USGS-PRE': ('#eb6834', 'D'), 'USGS-F': ('#eda100', 'v'), 'USGS': ('#8c8b87', 'P'),
    'IF-G': ('#c2185b', 'X'), 'IF-L': ('#6d4c41', '<'), 'SGS': ('#00838f', '>'),
    'EX': ('#9e9d24', 'h'), 'RW': ('#0b0b0b', '*')}
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
CLASSES = ['C1', 'C2', 'C3', 'C4']


def progress(df, algos, out_base, zoom):
    d = df[df["algorithm"].isin(algos)]
    if zoom:
        d = d[d["gen"] >= 10]   # the initial population (gen 0) lies far below the zoomed axis
    agg = d.groupby(['class', 'algorithm', 'gen'])['rel_hv'].mean().reset_index()
    fig, axes = plt.subplots(2, 2, figsize = (7.1, 5.6))
    for ax, cls in zip(axes.flat, CLASSES):
        sub = agg[agg['class'] == cls]
        for a in algos:
            line = sub[sub['algorithm'] == a].sort_values('gen')
            color, marker = STYLE[a]
            ax.plot(line['gen'], line['rel_hv'], color = color, marker = marker, markersize = 3.5,
                    linewidth = 1.3, linestyle = '-' if a in OURS else '--', label = NAME(a))
        if zoom:
            lo = sub['rel_hv'].min()   # every plotted point stays inside the axis
            ax.set_ylim(max(lo - 1.5, 0), 100.5)
        ax.set_title(cls, loc = 'left', fontweight = 'bold', fontsize = 11, color = INK)
        ax.set_xlim(0, 102)
        ax.set_xticks(range(0, 101, 20))
        ax.grid(color = GRID, linewidth = 0.6)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors = MUTED, labelsize = 9)
    for ax in axes[1]:
        ax.set_xlabel('Generation', fontsize = 10)
    for ax in axes[:, 0]:
        ax.set_ylabel('Relative HV (%)', fontsize = 10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc = 'lower center', ncol = 6 if len(algos) <= 6 else 4, frameon = False,
               fontsize = 9, handlelength = 2.6, bbox_to_anchor = (0.5, 0))
    rows = 1 if len(algos) <= 6 else 3
    fig.tight_layout(rect = (0, 0.035 * rows + 0.02, 1, 1))
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out_base}.{ext}', dpi = 300)
    plt.close(fig)


def fmt(x):
    return f'{x:.2f}'


def instance_table(df, tests, algos, idx, caption):
    final = df[df['gen'] == df['gen'].max()]
    agg = final.groupby(['instance', 'algorithm'])['rel_hv'].agg(['mean', 'std'])
    out = ['\\begin{table}[p]', '\\centering', '\\scriptsize', f'\\caption{{{caption}}}',
           '\\setlength{\\tabcolsep}{3pt}', '\\resizebox{\\textwidth}{!}{%',
           '\\begin{tabular}{cr' + 'rl' * len(algos) + '}', '\\toprule',
           ' & & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{\\textbf{{{NAME(a)} ({idx[a]})}}}}' for a in algos) + ' \\\\',
           ' '.join(f'\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}' for i in range(len(algos))),
           'Class & $I$ & ' + ' & '.join(['mean $\\pm$ sd & stat'] * len(algos)) + ' \\\\']
    insts = final[['instance', 'class']].drop_duplicates()
    insts = insts.assign(no = insts['instance'].str.extract(r'_(\d+)\.graph$')[0].astype(int)).sort_values(['class', 'no'])
    sig = tests[tests['significant']]
    for cls, block in insts.groupby('class'):
        out.append('\\midrule')
        for k, (_, row) in enumerate(block.iterrows()):
            a_ = agg.loc[row['instance']]
            best = round(a_['mean'].max(), 2)   # best over ALL 11 configurations
            t = sig[sig['instance'] == row['instance']]
            cells = []
            for a in algos:
                m = fmt(a_.loc[a, 'mean'])
                if round(a_.loc[a, 'mean'], 2) == best:
                    m = f'\\textbf{{{m}}}'
                beaten = sorted(idx[b] for b in t.loc[t['A'] == a, 'B'])
                cells += [f'{m} $\\pm$ {fmt(a_.loc[a, "std"])}',
                          '$' + ','.join(f'{b}^{{+}}' for b in beaten) + '$' if beaten else '']
            first = f'\\multirow{{{len(block)}}}{{*}}{{{cls}}}' if k == 0 else ''
            out.append(f'{first} & {row["no"]} & ' + ' & '.join(cells) + ' \\\\')
    out += ['\\bottomrule', '\\end{tabular}%', '}', '\\end{table}']
    return '\n'.join(out)


def summary_table(tests):
    sig = tests[tests['significant']]
    cnt = lambda a, b, c: len(sig[(sig['A'] == a) & (sig['B'] == b) & (sig['cls'] == c)])
    cap = ('Summary of the one-sided Wilcoxon-Mann-Whitney tests with Bonferroni-Holm adjustment (over all 11 '
           'configurations per instance) after 100 generations, $\\alpha = 0.05$. Every cell shows on how many of the '
           '10 instances of a class our operator is significantly better / significantly worse than the mutation '
           'operator of Bossek \\& Grimme.')
    out = ['\\begin{table}[p]', '\\centering', '\\small', f'\\caption{{{cap}}}', '\\setlength{\\tabcolsep}{4pt}',
           '\\begin{tabular}{l' + 'cccc' * len(OURS) + '}', '\\toprule',
           ' & ' + ' & '.join(f'\\multicolumn{{4}}{{c}}{{\\textbf{{{NAME(a)}}}}}' for a in OURS) + ' \\\\',
           ' '.join(f'\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}' for i in range(len(OURS))),
           'vs. & ' + ' & '.join(CLASSES * len(OURS)) + ' \\\\', '\\midrule']
    for b in BG:
        cells = [f'{cnt(a, b, c)}/{cnt(b, a, c)}' for a in OURS for c in CLASSES]
        out.append(f'{b} & ' + ' & '.join(cells) + ' \\\\')
    out += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    return '\n'.join(out)


def main():
    global BASE, OUT, CSV_HV, CSV_TESTS
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default = BASE, help = 'folder with bg-comparison-checkpoint-hv.csv and wmw/ (e.g. ex06)')
    ap.add_argument('--archive-dir', default = 'analysis_log')
    args = ap.parse_args()
    BASE = args.base
    OUT = os.path.join(BASE, 'readable')
    CSV_HV = os.path.join(BASE, 'bg-comparison-checkpoint-hv.csv')
    CSV_TESTS = os.path.join(BASE, 'wmw', 'bg-comparison-wmw-tests.csv')
    os.makedirs(OUT, exist_ok = True)
    df = pd.read_csv(CSV_HV)
    tests = pd.read_csv(CSV_TESTS)
    written = []
    for name, algos, zoom in (('bg-rel-hv-progress-all', ORDER, False), ('bg-rel-hv-progress-top', TOP, True)):
        base = os.path.join(OUT, name)
        progress(df, algos, base, zoom)
        written += [base + '.pdf', base + '.png']
    idx = {a: i + 1 for i, a in enumerate(ORDER)}
    cap = ('Results of one-sided Wilcoxon-Mann-Whitney tests with Bonferroni-Holm adjustment (over all 11 '
           'configurations) after 100 generations, $\\alpha = 0.05$, part {p} of 2. Mean and standard deviation '
           '(\\textbf{{sd}}) of the relative HV (\\%) over 10 repetitions; the highest mean of all 11 configurations is '
           'displayed in \\textbf{{bold-face}}. An entry $X^{{+}}$ in the column of an operator means that this operator '
           'reaches a significantly higher relative HV than operator $X$.')
    tables = {'bg-wmw-summary-table': summary_table(tests),
              'bg-wmw-table-part1': instance_table(df, tests, ORDER[:6], idx, cap.format(p = 1)),
              'bg-wmw-table-part2': instance_table(df, tests, ORDER[6:], idx, cap.format(p = 2))}
    for name, tex in tables.items():
        path = os.path.join(OUT, name + '.tex')
        with open(path, 'w') as f:
            f.write(tex)
        written += [path, render_table(path)]
    print('written:', *written, sep = '\n  ')
    entry = archive_generic_run(
        args.archive_dir, 'ex09_bossek_grimme_comparison', 'readable_figures_tables',
        title = 'Bossek & Grimme vs. own operators: readable HV growth and WMW tables',
        note = 'rel. HV growth (all / top 6), WMW summary and per-instance table in two parts',
        copy_paths = written,
        changelog_header = '| Datum | Commit | Abbildungen | Notiz |\n|---|---|---|---|\n',
        row_template = '| [{timestamp}]({rel_dir}/summary.md) | {commit_label} | {figures} | {note} |',
        changelog_rows = [{'figures': 'rel-hv-progress-all/top, wmw-summary, wmw-table part 1/2'}])
    print(f'archived in: {entry}')


if __name__ == '__main__':
    main()
