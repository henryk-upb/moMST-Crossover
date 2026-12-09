#!/usr/bin/env python
'''
Average CPU time per run, grouped by instance class: one group of bars per class (C1 to C4),
one bar per configuration (colour as in all thesis figures, USGS-PRE first), legend on top.
Error bars show the standard deviation over all runs of a class.

Input: the <prefix>-times.csv written by analyze_progress_and_runtime.py
(columns class, instance, repl, algorithm, wall, cpu).

Usage:
  python analysis/plot_runtime_by_class.py figures/thesis/ex20_sampled_hybrids/hy-s-vs-hy-usgs-times.csv \
      --experiment ex20_sampled_hybrids --prefix hy-s-vs-hy-usgs \
      --thesis-dir ../moMST-Crossover-LaTeX/figures
'''

import argparse
import os
import shutil

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.transforms

from analyze_hypervolume import archive_generic_run
from make_thesis_figures_operators import styles, display_name, FONT, INK, MUTED, GRID


def plot(times, out_base, value = 'cpu', ratio_table = False):
    """ratio_table: table below the bars with the mean CPU time per class relative to USGS-PRE (= 1.00)."""
    order, style = styles(times['algorithm'].unique())
    if 'USGS-PRE' in order:
        order = ['USGS-PRE'] + [a for a in order if a != 'USGS-PRE']
    classes = sorted(times['class'].unique())
    mean = times.groupby(['class', 'algorithm'])[value].mean()
    std = times.groupby(['class', 'algorithm'])[value].std()

    plt.rcParams.update({'font.size': FONT, 'axes.labelsize': FONT, 'xtick.labelsize': FONT,
                         'ytick.labelsize': FONT - 1, 'legend.fontsize': FONT - 0.5, 'axes.linewidth': 0.6})
    if ratio_table and 'USGS-PRE' in order:
        # bars on top, a separate axes below for the table, so the table does not squeeze the bars
        row_h = 0.19
        fig = plt.figure(figsize = (5.0, 2.6 + row_h * (len(order) + 1.5)))
        gs = fig.add_gridspec(2, 1, height_ratios = [2.6, row_h * (len(order) + 1)], hspace = 0.18)
        ax, tax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    else:
        fig, ax = plt.subplots(figsize = (5.0, 2.6))
        tax = None
    group_width = 0.8
    width = group_width / len(order)
    x = np.arange(len(classes))
    for i, algo in enumerate(order):
        heights = [mean.get((cls, algo), np.nan) for cls in classes]
        errors = [std.get((cls, algo), np.nan) for cls in classes]
        pos = x - group_width / 2 + (i + 0.5) * width
        ax.bar(pos, heights, width = width, color = style[algo][0], edgecolor = 'white', linewidth = 1.0,
               label = display_name(algo), zorder = 2)
        # error bars: standard deviation over all runs of the class (10 instances x repetitions)
        ax.errorbar(pos, heights, yerr = errors, fmt = 'none', ecolor = INK, elinewidth = 0.6,
                    capsize = 1.5, capthick = 0.6, zorder = 3)

    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_xlim(-0.5, len(classes) - 0.5)
    if tax is not None:
        # table below the bars, drawn as text: one column per class (aligned with the bar groups),
        # one row per configuration, a coloured square instead of coloured text, thin rules only
        n = len(order)
        tax.set_xlim(ax.get_xlim())
        tax.set_ylim(n + 1.0, -0.1)
        tax.axis('off')
        label_tf = matplotlib.transforms.blended_transform_factory(tax.transAxes, tax.transData)
        tax.text(0, 0.25, 'Relative CPU time (USGS-PRE = 1.00)', transform = label_tf, ha = 'left', va = 'center',
                 fontsize = FONT - 1, color = MUTED)
        rule = dict(color = MUTED, linewidth = 0.6, clip_on = False)
        tax.plot([0, 1], [0.75, 0.75], transform = label_tf, **rule)
        tax.plot([0, 1], [n + 0.95, n + 0.95], transform = label_tf, **rule)
        for r, algo in enumerate(order):
            y = r + 1.35
            base = algo == 'USGS-PRE'
            tax.text(-0.035, y, display_name(algo), transform = label_tf, ha = 'right', va = 'center',
                     fontsize = FONT - 1, color = INK)
            tax.plot([-0.018], [y], transform = label_tf, marker = 's', markersize = 4.5,
                     color = style[algo][0], clip_on = False)
            for k, cls in enumerate(classes):
                ratio = mean.get((cls, algo), np.nan) / mean.get((cls, 'USGS-PRE'), np.nan)
                tax.text(k, y, f'{ratio:.2f}', ha = 'center', va = 'center', fontsize = FONT - 1,
                         color = MUTED if base else INK)
    ax.set_ylabel('Average CPU time per run (s)', labelpad = 2)
    ax.set_ylim(0, (mean + std).max() * 1.05)
    ax.grid(True, axis = 'y', color = GRID, linewidth = 0.5, zorder = 0)
    ax.set_axisbelow(True)
    ax.tick_params(axis = 'x', length = 0, colors = INK, pad = 3)
    ax.tick_params(axis = 'y', length = 2, width = 0.5, colors = MUTED, pad = 2)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.legend(loc = 'lower center', bbox_to_anchor = (0.5, 1.0), ncol = len(order), frameon = False,
              handlelength = 1.2, handletextpad = 0.4, columnspacing = 1.2)
    if tax is None:
        fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out_base}.{ext}', dpi = 300, bbox_inches = 'tight', pad_inches = 0.03)
    plt.close(fig)

    table = mean.unstack('algorithm')[order]
    return table


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('times_csv')
    parser.add_argument('--experiment', required = True, help = 'registry name, used for the archive folder')
    parser.add_argument('--prefix', required = True)
    parser.add_argument('--out', default = None, help = 'default: directory of times_csv')
    parser.add_argument('--thesis-dir', default = None, help = 'also copy the PDF there')
    parser.add_argument('--archive-dir', default = 'analysis_log')
    parser.add_argument('--no-archive', action = 'store_true')
    parser.add_argument('--ratio-table', action = 'store_true',
                        help = 'add a table below the bars with the CPU time relative to USGS-PRE (= 1.00) per class')
    parser.add_argument('--note', default = '')
    args = parser.parse_args()

    times = pd.read_csv(args.times_csv)
    out_dir = args.out or os.path.dirname(args.times_csv)
    out_base = os.path.join(out_dir, f'{args.prefix}-runtime-by-class')
    table = plot(times, out_base, ratio_table = args.ratio_table)
    table_path = f'{out_base}.csv'
    table.to_csv(table_path, float_format = '%.3f')
    print(table.round(2).to_string())
    print('written:', f'{out_base}.pdf', f'{out_base}.png', table_path, sep = '\n  ')

    if args.thesis_dir:
        shutil.copy(f'{out_base}.pdf', args.thesis_dir)
        print(f'copied to {args.thesis_dir}')

    if not args.no_archive:
        entry_dir = archive_generic_run(
            args.archive_dir, args.experiment, 'runtime_by_class',
            title = 'Average CPU time per run by instance class', note = args.note,
            copy_paths = [f'{out_base}.pdf', f'{out_base}.png', table_path],
            changelog_header = '| Datum | Commit | Abbildungen | Notiz |\n|---|---|---|---|\n',
            row_template = '| [{timestamp}]({rel_dir}/summary.md) | {commit_label} | {figures} | {note} |',
            changelog_rows = [{'figures': 'runtime-by-class'}])
        print(f'archived in: {entry_dir}')


if __name__ == '__main__':
    main()
