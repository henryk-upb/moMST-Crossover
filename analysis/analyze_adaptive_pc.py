#!/usr/bin/env python
'''
Adaptive p_c (ex25, adaptive_hybrid_runner_expyrimenter.py): how p_c develops and whether the
adaptation beats the fixed p_c = 0.4.

  * <prefix>-pc-trajectory: one panel per class, mean p_c over the generations (band: quartiles)
    per adaptive configuration; colour = crossover, solid = survivor counts (-ADAPT, NSGA-IIa),
    dashed = survivors per produced offspring (-ADAPT-R); dotted grey line: the fixed p_c = 0.4
  * <prefix>-tests.csv: per class and crossover, adaptive vs. the fixed hybrid with the same
    crossover, paired over the (instance, repl) blocks (common random numbers):
      - final:   relative HV after the last generation
      - anytime: relative HV averaged over all logged generations > 0 (area under the curve)
    median difference (percentage points), wins/losses and Wilcoxon signed-rank p-value,
    Holm-corrected within each class and measure.

Relative HV against the shared reference front (reference_fronts.py).

Usage:
  python analysis/analyze_adaptive_pc.py results/approximations/ex25_adaptive_hybrid --prefix adaptive-hybrid
'''

import argparse
import glob
import os
import shutil

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon

from analyze_hypervolume import read_params, infer_instance_class, holm_correction, archive_generic_run
from analyze_edge_diversity import set_gen_axis
from analyze_progress_and_runtime import load
from make_thesis_figures_operators import new_grid, finish, display_name, PALETTE, MUTED

# crossover -> (fixed configuration, colour as in the other thesis figures)
CROSSOVERS = {'UCX-S': ('HYB-UCX-S', PALETTE[0]), 'XCX-S': ('HYB-XCX-S', PALETTE[2]), 'XCX': ('HYB-XCX', PALETTE[4])}
VARIANTS = {'-ADAPT': '-', '-ADAPT-R': '--'}
FIXED_PC = 0.4


def load_pc(registry):
    records = []
    for r in read_params(os.path.join(registry, 'design.csv')):
        path = os.path.join(registry, 'experiments', r['jobid'], 'pc_schedule.csv')
        if os.path.exists(path):
            d = pd.read_csv(path)
            d['class'], d['config'], d['instance'], d['repl'] = infer_instance_class(r['instance']), r['config'], r['instance'], int(r['repl'])
            records.append(d)
    return pd.concat(records, ignore_index = True)


def plot_pc(pc, out_base):
    agg = pc.groupby(['class', 'config', 'gen'])['p_crossover'].agg(
        mean = 'mean', q25 = lambda s: s.quantile(0.25), q75 = lambda s: s.quantile(0.75)).reset_index()
    classes = sorted(agg['class'].unique())
    fig, axes = new_grid(classes)
    for ax, cls in zip(axes.flat, classes):
        for cx, (_, color) in CROSSOVERS.items():
            for suffix, ls in VARIANTS.items():
                sub = agg[(agg['class'] == cls) & (agg['config'] == f'HYB-{cx}{suffix}')]
                ax.plot(sub['gen'], sub['mean'], color = color, linestyle = ls, linewidth = 0.9)
                ax.fill_between(sub['gen'], sub['q25'], sub['q75'], color = color, alpha = 0.10, linewidth = 0)
        ax.axhline(FIXED_PC, color = MUTED, linestyle = ':', linewidth = 0.8)
        ax.set_ylim(0.05, 0.95)
        set_gen_axis(ax, int(agg['gen'].max()))
    for ax in axes[-1]:
        ax.set_xlabel('Generation', labelpad = 1)
    for ax in axes[:, 0]:
        ax.set_ylabel('$p_c$', labelpad = 1)
    handles = [Line2D([], [], color = color, linewidth = 1.2) for _, color in CROSSOVERS.values()] \
            + [Line2D([], [], color = MUTED, linestyle = ls, linewidth = 1) for ls in VARIANTS.values()]
    labels = [display_name(fixed).split('$')[0] for fixed, _ in CROSSOVERS.values()] \
           + ['counts (ad)', 'rate (ad,r)']
    finish(fig, axes, handles, labels, out_base, ncol = 3)


def tests(df):
    last = df['gen'].max()
    final = df[df['gen'] == last].set_index(['class', 'instance', 'repl', 'algorithm'])['rel_hv']
    anytime = df[df['gen'] > 0].groupby(['class', 'instance', 'repl', 'algorithm'])['rel_hv'].mean()
    rows = []
    for measure, values in (('final', final), ('anytime', anytime)):
        wide = values.unstack('algorithm')
        for cls, block in wide.groupby(level = 'class'):
            for cx, (fixed, _) in CROSSOVERS.items():
                for suffix in VARIANTS:
                    adapt = f'HYB-{cx}{suffix}'
                    d = (block[adapt] - block[fixed]).dropna()
                    p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
                    rows.append(dict(measure = measure, **{'class': cls}, adaptive = adapt, fixed = fixed,
                                     median_adaptive = block[adapt].median(), median_fixed = block[fixed].median(),
                                     median_diff_pp = d.median(), mean_diff_pp = d.mean(),
                                     wins = int((d > 0).sum()), losses = int((d < 0).sum()), p = p))
    res = pd.DataFrame(rows)
    res['p_holm'] = res.groupby(['measure', 'class'])['p'].transform(lambda s: holm_correction(list(s)))
    return res


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('registry')
    parser.add_argument('--prefix', default = 'adaptive-hybrid')
    parser.add_argument('--out', default = None, help = 'default: figures/thesis/<registry name>')
    parser.add_argument('--thesis-dir', default = None)
    parser.add_argument('--archive-dir', default = 'analysis_log')
    parser.add_argument('--no-archive', action = 'store_true')
    parser.add_argument('--note', default = '')
    args = parser.parse_args()

    label = os.path.basename(os.path.normpath(args.registry))
    out_dir = args.out or os.path.join('figures', 'thesis', label)
    os.makedirs(out_dir, exist_ok = True)

    pc = load_pc(args.registry)
    pc_base = os.path.join(out_dir, f'{args.prefix}-pc-trajectory')
    plot_pc(pc, pc_base)
    pc_summary = pc.groupby(['class', 'config'])['p_crossover'].agg(
        mean = 'mean', at_gen10 = lambda s: np.nan, share_at_bound = lambda s: ((s <= 0.1 + 1e-9) | (s >= 0.9 - 1e-9)).mean())
    for (cls, cfg), sub in pc.groupby(['class', 'config']):
        for g in (10, 50, 100):
            pc_summary.loc[(cls, cfg), f'mean_gen{g}'] = sub.loc[sub['gen'] == g, 'p_crossover'].mean()
    pc_summary = pc_summary.drop(columns = 'at_gen10').reset_index()
    pc_csv = os.path.join(out_dir, f'{args.prefix}-pc-summary.csv')
    pc_summary.to_csv(pc_csv, index = False)
    print(pc_summary.round(3).to_string(index = False))

    df, _ = load(args.registry, 'config')
    res = tests(df)
    test_csv = os.path.join(out_dir, f'{args.prefix}-tests.csv')
    res.to_csv(test_csv, index = False)
    print(res.round(4).to_string(index = False))

    outputs = [f'{pc_base}.pdf', f'{pc_base}.png', pc_csv, test_csv]
    if args.thesis_dir:
        shutil.copy(f'{pc_base}.pdf', args.thesis_dir)
    if not args.no_archive:
        entry_dir = archive_generic_run(
            args.archive_dir, label, 'adaptive_pc',
            title = 'Adaptive p_c: trajectory and tests vs. fixed p_c', note = args.note, copy_paths = outputs,
            changelog_header = '| Datum | Commit | Ausgaben | Notiz |\n|---|---|---|---|\n',
            row_template = '| [{timestamp}]({rel_dir}/summary.md) | {commit_label} | {outputs} | {note} |',
            changelog_rows = [{'outputs': f'{args.prefix}-pc-trajectory, -pc-summary, -tests'}])
        print(f'archived in: {entry_dir}')


if __name__ == '__main__':
    main()
