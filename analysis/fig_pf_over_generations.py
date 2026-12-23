#!/usr/bin/env python
'''
Pareto front approximation of several configurations at selected generations, one instance per
class (chosen like make_thesis_figures_operators.py --seed, or given via --instances), in the
compact thesis style of make_thesis_figures_operators.py.

Grid: one column per class, one row per generation. Within a column all panels share the axis
limits, so the progress of the fronts over the generations is visible. Per configuration the
non-dominated points of the population of ONE repetition (--repl) are drawn.

Usage:
  python analysis/plot_pf_over_generations.py results/approximations/ex20_sampled_hybrids \\
      --algo-col config --only HYB-UCX-S,HYB-XCX-S,HYB-XCX --gens 20,50,100 --prefix hy-s-vs-hy \\
      --thesis-dir ../moMST-Crossover-LaTeX/figures
'''

import argparse
import os
import shutil

import matplotlib
matplotlib.use('Agg')
from matplotlib.ticker import MaxNLocator

from analyze_hypervolume import read_params, collect_trajectories, infer_instance_class, archive_generic_run
from make_thesis_figures_operators import new_grid, finish, styles, choose_instances, MUTED, FONT


def non_dominated(points):
    '''Non-dominated points of a minimisation problem with two objectives, sorted by c1.'''
    front, best_c2 = [], float('inf')
    for c1, c2 in sorted(set(map(tuple, points))):
        if c2 < best_c2:
            front.append((c1, c2))
            best_c2 = c2
    return front


def plot(rows, registry, algo_col, chosen, gens, repl, only, out_base):
    classes = sorted(chosen)
    fig, axes = new_grid(classes, rows = len(gens), cols = len(classes), figsize = (7.1, 1.75 * len(gens) + 0.45))
    order = None
    handles = {}
    for col, cls in enumerate(classes):
        traj = collect_trajectories(rows, registry, chosen[cls], [algo_col])
        traj = {a: t for a, t in traj.items() if not only or a in only}
        order, style = styles(traj.keys())
        fronts = {(a, g): non_dominated(dict(traj[a])[str(repl)][g]) for a in order for g in gens}
        xs = [p[0] for f in fronts.values() for p in f]
        ys = [p[1] for f in fronts.values() for p in f]
        pad_x, pad_y = 0.04 * (max(xs) - min(xs)), 0.04 * (max(ys) - min(ys))
        for row, g in enumerate(gens):
            ax = axes[row, col]
            for a in order:
                color, marker = style[a]
                px, py = zip(*fronts[(a, g)])
                handles[a] = ax.scatter(px, py, s = 4, color = color, marker = marker, linewidths = 0)
            ax.set_xlim(min(xs) - pad_x, max(xs) + pad_x)
            ax.set_ylim(min(ys) - pad_y, max(ys) + pad_y)
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.ticklabel_format(axis = 'y', style = 'plain', useOffset = False)  # full numbers on the y-axis, no x10^3
            ax.xaxis.get_offset_text().set_fontsize(FONT - 2)
            ax.text(0.97, 0.95, f'Gen. {g}', transform = ax.transAxes, ha = 'right', va = 'top',
                    fontsize = FONT - 1, color = MUTED)
    for ax in axes[-1]:
        ax.set_xlabel('$c_1$', labelpad = 1)
    for ax in axes[:, 0]:
        ax.set_ylabel('$c_2$', labelpad = 1)
    finish(fig, axes, [handles[a] for a in order], order, out_base, ncol = len(order))


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('registry')
    parser.add_argument('--algo-col', default = 'operator')
    parser.add_argument('--only', default = None, help = 'comma-separated configurations (default: all)')
    parser.add_argument('--gens', default = '20,50,100')
    parser.add_argument('--repl', type = int, default = 1, help = 'repetition whose fronts are drawn (default: 1)')
    parser.add_argument('--seed', type = int, default = 1, help = 'seed for choosing one instance per class (default: 1)')
    parser.add_argument('--instances', default = None, help = 'comma-separated instance paths instead of --seed')
    parser.add_argument('--prefix', default = None)
    parser.add_argument('--out', default = None, help = 'default: figures/thesis/<registry name>')
    parser.add_argument('--thesis-dir', default = None, help = 'also copy the PDF there')
    parser.add_argument('--archive-dir', default = 'analysis_log')
    parser.add_argument('--no-archive', action = 'store_true')
    parser.add_argument('--note', default = '')
    args = parser.parse_args()

    label = os.path.basename(os.path.normpath(args.registry))
    prefix = args.prefix or label
    out_dir = args.out or os.path.join('figures', 'thesis', label)
    os.makedirs(out_dir, exist_ok = True)
    rows = read_params(os.path.join(args.registry, 'design.csv'))
    if args.instances:
        chosen = {infer_instance_class(i): i for i in args.instances.split(',')}
    else:
        chosen = choose_instances(rows, args.seed)
    for cls, inst in sorted(chosen.items()):
        print(f'{cls}: {os.path.basename(inst)}')

    gens = [int(g) for g in args.gens.split(',')]
    out_base = os.path.join(out_dir, f'{prefix}-pf-generations')
    plot(rows, args.registry, args.algo_col, chosen, gens, args.repl,
         args.only.split(',') if args.only else None, out_base)
    outputs = [f'{out_base}.pdf', f'{out_base}.png']
    print('written:', *outputs, sep = '\n  ')
    if args.thesis_dir:
        shutil.copy(f'{out_base}.pdf', args.thesis_dir)
        print(f'copied to {args.thesis_dir}')

    if not args.no_archive:
        entry_dir = archive_generic_run(
            args.archive_dir, label, 'pf_generations',
            title = f'Pareto front approximation at generations {args.gens} (repetition {args.repl})',
            note = args.note, copy_paths = outputs,
            changelog_header = '| Datum | Commit | Klasse | Instanz | Notiz |\n|---|---|---|---|---|\n',
            row_template = '| [{timestamp}]({rel_dir}/summary.md) | {commit_label} | {class} | {instance} | {note} |',
            changelog_rows = [{'class': c, 'instance': os.path.basename(i)} for c, i in sorted(chosen.items())])
        print(f'archived in: {entry_dir}')


if __name__ == '__main__':
    main()
