#!/usr/bin/env python
'''
Virtual best front A* (reference_fronts.py) of one instance per class, in the compact thesis style
of make_thesis_figures_operators.py. The instances are chosen with the same rule as the Pareto-front
figures in the appendix (choose_instances, --seed 1), so the panels show the same instances.

    python analysis/plot_reference_front.py [--seed 1] [--out figures/reference_front/reference-front] [--marker-size 0.8]
    --marker-size: scatter size s (default 0.8 as in the thesis; larger values for the slides).
    REFERENCE_FRONTS_DIR=results/reference_fronts_ast_20reps selects another reference (default results/reference_fronts).
'''
import argparse
import os
import sys

import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_hypervolume import infer_instance_class
from make_thesis_figures_operators import new_grid, choose_instances, INK, MUTED, FONT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type = int, default = 1)
    ap.add_argument('--out', default = os.path.join(ROOT, 'figures', 'reference_front', 'reference-front'))
    ap.add_argument('--marker-size', type = float, default = 0.8)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok = True)

    # REFERENCE_FRONTS_DIR selects the reference, as in reference_fronts.py (e.g. results/reference_fronts_ast_20reps)
    ref_dir = os.path.join(ROOT, os.environ.get('REFERENCE_FRONTS_DIR', os.path.join('results', 'reference_fronts')))
    print(f'reference: {ref_dir}')
    ref = pd.read_csv(os.path.join(ref_dir, 'reference_fronts.csv'))
    chosen = choose_instances([{'instance': i} for i in ref['instance'].unique()], args.seed)
    classes = sorted(chosen)

    fig, axes = new_grid(classes, rows = 1, cols = len(classes), figsize = (7.1, 2.0))
    for ax, cls in zip(axes[0], classes):
        front = ref[ref['instance'] == chosen[cls]].sort_values('c1')
        ax.scatter(front['c1'], front['c2'], s = args.marker_size, color = '#d62728', linewidths = 0)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.ticklabel_format(axis = 'both', style = 'plain', useOffset = False)  # full numbers, no x10^3
        ax.xaxis.get_offset_text().set_fontsize(FONT - 2)
        ax.set_xlabel('$c_1$', labelpad = 1)
        print(f'{cls}: {os.path.basename(chosen[cls])}, |A*| = {len(front)}')
    axes[0, 0].set_ylabel('$c_2$', labelpad = 1)
    fig.tight_layout(pad = 0.3, w_pad = 0.8)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{args.out}.{ext}', dpi = 200)


if __name__ == '__main__':
    main()
