#!/usr/bin/env python
'''
Number of nondominated solutions in the virtual best front A* (reference_fronts.py) per
instance, grouped by class. One dot per instance, a horizontal bar for the class mean, and a
dashed line for the population size mu = 100.

    python analysis/plot_reference_front_sizes.py [--out figures/reference_front_sizes]
'''
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_thesis_figures_operators import FONT, INK, MUTED, GRID

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MU = 100


def sizes():
    d = pd.read_csv(os.path.join(ROOT, 'results', 'reference_fronts', 'reference_fronts.csv'))
    s = d.groupby('instance').size().rename('size').reset_index()
    s['cls'] = s['instance'].map(lambda p: 'C' + re.search(r'CLASS(\d)', p).group(1))
    s['idx'] = s['instance'].map(lambda p: int(re.search(r'_(\d+)\.graph$', p).group(1)))
    return s.sort_values(['cls', 'idx'])


def plot(s, out_base):
    plt.rcParams.update({'font.size': FONT, 'axes.labelsize': FONT, 'xtick.labelsize': FONT,
                         'ytick.labelsize': FONT - 1, 'axes.linewidth': 0.6})
    classes = sorted(s['cls'].unique())
    fig, ax = plt.subplots(figsize = (4.6, 2.6))
    rng = np.random.default_rng(0)
    for i, c in enumerate(classes):
        v = s.loc[s['cls'] == c, 'size'].to_numpy()
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s = 14, color = INK, alpha = 0.75,
                   linewidths = 0, zorder = 3)
        ax.hlines(v.mean(), i - 0.25, i + 0.25, color = INK, linewidth = 1.4, zorder = 4)
        ax.annotate(f'{v.mean():.0f}', (i + 0.28, v.mean()), va = 'center', fontsize = FONT - 1,
                    color = INK)
    ax.axhline(MU, color = MUTED, linestyle = (0, (4, 3)), linewidth = 0.8, zorder = 2)
    ax.annotate(f'population size $\\mu = {MU}$', (len(classes) - 0.5, MU), xytext = (0, 3),
                textcoords = 'offset points', ha = 'right', va = 'bottom', fontsize = FONT - 1,
                color = MUTED)
    ax.set_yscale('log')
    ax.set_yticks([10, 20, 50, 100, 200, 500, 1000])
    ax.set_yticklabels(['10', '20', '50', '100', '200', '500', '1000'])
    ax.set_ylim(8, 1100)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes)
    ax.set_xlim(-0.5, len(classes) - 0.5)
    ax.set_ylabel('Solutions in $A^{*}$')
    ax.grid(axis = 'y', color = GRID, linewidth = 0.6, zorder = 0)
    ax.minorticks_off()
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out_base}.{ext}', dpi = 200)
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default = os.path.join(ROOT, 'figures', 'reference_front_sizes',
                                                    'reference-front-sizes'))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok = True)
    s = sizes()
    s[['cls', 'idx', 'size']].to_csv(args.out + '.csv', index = False)
    print(s.groupby('cls')['size'].agg(['min', 'mean', 'max']).round(1).to_string())
    plot(s, args.out)
