#!/usr/bin/env python
'''
ex37: relative HV over 1000 generations of the 11 operators of Fig. A.1 on one C3 instance
(one repetition), against the shared reference (reference_fronts.py). Single panel, thesis style.

    python analysis/plot_ex37_long_run_c3.py
'''
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_progress_and_runtime import load
from make_thesis_figures_operators import styles, display_name, FONT, INK, MUTED, GRID

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'figures', 'ex37_bg_long_run_c3', 'ex37-rel-hv-progress')

df, _ = load(os.path.join(ROOT, 'results', 'approximations', 'ex37_bg_long_run_c3'), 'config')
df.to_csv(OUT + '.csv', index = False)
order, style = styles(df['algorithm'].unique())
ours = {'UCX', 'XCX-S', 'HYB-UCX-S'}

plt.rcParams.update({'font.size': FONT, 'axes.labelsize': FONT, 'xtick.labelsize': FONT - 1,
                     'ytick.labelsize': FONT - 1, 'legend.fontsize': FONT - 1, 'axes.linewidth': 0.6})
fig, axes = plt.subplots(1, 2, figsize = (7.1, 2.8))
for ax, (lo, title) in zip(axes, [(None, 'All operators'), (95, 'Zoom: above 95 %')]):
    for a in order:
        g = df[df['algorithm'] == a].sort_values('gen')
        ax.plot(g['gen'], g['rel_hv'], color = style[a][0], linewidth = 1.2,
                linestyle = '-' if a in ours else (0, (4, 2)), label = display_name(a))
    ax.set_xlim(0, 1000)
    ax.set_xticks(range(0, 1001, 200))
    if lo is not None:
        ax.set_ylim(lo, 100)
    ax.set_xlabel('Generation')
    ax.set_title(title, loc = 'left', fontsize = FONT, color = INK)
    ax.grid(True, color = GRID, linewidth = 0.5)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
axes[0].set_ylabel('Relative HV (%)')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc = 'lower center', ncol = 6, frameon = False)
fig.tight_layout(rect = (0, 0.14, 1, 1))
for ext in ('pdf', 'png'):
    fig.savefig(f'{OUT}.{ext}', dpi = 200)

for gen in (100, 200, 500, 1000):
    f = df[df['gen'] == gen].set_index('algorithm')['rel_hv'].reindex(order)
    print(f'gen {gen}: ' + ', '.join(f'{display_name(a)} {v:.3f}' for a, v in f.items()))
print('max rel HV:', df['rel_hv'].max())
