#!/usr/bin/env python
'''
ex33: sampled CX with sigma = n - 1 = 99 against sigma = n/2 = 50 (ex18 pure, ex20 hybrids).
Same seeds, so the runs are paired by instance and repetition; USGS-PRE of ex33 reproduces ex18/ex20.

Writes to figures/ex33_sampled_sigma_n1/:
  * sigma-n1-checkpoint-hv.csv   relative HV of all runs at every logged generation
  * sigma-n1-final.csv           final relative HV (for wilcoxon_per_instance.py, CSV mode)
  * sigma-n1-means.txt           mean relative HV per class at generations 10, 50, 100
  * sigma-n1-{pure,hybrid}-rel-hv-progress.{pdf,png}  sigma = 50 dashed, sigma = 99 solid
  * sigma-n1-runtime.txt         CPU time per run relative to USGS-PRE of the same registry
'''
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_progress_and_runtime import load
from make_thesis_figures_operators import new_grid, PALETTE, FONT
from analyze_edge_diversity import set_gen_axis

A = 'results/approximations'
OUT = 'figures/ex33_sampled_sigma_n1'
os.makedirs(OUT, exist_ok = True)

parts = [load(f'{A}/ex33_sampled_sigma_n1', 'config'),
         load(f'{A}/ex18_sampled_cx_vs_hybrid', 'operator', ['UNION-S', 'INTER-S', 'XOR-S', 'USGS-PRE']),
         load(f'{A}/ex20_sampled_hybrids', 'config', ['HYB-UCX-S', 'HYB-XCX-S', 'USGS-PRE'])]
df33, t33 = parts[0]
df18, t18 = parts[1]
df20, t20 = parts[2]
# consistency: USGS-PRE of ex33 equals that of ex18 (same seeds)
u = df33[df33.algorithm == 'USGS-PRE'].merge(df18[df18.algorithm == 'USGS-PRE'], on = ['instance', 'repl', 'gen'])
print('USGS-PRE ex33 vs ex18, max |diff| of HV:', float((u.hv_x - u.hv_y).abs().max()))
df = pd.concat([df33, df18[df18.algorithm != 'USGS-PRE'], df20[df20.algorithm != 'USGS-PRE']], ignore_index = True)
df = df.drop(columns = ['rank'])
df.to_csv(f'{OUT}/sigma-n1-checkpoint-hv.csv', index = False)
final = df[df.gen == df.gen.max()]
final[['algorithm', 'repl', 'instance', 'class']].assign(hv = final.rel_hv).to_csv(f'{OUT}/sigma-n1-final.csv', index = False)

ORDER = ['UNION-S', 'UNION-S99', 'INTER-S', 'INTER-S99', 'XOR-S', 'XOR-S99',
         'HYB-UCX-S', 'HYB-UCX-S99', 'HYB-XCX-S', 'HYB-XCX-S99', 'USGS-PRE']
with open(f'{OUT}/sigma-n1-means.txt', 'w') as f:
    for g in (10, 50, 100):
        t = df[df.gen == g].groupby(['algorithm', 'class']).rel_hv.mean().unstack().reindex(ORDER).round(2)
        f.write(f'Mean relative HV (%), generation {g}\n{t.to_string()}\n\n')
print(open(f'{OUT}/sigma-n1-means.txt').read())

NAMES = {'UNION': 'UCX-S', 'INTER': 'ICX-S', 'XOR': 'XCX-S', 'HYB-UCX': 'HY-UCX-S', 'HYB-XCX': 'HY-XCX-S'}
def plot(groups, name):
    classes = sorted(df['class'].unique())
    fig, axes = new_grid(classes)
    agg = df[df.gen >= 10].groupby(['class', 'algorithm', 'gen']).rel_hv.mean().reset_index()
    handles, labels = [], []
    for k, (base, color) in enumerate(groups):
        for suffix, ls, lab in (('-S', '--', r'$\sigma = n/2$'), ('-S99', '-', r'$\sigma = n-1$')):
            algo = base + suffix
            for ax, cls in zip(axes.flat, classes):
                line = agg[(agg['class'] == cls) & (agg.algorithm == algo)].sort_values('gen')
                ax.plot(line.gen, line.rel_hv, color = color, linestyle = ls, linewidth = 0.9)
            handles.append(Line2D([], [], color = color, linestyle = ls)); labels.append(f'{NAMES[base]}, {lab}')
    for ax, cls in zip(axes.flat, classes):
        line = agg[(agg['class'] == cls) & (agg.algorithm == 'USGS-PRE')].sort_values('gen')
        ax.plot(line.gen, line.rel_hv, color = PALETTE[3], linewidth = 0.9)
        set_gen_axis(ax, 100)
        ax.ticklabel_format(axis = 'y', style = 'plain', useOffset = False)
        ax.set_title(cls, loc = 'left', fontweight = 'bold', fontsize = FONT + 1)
    for ax in axes[:, 0]:
        ax.set_ylabel('Relative HV (%)')
    for ax in axes[-1]:
        ax.set_xlabel('Generation')
    handles.append(Line2D([], [], color = PALETTE[3])); labels.append('USGS-PRE')
    fig.legend(handles, labels, loc = 'lower center', ncol = 2, frameon = False, fontsize = FONT - 1)
    fig.tight_layout(rect = (0, 0.08 + 0.03 * (len(labels) // 2), 1, 1))
    for ext in ('pdf', 'png'):
        fig.savefig(f'{OUT}/sigma-n1-{name}-rel-hv-progress.{ext}', dpi = 200)
    plt.close(fig)

plot([('UNION', PALETTE[0]), ('INTER', PALETTE[1]), ('XOR', PALETTE[2])], 'pure')
plot([('HYB-UCX', PALETTE[0]), ('HYB-XCX', PALETTE[2])], 'hybrid')

# CPU time relative to USGS-PRE of the same registry (absolute times are not comparable across registries)
lines = []
for label, times, algos in (('ex33 (sigma = 99)', t33, [a for a in ORDER if a.endswith('S99')]),
                            ('ex18 (sigma = 50, pure)', t18, ['UNION-S', 'INTER-S', 'XOR-S']),
                            ('ex20 (sigma = 50, hybrids)', t20, ['HYB-UCX-S', 'HYB-XCX-S'])):
    ref = times[times.algorithm == 'USGS-PRE'].cpu.median()
    lines.append(f'{label}: USGS-PRE median CPU {ref:.2f} s')
    for a in algos:
        m = times[times.algorithm == a].cpu.median()
        lines.append(f'  {a:12s} median {m:6.2f} s, factor to USGS-PRE {m / ref:.2f}')
open(f'{OUT}/sigma-n1-runtime.txt', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
