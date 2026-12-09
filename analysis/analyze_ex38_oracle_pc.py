#!/usr/bin/env python
'''
ex38: HY-UCX-S with the p_c schedule from the ex24 sweep (best p_c per 10 generations and class)
against HY-UCX-S with the fixed p_c = 0.4 (ex24, same seeds) and against the best fixed p_c of the
sweep at every checkpoint (chosen afterwards, per class and checkpoint).

Relative HV against the shared reference front (reference_fronts.py). Paired one-sided Wilcoxon
signed-rank tests per class and checkpoint (100 pairs: 10 instances x 10 repetitions), both
directions, Holm over all classes and checkpoints of one comparison and direction.

    python analysis/analyze_ex38_oracle_pc.py
'''
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_hypervolume import read_params
from analyze_progress_and_runtime import hv_records, line_panels
from reference_fronts import load_reference, relative_hv
from make_thesis_figures_operators import new_grid, FONT, INK, GRID
from analyze_edge_diversity import set_gen_axis

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from oracle_pc_hybrid_runner_expyrimenter import SCHEDULES, INTERVAL

EX38 = os.path.join(ROOT, 'results', 'approximations', 'ex38_oracle_pc_hybrid')
EX24 = os.path.join(ROOT, 'results', 'approximations', 'ex24_pc_sweep_sampled_union_all')
OUT_DIR = os.path.join(ROOT, 'figures', 'ex38_oracle_pc_hybrid')
ORACLE, FIXED = 'HYB-UCX-S-ORACLE', 'HYB-UCX-S'


def holm(p):
    p = np.asarray(p, dtype = float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, (len(p) - i) * p[k])
        adj[k] = min(1.0, running)
    return adj


def compare(a, b, label):
    """a, b: rel_hv indexed by (class, instance, repl, gen). One-sided tests in both directions."""
    rows = []
    for (cls, gen), x in a.groupby(level = ['class', 'gen']):
        y = b.reindex(x.index)
        d = (x - y).dropna()
        nz = d[d != 0]
        p_gt = wilcoxon(nz, alternative = 'greater').pvalue if len(nz) else 1.0
        p_lt = wilcoxon(nz, alternative = 'less').pvalue if len(nz) else 1.0
        rows.append(dict(comparison = label, **{'class': cls}, gen = gen, n = len(d),
                         mean_oracle = x.mean(), mean_other = y.mean(), diff = d.mean(),
                         wins = int((d > 0).sum()), losses = int((d < 0).sum()), p_greater = p_gt, p_less = p_lt))
    r = pd.DataFrame(rows)
    r['p_greater_holm'] = holm(r['p_greater'])
    r['p_less_holm'] = holm(r['p_less'])
    return r


def plot_schedule(out_base):
    classes = ['C1', 'C2', 'C3', 'C4']
    fig, axes = new_grid(classes)
    for ax, cls in zip(axes.flat, classes):
        vals = SCHEDULES['CLASS' + cls[1]]
        x = [i * INTERVAL for i in range(len(vals) + 1)]
        ax.step(x, vals + [vals[-1]], where = 'post', color = '#2a78d6', linewidth = 1.2)
        ax.axhline(0.4, color = '#8c8b87', linewidth = 0.8, linestyle = (0, (4, 2)))
        ax.set_ylim(0, 1)
        set_gen_axis(ax, 100)
        ax.grid(True, color = GRID, linewidth = 0.5)
    for ax in axes[-1]:
        ax.set_xlabel('Generation', labelpad = 1)
    for ax in axes[:, 0]:
        ax.set_ylabel('$p_c$', labelpad = 1)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out_base}.{ext}', dpi = 200)


if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok = True)
    reference = load_reference()
    rec = hv_records(read_params(os.path.join(EX38, 'design.csv')), EX38, 'config', reference)
    rows24 = read_params(os.path.join(EX24, 'design.csv'))
    rec += hv_records(rows24, EX24, 'p_crossover', reference,
                      rename = {r['p_crossover']: (FIXED if float(r['p_crossover']) == 0.4 else f'PC-{float(r["p_crossover"]):.1f}')
                                for r in rows24})
    df = pd.DataFrame(rec)
    df['rel_hv'] = relative_hv(df['hv'], df['hv_ref'])
    df.to_csv(os.path.join(OUT_DIR, 'ex38-rel-hv.csv'), index = False)

    key = ['class', 'instance', 'repl', 'gen']
    df = df[df['gen'] > 0]
    oracle = df[df['algorithm'] == ORACLE].set_index(key)['rel_hv']
    fixed = df[df['algorithm'] == FIXED].set_index(key)['rel_hv']
    sweep = df[df['algorithm'] != ORACLE].copy()
    sweep['pc'] = sweep['algorithm'].map(lambda a: 0.4 if a == FIXED else float(a[3:]))
    # best fixed p_c per class and checkpoint (highest mean rel. HV), chosen afterwards
    means = sweep.groupby(['class', 'gen', 'pc'])['rel_hv'].mean().reset_index()
    best = means.loc[means.groupby(['class', 'gen'])['rel_hv'].idxmax(), ['class', 'gen', 'pc']]
    best_runs = sweep.merge(best, on = ['class', 'gen', 'pc']).set_index(key)['rel_hv']

    res = pd.concat([compare(oracle, fixed, 'oracle vs fixed 0.4'),
                     compare(oracle, best_runs, 'oracle vs best fixed per checkpoint')])
    res = res.merge(best.rename(columns = {'pc': 'best_fixed_pc'}), on = ['class', 'gen'])
    res.loc[res['comparison'] == 'oracle vs fixed 0.4', 'best_fixed_pc'] = np.nan
    res.to_csv(os.path.join(OUT_DIR, 'ex38-wilcoxon.csv'), index = False)
    pd.set_option('display.width', 200)
    print(res.round(4).to_string(index = False))

    line_panels(df[df['algorithm'].isin([ORACLE, FIXED])], 'rel_hv', 'Relative HV (%)',
                os.path.join(OUT_DIR, 'ex38-rel-hv-progress'))
    plot_schedule(os.path.join(OUT_DIR, 'ex38-pc-schedule'))
