#!/usr/bin/env python
'''
Per-instance pairwise Wilcoxon-Mann-Whitney (rank-sum) tests on the relative HV,
following the protocol of Bossek & Grimme (Evolutionary Computation 32(2), 2024):

  * for every instance and every ordered pair (A, B) of configurations a ONE-SIDED
    Wilcoxon-Mann-Whitney test with H1: HV(A) is stochastically larger than HV(B)
    (= A is better, since higher HV is better),
  * p-values adjusted per instance (and generation) with Bonferroni-Holm,
  * significance level alpha = 0.05 (thesis, Section "Statistical Testing"; Bossek &
    Grimme use 0.01 with 30 runs, we have only 10 repetitions per instance),
  * Vargha-Delaney A12 as effect size (P[HV_A > HV_B] + 0.5 P[HV_A = HV_B]), CSV only.

The HV is the relative HV of analysis/reference_fronts.py (100 % = reference front of the
instance), the same value as in all thesis figures. The test only uses ranks within one
instance, so absolute and relative HV give identical test results.

Why rank-sum (unpaired) and not the signed-rank test (paired)?
  With R = 10 repetitions the exact two-sided signed-rank test cannot go below
  p = 2/2^10 ~ 0.00195; after Holm over many pairs nothing could become significant.
  The rank-sum test reaches p ~ 1e-5 with 10 vs. 10 runs. The shared seed only fixes the
  initial population, so treating runs as independent samples is the standard choice
  (and the one of Bossek & Grimme).

Input: either a registry (results/approximations/exXX_...), or a CSV with columns
algorithm, repl, hv, instance[, class] (legacy mode, absolute HV).

Outputs (in --out, default figures/thesis/<registry>/):
  <prefix>-wmw-tests.csv    one row per (instance, A, B): p_raw, p_adj, A12, significant
  <prefix>-wmw-summary.txt  per class: on how many instances A is significantly better than B
  <prefix>-wmw-table.tex    Bossek-style table: mean +- sd and stat column (X^+ notation)
  <prefix>-wmw-tabular.tex  the same table without table environment/caption/label; --thesis-dir
                            copies this file, the chapter wraps it in its own table environment

Usage:
  python analysis/wilcoxon_per_instance.py results/approximations/ex10_pure_cx_vs_usgs_pre \\
      --order UNION INTER XOR USGS-PRE --prefix pure-cx-vs-usgs-pre --thesis-dir ../moMST-Crossover-LaTeX/tables
'''

import argparse
import os
import re
import shutil
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def p_adjust(pvals, method = 'holm'):
    '''Holm or Benjamini-Hochberg adjusted p-values (order-preserving w.r.t. input).'''
    p = np.asarray(pvals, dtype = float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    if method == 'holm':
        running = 0.0
        for k, i in enumerate(order):
            running = max(running, (m - k) * p[i])
            adj[i] = min(1.0, running)
    elif method == 'bh':
        running = 1.0
        for k in range(m - 1, -1, -1):
            i = order[k]
            running = min(running, p[i] * m / (k + 1))
            adj[i] = running
    else:
        raise ValueError(f'unknown correction {method}')
    return adj


def vargha_delaney_a12(x, y):
    '''P(X > Y) + 0.5 P(X = Y); 0.5 = no effect, >0.71 / <0.29 usually called "large".'''
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] > y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    return (gt + 0.5 * eq) / (len(x) * len(y))


def one_sided_wmw(x, y):
    '''p-value for H1: x stochastically larger than y. Exact null distribution if there
    are no ties (the usual case for HV), otherwise normal approximation with tie correction.
    If all values of both samples are equal (e.g. every run finds the reference front), p = 1.'''
    pooled = np.concatenate([x, y])
    if np.all(pooled == pooled[0]):
        return 1.0
    has_ties = len(np.unique(pooled)) < len(pooled)
    method = 'asymptotic' if has_ties else 'exact'
    return stats.mannwhitneyu(x, y, alternative = 'greater', method = method).pvalue


def infer_class(instance):
    m = re.search(r'CLASS(\d)', os.path.basename(str(instance)))
    return f'C{m.group(1)}' if m else 'all'


def instance_number(instance):
    m = re.search(r'_(\d+)\.graph$', str(instance))
    return int(m.group(1)) if m else 0


def run_tests(df, algos, alpha, correction):
    rows = []
    for inst, g in df.groupby('instance'):
        samples = {a: g.loc[g['algorithm'] == a, 'hv'].to_numpy() for a in algos}
        inst_rows = []
        for a in algos:
            for b in algos:
                if a == b:
                    continue
                inst_rows.append(dict(instance = inst, cls = g['class'].iloc[0], no = instance_number(inst),
                                      A = a, B = b, n_A = len(samples[a]), n_B = len(samples[b]),
                                      median_A = np.median(samples[a]), median_B = np.median(samples[b]),
                                      p_raw = one_sided_wmw(samples[a], samples[b]),
                                      A12 = vargha_delaney_a12(samples[a], samples[b])))
        # correction over all k(k-1) one-sided tests of this instance
        adj = p_adjust([r['p_raw'] for r in inst_rows], correction)
        for r, pa in zip(inst_rows, adj):
            r['p_adj'] = pa
            r['significant'] = pa < alpha
        rows.extend(inst_rows)
    return pd.DataFrame(rows)


def summary_text(tests, algos, names, alpha, correction, gen):
    lines = [f'One-sided Wilcoxon-Mann-Whitney tests on the relative HV at generation {gen}, '
             f'alpha = {alpha}, {correction}-adjusted per instance.',
             'Entry (row A, column B) = number of instances on which A has a significantly HIGHER HV than B.\n']
    for cls, g in tests.groupby('cls'):
        mat = g[g['significant']].groupby(['A', 'B']).size().unstack(fill_value = 0)
        mat = mat.reindex(index = algos, columns = algos, fill_value = 0)
        mat.index = [names[a] for a in algos]
        mat.columns = [names[a] for a in algos]
        lines.append(f'### {cls}  ({g["instance"].nunique()} instances)')
        lines.append(mat.to_string())
        lines.append('')
    return '\n'.join(lines)


def fmt_num(x, digits):
    return f'{x:.{digits}f}'


def latex_table(df, tests, algos, names, alpha, digits, gen, caption, label, unit, side_by_side = False):
    '''Bossek-style table: per instance mean +- sd and stat column; X^+ in the column of
    configuration A means: A is significantly better (higher HV) than configuration X.
    algos: the configurations shown (may be a subset of the tested ones, see --show).'''
    idx = {a: i + 1 for i, a in enumerate(algos)}
    agg = df.groupby(['instance', 'algorithm'])['hv'].agg(['mean', 'std']).reset_index()
    alpha_str = f'{alpha:g}'
    reps = df.groupby(['instance', 'algorithm']).size()
    rep_str = str(reps.iloc[0]) if reps.nunique() == 1 else f'{reps.min()} to {reps.max()}'
    # number of nodes from the instance names (CLASSk_<n>_<m>_...), e.g. 100 or 50
    sizes = sorted({int(m.group(1)) for m in (re.search(r'CLASS\d_(\d+)_', os.path.basename(str(i)))
                                                 for i in df['instance']) if m})
    n_str = ', '.join(map(str, sizes)) if sizes else '100'
    default_caption = (f'Results of one-sided Wilcoxon-Mann-Whitney tests with Bonferroni-Holm adjustment after '
                       f'{gen} generations. The significance level is $\\alpha = {alpha_str}$. For all instances '
                       f'($n = {n_str}$), we show mean and standard deviation (\\textbf{{sd}}) of the {unit} over '
                       f'{rep_str} repetitions. Highest mean values are displayed in \\textbf{{bold-face}}. An entry '
                       f'$X^{{+}}$ in the column of an operator means that this operator reaches a significantly '
                       f'higher {unit} than operator $X$.')
    out = ['\\begin{table}[p]', '\\centering', '\\scriptsize',
           f'\\caption{{{caption or default_caption}}}', f'\\label{{{label}}}',
           '\\setlength{\\tabcolsep}{3pt}',
           # narrow tables (e.g. two configurations) keep their natural width
           *(['\\resizebox{\\textwidth}{!}{%'] if len(algos) > 3 else []),
           '\\begin{tabular}{cr' + 'rl' * len(algos) + '}', '\\toprule']
    head = ' & '.join(f'\\multicolumn{{2}}{{c}}{{\\textbf{{{names[a]} ({idx[a]})}}}}' for a in algos)
    sub = ' & '.join(['mean $\\pm$ sd & stat'] * len(algos))
    width = 2 + 2 * len(algos)
    insts = (df[['instance', 'class']].drop_duplicates()
             .assign(no = lambda d: d['instance'].map(instance_number))
             .sort_values(['class', 'no']))
    blocks = []   # per class: list of row cell strings (without line end)
    for cls, block in insts.groupby('class', sort = True):
        rows = []
        for k, (_, row) in enumerate(block.iterrows()):
            inst, no = row['instance'], row['no']
            a_ = agg[(agg['instance'] == inst) & agg['algorithm'].isin(algos)].set_index('algorithm')
            # bold: every configuration whose mean equals the best one at the printed precision
            best = round(a_['mean'].max(), digits)
            t = tests[(tests['instance'] == inst) & tests['significant'] & tests['B'].isin(algos)]
            cells = []
            for a in algos:
                mean, sd = a_.loc[a, 'mean'], a_.loc[a, 'std']
                m_str = fmt_num(mean, digits)
                if round(mean, digits) == best:
                    m_str = f'\\textbf{{{m_str}}}'
                beaten = sorted(idx[b] for b in t.loc[t['A'] == a, 'B'])
                stat = '$' + ','.join(f'{b}^{{+}}' for b in beaten) + '$' if beaten else ''
                cells += [f'{m_str} $\\pm$ {fmt_num(sd, digits)}', stat]
            first = f'\\multirow{{{len(block)}}}{{*}}{{{cls}}}' if k == 0 else ''
            rows.append(f'{first} & {no} & ' + ' & '.join(cells))
        blocks.append(rows)
    if side_by_side and len(blocks) % 2 == 0:
        # first half of the classes on the left, second half on the right (e.g. C1|C3, C2|C4)
        half = len(blocks) // 2
        out[-2] = '\\begin{tabular}{cr' + 'rl' * len(algos) + 'c' + 'cr' + 'rl' * len(algos) + '}'
        out.append(f' & & {head} & & & & {head} \\\\')
        out.append(' '.join(f'\\cmidrule(lr){{{off + 3 + 2 * i}-{off + 4 + 2 * i}}}'
                            for off in (0, width + 1) for i in range(len(algos))))
        out.append(f'Class & $I$ & {sub} & \\hspace{{1em}} & Class & $I$ & {sub} \\\\')
        for left, right in zip(blocks[:half], blocks[half:]):
            out.append('\\midrule')
            empty = ' & '.join([''] * width)
            for k in range(max(len(left), len(right))):
                l = left[k] if k < len(left) else empty
                r = right[k] if k < len(right) else empty
                out.append(f'{l} & & {r} \\\\')
    else:
        out.append(f' & & {head} \\\\')
        out.append(' '.join(f'\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}' for i in range(len(algos))))
        out.append(f'Class & $I$ & {sub} \\\\')
        for rows in blocks:
            out.append('\\midrule')
            out += [f'{r} \\\\' for r in rows]
    out += ['\\bottomrule', '\\end{tabular}%'] + (['}'] if len(algos) > 3 else []) + ['\\end{table}']
    return '\n'.join(out)


def tabular_only(full):
    '''The table body of latex_table() without table environment, caption and label.'''
    start = full.index('\\setlength{\\tabcolsep}')
    end = full.rindex('\\end{table}')
    return full[start:end]


def load_registry(registry, algo_col, algos, gen):
    '''Relative HV (shared reference front) of every run at generation gen (default: last).'''
    from analyze_progress_and_runtime import load
    df, _ = load(registry, algo_col, algos)
    gen = df['gen'].max() if gen is None else gen
    df = df[df['gen'] == gen].copy()
    df['hv'] = df['rel_hv']
    return df, gen


def main():
    ap = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    ap.add_argument('source', help = 'registry directory, or CSV with columns algorithm, repl, hv, instance[, class]')
    ap.add_argument('--algo-col', default = 'operator', help = 'registry mode: design.csv column of the configuration')
    ap.add_argument('--order', nargs = '+', default = None, help = 'configurations and their order (default: as found)')
    ap.add_argument('--gen', type = int, default = None, help = 'registry mode: generation to test (default: last)')
    ap.add_argument('--show', nargs = '+', default = None,
                    help = 'configurations shown in the LaTeX table (default: all of --order); the tests and '
                           'the Holm correction still cover all configurations of --order')
    ap.add_argument('--side-by-side', action = 'store_true',
                    help = 'LaTeX table: first half of the classes next to the second half (halves the height)')
    ap.add_argument('--alpha', type = float, default = 0.05)
    ap.add_argument('--correction', choices = ['holm', 'bh'], default = 'holm')
    ap.add_argument('--digits', type = int, default = 2)
    ap.add_argument('--prefix', default = None)
    ap.add_argument('--caption', default = None, help = 'LaTeX caption (default: Bossek-style caption)')
    ap.add_argument('--label', default = None, help = 'LaTeX label (default: tab: <prefix> wmw)')
    ap.add_argument('--out', default = None)
    ap.add_argument('--thesis-dir', default = None, help = 'also copy the .tex table there')
    ap.add_argument('--archive-dir', default = 'analysis_log')
    ap.add_argument('--no-archive', action = 'store_true')
    ap.add_argument('--note', default = '')
    ap.add_argument('--extra-registry', default = None,
                    help = 'registry mode: second registry with further repetitions of the same configurations '
                           '(e.g. ex26: repetitions 11-20); its runs are added to those of the main registry')
    ap.add_argument('--extra-algo-col', default = 'config', help = 'design.csv column of the extra registry')
    ap.add_argument('--rename', nargs = '+', default = [],
                    help = 'OLD=NEW: rename configurations after loading (applied to both registries), '
                           'e.g. HYBRID-0.4=HYB-XCX; --order uses the new names')
    ap.add_argument('--archive-label', default = None,
                    help = 'analysis_log subfolder (default: name of the main registry)')
    args = ap.parse_args()

    from make_thesis_figures_operators import display_name
    renames = dict(r.split('=', 1) for r in args.rename)
    back = {new: old for old, new in renames.items()}
    if os.path.isdir(args.source):
        label = os.path.basename(os.path.normpath(args.source))
        # load by the original names, then rename
        wanted = [back.get(a, a) for a in args.order] if args.order else None
        df, gen = load_registry(args.source, args.algo_col, wanted, args.gen)
        if args.extra_registry:
            extra, gen_x = load_registry(args.extra_registry, args.extra_algo_col,
                                         [back.get(a, a) for a in args.order] + list(args.order)
                                         if args.order else None, args.gen)
            assert gen_x == gen, f'generation mismatch: {gen} vs {gen_x}'
            df = pd.concat([df, extra], ignore_index = True)
        df['algorithm'] = df['algorithm'].replace(renames)
        dup = df.duplicated(['instance', 'algorithm', 'repl']).sum()
        assert dup == 0, f'{dup} runs occur twice (same instance, configuration and repetition)'
        unit = 'relative HV (\\%)'
        out = args.out or os.path.join('figures', 'thesis', label)
    else:
        label = os.path.splitext(os.path.basename(args.source))[0]
        df = pd.read_csv(args.source)
        if 'class' not in df.columns:
            df['class'] = df['instance'].map(infer_class)
        gen = 'final'
        unit = 'HV'
        out = args.out or os.path.dirname(os.path.abspath(args.source))
    algos = args.order or list(dict.fromkeys(df['algorithm']))
    df = df[df['algorithm'].isin(algos)]
    names = {a: display_name(a) for a in algos}
    prefix = args.prefix or label
    os.makedirs(out, exist_ok = True)
    path = lambda name: os.path.join(out, f'{prefix}-{name}')

    tests = run_tests(df, algos, args.alpha, args.correction)
    tests.to_csv(path('wmw-tests.csv'), index = False)

    text = summary_text(tests, algos, names, args.alpha, args.correction, gen)
    with open(path('wmw-summary.txt'), 'w') as f:
        f.write(text + '\n')
    print(text)

    table_label = args.label or f'tab: {prefix} wmw'
    with open(path('wmw-table.tex'), 'w') as f:
        f.write(latex_table(df, tests, args.show or algos, names, args.alpha, args.digits, gen,
                            args.caption, table_label, unit, side_by_side = args.side_by_side) + '\n')
    from render_wmw_table import render as render_table
    # tabular only (no table environment, caption or label), so that a chapter can wrap it in its
    # own table environment and keep the caption text in the chapter file
    with open(path('wmw-table.tex')) as f:
        full = f.read()
    with open(path('wmw-tabular.tex'), 'w') as f:
        f.write(tabular_only(full))
    written = [path('wmw-tests.csv'), path('wmw-summary.txt'), path('wmw-table.tex'),
               path('wmw-tabular.tex'), render_table(path('wmw-table.tex'))]
    print('written:', *written, sep = '\n  ')

    if args.thesis_dir:
        shutil.copy(path('wmw-tabular.tex'), args.thesis_dir)
        print(f'copied {prefix}-wmw-tabular.tex to {args.thesis_dir} (caption and label stay in the chapter)')

    if not args.no_archive:
        from analyze_hypervolume import archive_generic_run
        entry_dir = archive_generic_run(
            args.archive_dir, args.archive_label or label, 'wilcoxon_per_instance',
            title = 'Per-instance Wilcoxon-Mann-Whitney tests', note = args.note,
            copy_paths = written,
            changelog_header = '| Datum | Commit | Generation | alpha | Konfigurationen | Notiz |\n'
                               '|---|---|---|---|---|---|\n',
            row_template = '| [{timestamp}]({rel_dir}/summary.md) | {commit_label} | {gen} | {alpha} | {algos} | {note} |',
            changelog_rows = [{'gen': gen, 'alpha': args.alpha, 'algos': ', '.join(algos)}])
        print(f'archived in: {entry_dir}')


if __name__ == '__main__':
    main()
