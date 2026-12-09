#!/usr/bin/env python
'''
Robustness check of the reference point (30 Nov 2026). Final populations (pf.csv) of the thesis
comparisons are evaluated with three reference points and the per-instance tests are repeated:

  CUR  current thesis reference point (results/reference_fronts/reference_points.csv):
       max c1, c2 over all logged solutions of ex10-ex29 (incl. generation 0) x 1.05
  BG   Bossek & Grimme (GECCO'24, ecr::computeIndicators): per comparison and instance the
       per-objective maximum over all FINAL solutions of all compared runs (normalised: (2, 2)),
       indicator HV(reference set) - HV(front), reference set = nondominated union of these fronts
  AST  nadir of A* plus (nadir - ideal) / 99 (Ishibuchi et al. 2018, r = 1 + 1/H, H = mu - 1)

Tests as in wilcoxon_per_instance.py: per instance all ordered pairs, one-sided Mann-Whitney U
(H1: A better), Holm per instance, alpha = 0.05. Within one instance every indicator is a monotone
function of the HV w.r.t. the respective reference point, so only the reference point matters.
'''
import os, sys, numpy as np, pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APPROX = os.path.join(ROOT, 'results', 'approximations')
OUT = os.path.join(ROOT, 'analysis_log', 'reference_point_check')
ALPHA = 0.05

COMPARISONS = {
    'pure (Ch5)':    ([('ex10_pure_cx_vs_usgs_pre', 'operator', {}), ('ex26_twenty_repetitions', 'config', {})],
                      ['UNION', 'INTER', 'XOR', 'USGS-PRE']),
    'hybrid (Ch7)':  ([('ex19_hybrid_vs_pure_runtime', 'operator', {'HYBRID-0.4': 'HYB-XCX'}), ('ex26_twenty_repetitions', 'config', {})],
                      ['UNION', 'INTER', 'XOR', 'USGS-PRE', 'HYB-XCX']),
    'sampled (Ch9)': ([('ex20_sampled_hybrids', 'config', {}), ('ex26_twenty_repetitions', 'config', {})],
                      ['HYB-UCX-S', 'HYB-XCX-S', 'HYB-XCX', 'USGS-PRE']),
    'ex30 (App.)':   ([('ex30_bossek_grimme_comparison', 'config', {})],
                      ['EX', 'RW', 'SGS', 'USGS', 'USGS-F', 'USGS-PRE', 'IF-G', 'IF-L', 'UCX', 'XCX-S', 'HYB-UCX-S']),
}

def nondominated(p):
    p = np.unique(p, axis = 0); keep, best = [], np.inf
    for a, b in p:
        if b < best: keep.append((a, b)); best = b
    return np.array(keep)

def hv2d(p, r):
    p = p[(p[:, 0] < r[0]) & (p[:, 1] < r[1])]
    if len(p) == 0: return 0.0
    nd = nondominated(p); hv, prev = 0.0, r[1]
    for x, y in nd:
        hv += (r[0] - x) * (prev - y); prev = y
    return hv

def wmw(x, y):
    pooled = np.concatenate([x, y])
    if np.all(pooled == pooled[0]): return 1.0
    method = 'asymptotic' if len(np.unique(pooled)) < len(pooled) else 'exact'
    return stats.mannwhitneyu(x, y, alternative = 'greater', method = method).pvalue

def holm(p):
    p = np.asarray(p); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj

def cls(inst): return 'C' + os.path.basename(inst).split('_')[0][-1]

def load(regs, algos):
    rows = []
    for reg, col, ren in regs:
        d = pd.read_csv(os.path.join(APPROX, reg, 'design.csv'))
        d['algo'] = d[col].map(lambda a: ren.get(a, a))
        d = d[d['algo'].isin(algos)]
        for r in d.itertuples():
            pts = pd.read_csv(os.path.join(APPROX, reg, 'experiments', str(r.jobid), 'pf.csv'))[['c1', 'c2']].to_numpy()
            rows.append((os.path.normpath(r.instance), r.algo, int(r.repl), pts))
    return rows

def main():
    os.makedirs(OUT, exist_ok = True)
    rp = pd.read_csv(os.path.join(ROOT, 'results', 'reference_fronts', 'reference_points.csv'))
    fr = pd.read_csv(os.path.join(ROOT, 'results', 'reference_fronts', 'reference_fronts.csv'))
    cur = {os.path.normpath(r.instance): np.array([r.ref_c1, r.ref_c2]) for r in rp.itertuples()}
    astar = {os.path.normpath(i): g[['c1', 'c2']].to_numpy() for i, g in fr.groupby('instance')}
    report = []
    only = sys.argv[1:]
    for name, (regs, algos) in COMPARISONS.items():
        if only and name.split()[0] not in only:
            continue
        rows = load(regs, algos)
        recs = []
        for inst in sorted({r[0] for r in rows}):
            rr = [r for r in rows if r[0] == inst]
            allpts = np.vstack([r[3] for r in rr])
            mn, mx = allpts.min(0), allpts.max(0)
            A = astar[inst]; ideal, nadir = A.min(0), A.max(0)
            refs = {'CUR': cur[inst], 'BG': mx, 'AST': nadir + (nadir - ideal) / 99}
            hv_star = {k: hv2d(A, v) for k, v in refs.items()}
            refset = nondominated(allpts); hv_refset_bg = hv2d(refset, mx)
            area = np.prod(mx - mn)
            for inst_, algo, repl, pts in rr:
                h = {k: hv2d(pts, v) for k, v in refs.items()}
                recs.append(dict(instance = inst, cls = cls(inst), algo = algo, repl = repl,
                                 CUR = 100 * h['CUR'] / hv_star['CUR'], AST = 100 * h['AST'] / hv_star['AST'],
                                 BG = (hv_refset_bg - h['BG']) / area))   # B&G HV-indicator in [1,2]^2 units, lower = better
        df = pd.DataFrame(recs)
        df.to_csv(os.path.join(OUT, f"values_{name.split()[0]}.csv"), index = False)
        sig = {}
        for var in ['CUR', 'BG', 'AST']:
            sign = -1 if var == 'BG' else 1   # BG: lower is better
            cnt = {}
            for inst, g in df.groupby('instance'):
                tests = []
                for a in algos:
                    for b in algos:
                        if a != b:
                            x = sign * g.loc[g.algo == a, var].to_numpy(); y = sign * g.loc[g.algo == b, var].to_numpy()
                            tests.append((a, b, wmw(x, y)))
                adj = holm([t[2] for t in tests])
                for (a, b, _), pa in zip(tests, adj):
                    key = (cls(inst), a, b); cnt[key] = cnt.get(key, 0) + (pa < ALPHA)
            sig[var] = cnt
        keys = sorted(sig['CUR'])
        diff = [(k, sig['CUR'][k], sig['BG'][k], sig['AST'][k]) for k in keys
                if not (sig['CUR'][k] == sig['BG'][k] == sig['AST'][k])]
        same = len(keys) - len(diff)
        report.append(f"\n=== {name}: {len(df)} runs, {len(keys)} (class, A better than B) cells; identical in all three variants: {same}")
        tot = {v: sum(sig[v].values()) for v in sig}
        report.append(f"total significant instance-pairs: CUR {tot['CUR']}, BG {tot['BG']}, AST {tot['AST']}")
        if diff:
            report.append("cells that differ (class, A > B: CUR / BG / AST instances of 10):")
            for (c, a, b), x, y, z in diff:
                report.append(f"  {c}  {a} > {b}: {x} / {y} / {z}")
        means = df.groupby(['cls', 'algo'])[['CUR', 'AST', 'BG']].mean().round(3)
        report.append("mean per class (CUR and AST: relative HV %, higher better; BG: HV-indicator, lower better):")
        report.append(means.unstack('cls').to_string())
        print('\n'.join(report[-4:]), flush = True)
    tag = '_'.join(only) if only else 'all'
    with open(os.path.join(OUT, f'report_{tag}.txt'), 'w') as f:
        f.write(__doc__ + '\n'.join(report) + '\n')

if __name__ == '__main__':
    main()
