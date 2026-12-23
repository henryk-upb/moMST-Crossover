#!/usr/bin/env python
'''
Shared reference for the relative hypervolume of every thesis figure and table.

For every instance, the reference front is the non-dominated set of ALL solutions found by
ALL configurations of the experiments ex01 to ex09 and of the preliminary runs listed in
REGISTRY_GLOBS (n = 100; the two early 1000-generation runs preliminary/ex05_1000gens_* only
cover instance C1 _6): every logged population of every
generation snapshot (trajectory.csv, every 10 generations) and the final front (pf.csv), over
all repetitions. The reference point is shared as well: the largest c1 and c2 over all these
solutions, plus a margin of 5 % (as determine_reference_point in lib_hypervolume.py, but
over all experiments instead of a single registry).

    relative HV = 100 * HV(front, ref) / HV(reference front, ref)

so 100 % means the same front quality in every chapter, and no run can exceed 100 %.

    python analysis/data_reference_fronts.py           # (re)build into results/reference_fronts/
    python analysis/data_reference_fronts.py --summary # per instance: |reference front|, contributing experiments

Analysis scripts use load_reference() and relative_hv().
'''
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib_hypervolume import hypervolume_2d

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APPROX = os.path.join(ROOT, 'results', 'approximations')
# reference read by the analysis scripts: A* in data/ by default, REFERENCE_FRONTS_DIR selects another one
DEFAULT_DIR = os.path.join('data', 'reference_fronts_ast_20reps')
OUT_DIR = os.path.join(ROOT, os.environ.get('REFERENCE_FRONTS_DIR', DEFAULT_DIR))
# A* (data/reference_fronts_ast_20reps): experiments ex01 to ex09 (not the runtime runs ex10 to ex12)
# plus preliminary runs, which are not part of this repository
REGISTRY_GLOBS = ['ex0[1-9]_*',
                  'preliminary/ex1[1-6]_*', 'preliminary/ex2[1245789]_*',
                  'preliminary/ex05_1000gens_*',            # 1000-generation runs on C1 _6 (n = 100)
                  'preliminary/ex05_sampled_hybrids_hyb_icx_s']   # HYB-ICX-S, repetitions 1-10
MARGIN = 0.05
# REF_MODE selects the reference point (2026-12-09):
#   'max': largest c1 and c2 over ALL logged solutions (incl. generation 0) x (1 + MARGIN)  [draft of 5.12.]
#   'ast': nadir of A* + (nadir - ideal of A*) / H with H = mu - 1 = 99, i.e. r = 1 + 1/H in the
#          normalised space of A* (Ishibuchi et al. 2018, Evol. Comput. 26(3)); used from 9.12. on
REF_MODE = os.environ.get('REF_MODE', 'max')
H = 99


def registries():
    return sorted(p for g in REGISTRY_GLOBS for p in glob.glob(os.path.join(APPROX, g))
                  if os.path.isfile(os.path.join(p, 'design.csv')))


def nondominated(points):
    '''Non-dominated subset (minimisation, 2 objectives) of an (N, 2) array, duplicates removed.'''
    pts = np.unique(points, axis = 0)            # sorted by c1, then c2
    keep, best_c2 = [], np.inf
    for c1, c2 in pts:
        if c2 < best_c2:
            keep.append((c1, c2))
            best_c2 = c2
    return np.array(keep)


def scan_job(job_dir):
    '''Non-dominated points and objective maxima of all solutions logged by one job.'''
    parts = [pd.read_csv(os.path.join(job_dir, f))[['c1', 'c2']].to_numpy()
             for f in ('trajectory.csv', 'pf.csv') if os.path.isfile(os.path.join(job_dir, f))]
    if not parts:
        return None
    pts = np.vstack(parts)
    return nondominated(pts), pts.max(axis = 0)


def build(n_jobs = -1):
    tasks = []
    for reg in registries():
        design = pd.read_csv(os.path.join(reg, 'design.csv'))
        for _, row in design.iterrows():
            tasks.append((os.path.basename(reg), os.path.normpath(row['instance']),
                          os.path.join(reg, 'experiments', str(row['jobid']))))
    results = Parallel(n_jobs = n_jobs, batch_size = 64)(delayed(scan_job)(d) for _, _, d in tasks)

    fronts, maxima = {}, {}
    for (reg, inst, _), res in zip(tasks, results):
        if res is None:
            continue
        nd, mx = res
        fronts.setdefault(inst, []).append(pd.DataFrame({'c1': nd[:, 0], 'c2': nd[:, 1], 'registry': reg}))
        maxima[inst] = np.maximum(maxima.get(inst, mx), mx)

    os.makedirs(OUT_DIR, exist_ok = True)
    front_rows, ref_rows = [], []
    for inst in sorted(fronts):
        allpts = pd.concat(fronts[inst], ignore_index = True)
        nd = nondominated(allpts[['c1', 'c2']].to_numpy())
        nd_df = pd.DataFrame(nd, columns = ['c1', 'c2'])
        # every experiment that found a point of the reference front
        src = allpts.merge(nd_df, on = ['c1', 'c2']).groupby(['c1', 'c2'])['registry'] \
                    .apply(lambda s: ';'.join(sorted(set(s)))).reset_index()
        src['instance'] = inst
        front_rows.append(src)
        if REF_MODE == 'ast':
            ideal, nadir = nd.min(axis = 0), nd.max(axis = 0)
            ref = tuple(nadir + (nadir - ideal) / H)
        else:
            ref = tuple(maxima[inst] * (1 + MARGIN))
        ref_rows.append({'instance': inst, 'ref_c1': ref[0], 'ref_c2': ref[1],
                         'hv_ref': hypervolume_2d(nd, ref), 'front_size': len(nd), 'ref_mode': REF_MODE})
    pd.concat(front_rows)[['instance', 'c1', 'c2', 'registry']] \
      .to_csv(os.path.join(OUT_DIR, 'reference_fronts.csv'), index = False)
    pd.DataFrame(ref_rows).to_csv(os.path.join(OUT_DIR, 'reference_points.csv'), index = False)
    with open(os.path.join(OUT_DIR, 'registries.txt'), 'w') as f:
        f.write('\n'.join(os.path.basename(r) for r in registries()) + '\n')


def load_reference():
    '''instance path (as in design.csv, normalised) -> (reference point, HV of the reference front).'''
    df = pd.read_csv(os.path.join(OUT_DIR, 'reference_points.csv'))
    return {r.instance: ((r.ref_c1, r.ref_c2), r.hv_ref) for r in df.itertuples()}


def reference_for(reference, instance):
    return reference[os.path.normpath(instance)]


def relative_hv(hv, hv_ref):
    return 100.0 * hv / hv_ref


def summary():
    fr = pd.read_csv(os.path.join(OUT_DIR, 'reference_fronts.csv'))
    rp = pd.read_csv(os.path.join(OUT_DIR, 'reference_points.csv'))
    print(rp.to_string(index = False))
    if 'registry' not in fr.columns:   # the shipped A* in data/ has no provenance column
        return
    share = fr.assign(registry = fr['registry'].str.split(';')).explode('registry') \
              .groupby('registry').size().sort_values(ascending = False)
    print('\npoints of the reference fronts found by each experiment (a point can be found by several):')
    print(share.to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', action = 'store_true')
    ap.add_argument('--registries', nargs = '+', default = None,
                    help = 'registry globs instead of the thesis set (e.g. preliminary/ex31_*)')
    ap.add_argument('--out', default = None, help = 'output folder of a rebuild (default results/reference_fronts, never data/)')
    ap.add_argument('--ref-mode', choices = ['max', 'ast'], default = None,
                    help = "reference point: 'max' (all solutions x 1.05) or 'ast' (nadir of A* + (nadir - ideal)/99)")
    args = ap.parse_args()
    if args.ref_mode:
        REF_MODE = args.ref_mode
    if args.registries:
        REGISTRY_GLOBS[:] = args.registries
    if args.out:
        OUT_DIR = os.path.join(ROOT, args.out)
    elif not args.summary:   # a rebuild must not overwrite the shipped A* in data/
        OUT_DIR = os.path.join(ROOT, 'results', 'reference_fronts')
    if not args.summary:
        build()
    summary()
