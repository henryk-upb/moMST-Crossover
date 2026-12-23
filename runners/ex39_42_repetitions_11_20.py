#!/usr/bin/env python
'''
EX39-EX42: REPETITIONS 11-20 FOR THE REMAINING THESIS EXPERIMENTS (2026-12-09)

ex26 already adds repetitions 11-20 for every configuration of Ch. 5, 7 and 9 (ex10, ex18, ex19,
ex20). This runner adds repetitions 11-20 for the remaining thesis experiments, with exactly the
setup of the original runners (same make_runner, same seed rule repl = k -> same seed for all
configurations). Each one goes into a NEW registry, so repetitions 1-10 stay untouched
(Registry(overwrite=True) would delete an existing folder):

  pc_sweep     ex39_pc_sweep_exact_xor_all_r11_20   as ex17 (p_c sweep, XCX + USGS-PRE), 4400 jobs
  bg           ex40_bossek_grimme_comparison_r11_20 as ex30 (B&G mutators vs ours),      4400 jobs
  long         ex41_long_run_all_instances_r11_20   as ex32 (1000 gens, sampled hybrids, USGS-PRE), 1200 jobs
  long_hy_xcx  ex42_long_run_hy_xcx_r11_20          as ex36 (1000 gens, HYB-XCX),                   400 jobs

Merge with analysis/merge_registries.py afterwards.

  python repetitions_11_20_runner_expyrimenter.py pc_sweep [--smoke]
  python repetitions_11_20_runner_expyrimenter.py bg       [--smoke]
  python repetitions_11_20_runner_expyrimenter.py long     [--smoke]
  python repetitions_11_20_runner_expyrimenter.py long_hy_xcx [--smoke]

--smoke: 2 generations, 1 instance, 2 repetitions, into results/smoke/<registry> (for a quick check).

  python repetitions_11_20_runner_expyrimenter.py check

--check / check: reproducibility test before the new repetitions. Re-runs one original job (repetition 1,
first instance) of ex17, ex30, ex32 and ex36 with the current code and compares pf.csv and
trajectory.csv with the stored files. Identical files = the current code still produces exactly the
runs of repetitions 1-10, so repetitions 11-20 are comparable.
'''
import filecmp
import os
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "external", "expyrimenter"))
from Experiments.Backend import JoblibRunnerBackend

import pc_sweep_exact_xor_runner_expyrimenter as pcs
import bossek_grimme_comparison_runner_expyrimenter as bg
import sampled_hybrids_runner_expyrimenter as ex20
import long_run_all_instances_runner_expyrimenter as ex32
import long_run_hy_xcx_runner_expyrimenter as ex36

REPLS = list(range(11, 21))

EXPERIMENTS = {
    # name: (registry, build_registry, make_runner, configs, gens, batchsize factor)
    "pc_sweep":    ("ex39_pc_sweep_exact_xor_all_r11_20", pcs.build_registry, pcs.make_runner, pcs.PC_VALUES, None, 3),
    "bg":          ("ex40_bossek_grimme_comparison_r11_20", bg.build_registry, bg.make_runner, bg.CONFIGS, None, 3),
    "long":        ("ex41_long_run_all_instances_r11_20", ex20.build_registry, ex20.make_runner, ex32.CONFIGS, ex32.GENS, 1),
    "long_hy_xcx": ("ex42_long_run_hy_xcx_r11_20", ex20.build_registry, ex20.make_runner, ex36.CONFIGS, ex36.GENS, 1),
}


# original registry and the configuration of the job re-run by check()
CHECK = {
    "pc_sweep":    ("ex17_pc_sweep_exact_xor_all", "p_crossover", "0.4"),
    "bg":          ("ex30_bossek_grimme_comparison", "config", "HYB-UCX-S"),
    "long":        ("ex32_long_run_all_instances", "config", "HYB-UCX-S"),
    "long_hy_xcx": ("ex36_long_run_hy_xcx", "config", "HYB-XCX"),
}


def check():
    ok_all = True
    for name, (orig, col, value) in CHECK.items():
        _, _, make_runner, _, gens, _ = EXPERIMENTS[name]
        design = pd.read_csv(os.path.join("results", "approximations", orig, "design.csv"), dtype = {col: str})
        row = design[(design[col] == value) & (design["repl"] == 1)].iloc[0]
        params = {"instance": row["instance"], col: float(value) if col == "p_crossover" else value, "repl": 1}
        path = os.path.join("results", "smoke", "check_" + orig)
        os.makedirs(path, exist_ok = True)
        runner = make_runner(path, max_gens = gens) if gens is not None else make_runner(path)
        runner(1, params)
        new, old = os.path.join(path, "experiments", "1"), os.path.join("results", "approximations", orig,
                                                                         "experiments", str(row["jobid"]))
        same = {f: filecmp.cmp(os.path.join(new, f), os.path.join(old, f), shallow = False)
                for f in ("pf.csv", "trajectory.csv")}
        ok = all(same.values())
        ok_all &= ok
        print(f"{'OK  ' if ok else 'DIFF'} {orig} job {row['jobid']} ({col} = {value}, repl 1): {same}")
    shutil.rmtree(os.path.join("results", "smoke"), ignore_errors = True)
    return ok_all


def instance_list(path_to_instances="instances/100"):
    return sorted((os.path.join(path_to_instances, f) for f in os.listdir(path_to_instances)),
                  key=lambda p: (int(p.rsplit("_", 1)[1].split(".")[0]), p))


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] in ("check", "--check"):
        sys.exit(0 if check() else 1)
    if len(sys.argv) < 2 or sys.argv[1] not in EXPERIMENTS:
        sys.exit(__doc__)
    name = sys.argv[1]
    smoke = "--smoke" in sys.argv
    registry, build_registry, make_runner, configs, gens, bfac = EXPERIMENTS[name]

    instances, repls = instance_list(), REPLS
    path = os.path.join("results", "approximations", registry)
    if smoke:
        instances, repls, gens = instances[:1], REPLS[:2], 2
        path = os.path.join("results", "smoke", registry)
    elif os.path.exists(path):
        sys.exit(f"{path} exists already. Delete or rename it first (build_registry would overwrite it).")

    ncores = max(1, os.cpu_count() - 1)
    reg = build_registry(path, instances, configs, repls, backend=JoblibRunnerBackend(ncores=ncores))
    print(reg)
    runner = make_runner(path, max_gens=gens) if gens is not None else make_runner(path)
    reg.run(runner, batchsize=bfac * ncores)

    print(reg)
    print("failed:", reg.get_failed())
    if reg.get_failed():
        reg.show_logs(reg.get_failed())
    res = reg.get_results(jobids=reg.get_done(), simplify=True)
    print(pd.DataFrame(res).describe().to_string())
