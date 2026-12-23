#!/usr/bin/env python
'''
EX10: RUNTIME OF THE PURE CROSSOVER OPERATORS (and all other runtime configurations in one batch)

Runs every configuration of the runtime comparisons together in one shuffled batch, so that all
CPU times are measured under the same conditions:
  * UNION, INTER, XOR:        pure exact crossover
  * USGS-PRE:                 pure mutation
  * HYB-XCX:                  exact XCX + USGS-PRE, either/or, p_c = 0.4
  * HYB-UCX-S, HYB-XCX-S:     sampled crossover + USGS-PRE, either/or, p_c = 0.4
All 40 instances, repetitions 1-20, 100 generations. Runner, seed rule and CPU time measurement
come from common_runtime.py, so the fronts are identical to ex01 to ex05 and only the runtimes
are new. The runtime figure of the pure crossover operators uses UNION, INTER, XOR and USGS-PRE.

  python3 runners/ex10_runtime_pure_cx.py          # full batch
  python3 runners/ex10_runtime_pure_cx.py check    # one job, compared with ex05
'''
import filecmp
import os
import sys

import pandas as pd

import common_runtime as rt
os.chdir(rt.ROOT)   # relative paths (instances/, results/) work from any working directory
from Experiments.Backend import JoblibRunnerBackend

REGISTRY_PATH = "results/approximations/ex10_runtime_pure_cx"
CONFIGS = ["UNION", "INTER", "XOR", "USGS-PRE", "HYB-XCX", "HYB-UCX-S", "HYB-XCX-S"]
REPLS = list(range(1, 21))
CHECK_REGISTRY = "results/approximations/ex05_sampled_hybrids"


def check():
    '''Re-run one ex05 job (HYB-UCX-S, first instance, repl 11) and compare its fronts byte by byte.'''
    design = pd.read_csv(os.path.join(CHECK_REGISTRY, "design.csv"))
    row = design[(design["config"] == "HYB-UCX-S") & (design["repl"] == 11)].iloc[0]
    path = os.path.join("results", "smoke", "check_ex10")
    os.makedirs(path, exist_ok = True)
    rt.make_runner(path)(1, {"instance": row["instance"], "config": "HYB-UCX-S", "repl": 11})
    new = os.path.join(path, "experiments", "1")
    old = os.path.join(CHECK_REGISTRY, "experiments", str(row["jobid"]))
    same = all(filecmp.cmp(os.path.join(new, f), os.path.join(old, f), shallow = False)
               for f in ("pf.csv", "trajectory.csv"))
    print(f"check ex05 job {row['jobid']}: identical = {same}")
    return same


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        sys.exit(0 if check() else 1)
    if os.path.exists(REGISTRY_PATH):
        sys.exit(f"{REGISTRY_PATH} already exists, not overwriting it")
    ncores = os.cpu_count() - 1
    reg = rt.build_registry(REGISTRY_PATH, rt.instance_list(), CONFIGS, REPLS,
                            backend = JoblibRunnerBackend(ncores = ncores))
    print(reg)
    reg.run(rt.make_runner(REGISTRY_PATH), batchsize = 3 * ncores)   # shuffled by default
    print(reg)
    print("failed:", reg.get_failed())
    if reg.get_failed():
        reg.show_logs(reg.get_failed())
