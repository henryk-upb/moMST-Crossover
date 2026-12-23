#!/usr/bin/env python
'''
EX44: ALL RUNTIME MEASUREMENTS OF THE THESIS IN ONE BATCH

The runtime figures of Ch. 5, 7 and 9 came from different registries (ex19 + ex26, ex20 + ex26),
which ran at different times, and the CPU speed of the MacBook varies between them. This registry
runs every configuration of the three runtime figures together, in one shuffled batch, so that all
CPU times are measured under the same conditions:
  * UNION, INTER, XOR:        pure exact crossover (Fig. 5.3, Ch. 7)
  * USGS-PRE:                 pure mutation
  * HYB-XCX:                  exact XCX + USGS-PRE, either/or, p_c = 0.4
  * HYB-UCX-S, HYB-XCX-S:     sampled crossover + USGS-PRE, either/or, p_c = 0.4
All 40 instances, repetitions 1-20, 100 generations. The runner, the seed rule and the CPU time
measurement are taken unchanged from ex26 (twenty_repetitions_runner_expyrimenter.py), so the fronts
are identical to the existing runs and only the runtimes are new.

  python3 runtime_one_batch_runner_expyrimenter.py          # full batch
  python3 runtime_one_batch_runner_expyrimenter.py check    # one job, compared with ex26
'''
import filecmp
import os
import sys

import pandas as pd

import twenty_repetitions_runner_expyrimenter as ex26
from Experiments.Backend import JoblibRunnerBackend

REGISTRY_PATH = "results/approximations/ex44_runtime_one_batch"
CONFIGS = ["UNION", "INTER", "XOR", "USGS-PRE", "HYB-XCX", "HYB-UCX-S", "HYB-XCX-S"]
REPLS = list(range(1, 21))


def check():
    '''Re-run one ex26 job (HYB-UCX-S, first instance, repl 11) and compare its fronts byte by byte.'''
    design = pd.read_csv(os.path.join(ex26.REGISTRY_PATH, "design.csv"))
    row = design[(design["config"] == "HYB-UCX-S") & (design["repl"] == 11)].iloc[0]
    path = os.path.join("results", "smoke", "check_ex44")
    os.makedirs(path, exist_ok = True)
    ex26.make_runner(path)(1, {"instance": row["instance"], "config": "HYB-UCX-S", "repl": 11})
    new = os.path.join(path, "experiments", "1")
    old = os.path.join(ex26.REGISTRY_PATH, "experiments", str(row["jobid"]))
    same = all(filecmp.cmp(os.path.join(new, f), os.path.join(old, f), shallow = False)
               for f in ("pf.csv", "trajectory.csv"))
    print(f"check ex26 job {row['jobid']}: identical = {same}")
    return same


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        sys.exit(0 if check() else 1)
    if os.path.exists(REGISTRY_PATH):
        sys.exit(f"{REGISTRY_PATH} already exists, not overwriting it")
    ncores = os.cpu_count() - 1
    reg = ex26.build_registry(REGISTRY_PATH, ex26.instance_list(), CONFIGS, REPLS,
                              backend = JoblibRunnerBackend(ncores = ncores))
    print(reg)
    reg.run(ex26.make_runner(REGISTRY_PATH), batchsize = 3 * ncores)   # shuffled by default
    print(reg)
    print("failed:", reg.get_failed())
    if reg.get_failed():
        reg.show_logs(reg.get_failed())
