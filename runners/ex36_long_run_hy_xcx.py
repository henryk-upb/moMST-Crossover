#!/usr/bin/env python
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
sys.path[:0] = [ROOT, os.path.join(ROOT, "external", "expyrimenter")]
from Experiments.Backend import JoblibRunnerBackend

import ex20_sampled_hybrids as ex20

'''
LONG RUNS ON ALL INSTANCES: 1000 GENERATIONS, INITIAL HYBRID (ex36)

Like ex23 (ex23_long_run_hybrids.py), but on all 40 instances with n = 100
(C1 to C4, 10 each) instead of one instance per class:
  * HYB-XCX: the initial hybrid, XCX + USGS-PRE, either/or, p_crossover = 0.4
  (adds the initial hybrid to ex32, which ran HYB-UCX-S, HYB-XCX-S and USGS-PRE)
Budget 1000 generations (mu + lambda * 1000 = 100,100 evaluations), 10 repetitions, same seed
rule as ex20, so generations 0 to 100 reproduce the ex20 runs. Population logged every
10 generations; every job additionally writes the CPU time (cpu_time.csv).
'''

REGISTRY_PATH = "results/approximations/ex36_long_run_hy_xcx"
CONFIGS = ["HYB-XCX"]
GENS = 1000


if __name__ == "__main__":
    path_to_instances = "instances/100"
    instances = sorted((os.path.join(path_to_instances, f) for f in os.listdir(path_to_instances)),
                       key=lambda p: (int(p.rsplit("_", 1)[1].split(".")[0]), p))
    repls = list(range(1, 11))

    reg = ex20.build_registry(REGISTRY_PATH, instances, CONFIGS, repls,
                              backend=JoblibRunnerBackend(ncores=os.cpu_count() - 1))
    print(reg)

    runner = ex20.make_runner(REGISTRY_PATH, max_gens=GENS)
    reg.run(runner, batchsize=os.cpu_count() - 1)

    print(reg)
    print("failed:", reg.get_failed())
    if reg.get_failed():
        reg.show_logs(reg.get_failed())

    res = reg.get_results(jobids=reg.get_done(), simplify=True)
    print(pd.DataFrame(res).to_string())
