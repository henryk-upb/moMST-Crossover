#!/usr/bin/env python
import os
import sys

import pandas as pd

# expyrimenter is a git submodule under external/expyrimenter/ (see
# .gitmodules) -- it is its own top-level "Experiments" package, so it
# needs its own sys.path entry rather than living at the repo root.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
sys.path[:0] = [ROOT, os.path.join(ROOT, "external", "expyrimenter")]
os.chdir(ROOT)   # relative paths (instances/, results/) work from any working directory
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from Experiments.Backend import JoblibRunnerBackend

import ex05_sampled_hybrids as ex05
from fig_operators import choose_instances

'''
LONG RUNS: 1000 GENERATIONS

Same configurations, operators and seeds as ex05 (ex05_sampled_hybrids.py), but
with a budget of 1000 instead of 100 generations (mu + lambda * 1000 = 100,100 evaluations):
  * HYB-UCX-S, HYB-XCX-S: sampled UCX-S / XCX-S + USGS-PRE, either/or, p_crossover = 0.4
  * HYB-XCX:              exact XCX + USGS-PRE, p_crossover = 0.4
  * USGS-PRE:             pure mutation
One instance per class (chosen like fig_operators.py --seed 1, i.e. the
representatives of the single-instance thesis figures), 10 repetitions. Every job additionally
writes the CPU time (cpu_time.csv).
'''

REGISTRY_PATH = "results/approximations/ex08_long_run_hybrids"
CONFIGS = ["HYB-UCX-S", "HYB-XCX-S", "HYB-XCX", "USGS-PRE"]
GENS = 1000
SEED = 1


if __name__ == "__main__":
    path_to_instances = "instances/100"
    all_instances = [{"instance": os.path.join(path_to_instances, f)} for f in sorted(os.listdir(path_to_instances))]
    instances = sorted(choose_instances(all_instances, SEED).values())
    repls = list(range(1, 11))

    reg = ex05.build_registry(REGISTRY_PATH, instances, CONFIGS, repls,
                              backend=JoblibRunnerBackend(ncores=os.cpu_count() - 1))
    print(reg)

    runner = ex05.make_runner(REGISTRY_PATH, max_gens=GENS)
    reg.run(runner, batchsize=os.cpu_count() - 1)

    print(reg)
    print("failed:", reg.get_failed())
    if reg.get_failed():
        reg.show_logs(reg.get_failed())

    res = reg.get_results(jobids=reg.get_done(), simplify=True)
    print(pd.DataFrame(res).to_string())
