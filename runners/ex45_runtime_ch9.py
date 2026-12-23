#!/usr/bin/env python
'''
EX45: OWN RUNTIME BATCH FOR CH. 9 (FIG. hy-s vs hy runtime)

ex44 measured all runtime configurations in one batch, and Ch. 5, 7 and 9 reused the same
USGS-PRE (and HY-XCX) runs. Henry wants the Ch. 9 runtime figure to be its own test, so this
registry measures only the four configurations of that figure in one shuffled batch:
  * HYB-UCX-S, HYB-XCX-S:  sampled crossover + USGS-PRE, either/or, p_c = 0.4
  * HYB-XCX:               exact XCX + USGS-PRE, either/or, p_c = 0.4
  * USGS-PRE:              pure mutation
All 40 instances, repetitions 1-20, 100 generations. Runner, seed rule and CPU time measurement
are taken unchanged from ex26 (twenty_repetitions_runner_expyrimenter.py), as in ex44, so the
fronts are identical to the existing runs and only the runtimes are new.
Fig. 5.3 and Ch. 7 keep ex44.

  python3 runtime_ch9_runner_expyrimenter.py
'''
import os
import sys

import twenty_repetitions_runner_expyrimenter as ex26
from Experiments.Backend import JoblibRunnerBackend

REGISTRY_PATH = "results/approximations/ex45_runtime_ch9"
CONFIGS = ["HYB-UCX-S", "HYB-XCX-S", "HYB-XCX", "USGS-PRE"]
REPLS = list(range(1, 21))


if __name__ == "__main__":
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
