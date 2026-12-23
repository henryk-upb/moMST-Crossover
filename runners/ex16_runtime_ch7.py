#!/usr/bin/env python
'''
EX46: OWN RUNTIME BATCH FOR CH. 7 (FIG. hybrid runtime, Fig. 7.4)

ex15 measured all runtime configurations in one batch, so Fig. 5.3 and Fig. 7.4 showed the same
UNION, INTER, XOR and USGS-PRE runs. Henry wants every runtime figure to be its own test, so this
registry measures the five configurations of Fig. 7.4 in one shuffled batch:
  * UNION, INTER, XOR:  pure crossover (UCX, ICX, XCX)
  * USGS-PRE:           pure mutation
  * HYB-XCX:            exact XCX + USGS-PRE, either/or, p_c = 0.4
All 40 instances, repetitions 1-20, 100 generations. Runner, seed rule and CPU time measurement
are taken unchanged from ex10 (ex10_repetitions_11_20.py), as in ex15 and ex17, so
the fronts are identical to the existing runs and only the runtimes are new.
Fig. 5.3 keeps ex15, Ch. 9 uses ex17.

Complete rerun: the first run (registry preliminary/ex46_runtime_ch7) stopped after 2279 of 4000 jobs and is
kept unused, so that all 4000 runtimes come from one batch.

  python3 runners/ex16_runtime_ch7.py
'''
import os
import sys

import ex10_repetitions_11_20 as ex10
from Experiments.Backend import JoblibRunnerBackend

REGISTRY_PATH = "results/approximations/ex16_runtime_ch7"
CONFIGS = ["UNION", "INTER", "XOR", "USGS-PRE", "HYB-XCX"]
REPLS = list(range(1, 21))


if __name__ == "__main__":
    if os.path.exists(REGISTRY_PATH):
        sys.exit(f"{REGISTRY_PATH} already exists, not overwriting it")
    ncores = os.cpu_count() - 1
    reg = ex10.build_registry(REGISTRY_PATH, ex10.instance_list(), CONFIGS, REPLS,
                              backend = JoblibRunnerBackend(ncores = ncores))
    print(reg)
    reg.run(ex10.make_runner(REGISTRY_PATH), batchsize = 3 * ncores)   # shuffled by default
    print(reg)
    print("failed:", reg.get_failed())
    if reg.get_failed():
        reg.show_logs(reg.get_failed())
