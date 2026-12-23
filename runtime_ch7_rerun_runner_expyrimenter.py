#!/usr/bin/env python
'''
EX46: OWN RUNTIME BATCH FOR CH. 7 (FIG. hybrid runtime, Fig. 7.4)

ex44 measured all runtime configurations in one batch, so Fig. 5.3 and Fig. 7.4 showed the same
UNION, INTER, XOR and USGS-PRE runs. Henry wants every runtime figure to be its own test, so this
registry measures the five configurations of Fig. 7.4 in one shuffled batch:
  * UNION, INTER, XOR:  pure crossover (UCX, ICX, XCX)
  * USGS-PRE:           pure mutation
  * HYB-XCX:            exact XCX + USGS-PRE, either/or, p_c = 0.4
All 40 instances, repetitions 1-20, 100 generations. Runner, seed rule and CPU time measurement
are taken unchanged from ex26 (twenty_repetitions_runner_expyrimenter.py), as in ex44 and ex45, so
the fronts are identical to the existing runs and only the runtimes are new.
Fig. 5.3 keeps ex44, Ch. 9 uses ex45.

Complete rerun: the first run (registry ex46_runtime_ch7) stopped after 2279 of 4000 jobs and is
kept unused, so that all 4000 runtimes come from one batch.

  python3 runtime_ch7_rerun_runner_expyrimenter.py
'''
import os
import sys

import twenty_repetitions_runner_expyrimenter as ex26
from Experiments.Backend import JoblibRunnerBackend

REGISTRY_PATH = "results/approximations/ex46_runtime_ch7_rerun"
CONFIGS = ["UNION", "INTER", "XOR", "USGS-PRE", "HYB-XCX"]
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
