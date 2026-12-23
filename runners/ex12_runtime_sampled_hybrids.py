#!/usr/bin/env python
'''
EX12: RUNTIME OF THE SAMPLED HYBRIDS

Own batch for the runtime comparison of the sampled hybrids: the four configurations below in one
shuffled batch, so that their CPU times are measured under the same conditions:
  * HYB-UCX-S, HYB-XCX-S:  sampled crossover + USGS-PRE, either/or, p_c = 0.4
  * HYB-XCX:               exact XCX + USGS-PRE, either/or, p_c = 0.4
  * USGS-PRE:              pure mutation
All 40 instances, repetitions 1-20, 100 generations. Runner, seed rule and CPU time measurement
come from common_runtime.py, so the fronts are identical to ex05 and only the runtimes are new.

  python3 runners/ex12_runtime_sampled_hybrids.py
'''
import os
import sys

import common_runtime as rt
os.chdir(rt.ROOT)   # relative paths (instances/, results/) work from any working directory
from Experiments.Backend import JoblibRunnerBackend

REGISTRY_PATH = "results/approximations/ex12_runtime_sampled_hybrids"
CONFIGS = ["HYB-UCX-S", "HYB-XCX-S", "HYB-XCX", "USGS-PRE"]
REPLS = list(range(1, 21))


if __name__ == "__main__":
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
