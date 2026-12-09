#!/usr/bin/env python
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "external", "expyrimenter"))
from Experiments.Backend import JoblibRunnerBackend

from sampled_hybrids_runner_expyrimenter import make_runner, build_registry

'''
SAMPLED HYBRIDS AGAINST USGS-PRE ON THE 50-NODE INSTANCES (ex31)

Same setup as ex20 (sampled_hybrids_runner_expyrimenter.py): NSGA-II with mu = lambda = 100,
100 generations, either/or hybrid with p_crossover = 0.4, sigma = n/2 (here 25), and the same
seed rule (seed derived from repl). Only the instance set changes: instances/50 (C1 to C4,
10 instances each, n = 50, complete graphs with 1225 edges). 20 repetitions as in the thesis tests.

Configurations: HYB-UCX-S, HYB-XCX-S (the two sampled hybrids of Chapter 9) and USGS-PRE.

The relative HV uses its own reference front built from this registry only
(python analysis/reference_fronts.py --registries 'ex31_*' --out results/reference_fronts_n50),
since the thesis reference front A* covers only the 100-node instances.
'''

REGISTRY_PATH = "results/approximations/ex31_sampled_hybrids_n50"
CONFIGS = ["HYB-UCX-S", "HYB-XCX-S", "USGS-PRE"]
REPLS = list(range(1, 21))


if __name__ == "__main__":
    path_to_instances = "instances/50"
    instances = sorted((os.path.join(path_to_instances, f) for f in os.listdir(path_to_instances)),
                       key=lambda p: (int(p.rsplit("_", 1)[1].split(".")[0]), p))

    reg = build_registry(REGISTRY_PATH, instances, CONFIGS, REPLS,
                         backend=JoblibRunnerBackend(ncores=os.cpu_count() - 1))
    print(reg)

    runner = make_runner(REGISTRY_PATH)
    reg.run(runner, batchsize=3 * (os.cpu_count() - 1))

    print(reg)
    print("failed:", reg.get_failed())
    if reg.get_failed():
        reg.show_logs(reg.get_failed())

    res = reg.get_results(jobids=reg.get_done(), simplify=True)
    print(pd.DataFrame(res).to_string())
