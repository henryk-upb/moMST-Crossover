#!/usr/bin/env python
import os
import sys

import pandas as pd

# expyrimenter is a git submodule under external/expyrimenter/ (see
# .gitmodules) -- it is its own top-level "Experiments" package, so it
# needs its own sys.path entry rather than living at the repo root.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "external", "expyrimenter"))
from Experiments.Backend import JoblibRunnerBackend

from crossover_runner_expyrimenter import setup_crossover
from pc_sweep_exact_xor_runner_expyrimenter import make_runner, build_registry, PC_VALUES

'''
P_CROSSOVER SWEEP, SAMPLED UNION (UCX-S), ALL INSTANCES

Same design as ex17 (pc_sweep_exact_xor_all_runner_expyrimenter.py: Mode 1 "either/or" with
USGS-PRE, p_crossover in {0.0, 0.1, ..., 1.0}, all 40 instances, 10 repetitions, same seeds),
but with the sampled union crossover UCX-S (crossover_runner_expyrimenter.setup_crossover(graph,
"UNION-S", n), sigma = n/2, identical to HYB-UCX-S in ex20) instead of the exact XOR.
p_crossover = 0.0 -> USGS-PRE only (identical to ex17); p_crossover = 1.0 -> UCX-S only.
'''

REGISTRY_PATH = "results/approximations/ex24_pc_sweep_sampled_union_all"


def setup_ucx_s(graph, n):
    return setup_crossover(graph, "UNION-S", n)


if __name__ == "__main__":
    path_to_instances = "instances/100"
    instances = sorted((os.path.join(path_to_instances, f) for f in os.listdir(path_to_instances)),
                       key=lambda p: (int(p.rsplit("_", 1)[1].split(".")[0]), p))
    repls = list(range(1, 11))

    reg = build_registry(REGISTRY_PATH, instances, PC_VALUES, repls,
                         backend=JoblibRunnerBackend(ncores=os.cpu_count() - 1))
    print(reg)

    runner = make_runner(REGISTRY_PATH, crossover_factory=setup_ucx_s)
    reg.run(runner, batchsize=3 * (os.cpu_count() - 1))

    print(reg)
    print("failed:", reg.get_failed())
    if reg.get_failed():
        reg.show_logs(reg.get_failed())

    res = reg.get_results(jobids=reg.get_done(), simplify=True)
    print(pd.DataFrame(res).to_string())
