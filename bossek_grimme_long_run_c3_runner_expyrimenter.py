#!/usr/bin/env python
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "external", "expyrimenter"))
from Experiments.Backend import JoblibRunnerBackend

import bossek_grimme_comparison_runner_expyrimenter as ex30

'''
ex37: ALL OPERATORS OF FIG. A.1 (ex30) OVER 1000 GENERATIONS, ONE C3 INSTANCE, ONE REPETITION

Quick look at the long-term behaviour of the 11 operators of ex30 (8 mutation operators of the
Bossek & Grimme library + UCX, XCX-S, HYB-UCX-S), same setups and seed rule as ex30, so
generations 0 to 100 reproduce the ex30 runs. Instance: C3 _10 (the C3 instance of the thesis
Pareto-front figures, choose_instances seed 1), repetition 1, 1000 generations. No statistics.
'''

REGISTRY_PATH = "results/approximations/ex37_bg_long_run_c3"
INSTANCE = "instances/100/CLASS3_100_4950_0_2_UNG_CEG_-0.95--CORWG_10.graph"
GENS = 1000


if __name__ == "__main__":
    reg = ex30.build_registry(REGISTRY_PATH, [INSTANCE], ex30.CONFIGS, [1],
                              backend=JoblibRunnerBackend(ncores=os.cpu_count() - 1))
    print(reg)
    reg.run(ex30.make_runner(REGISTRY_PATH, max_gens=GENS), batchsize=len(ex30.CONFIGS))
    print(reg)
    print("failed:", reg.get_failed())
    if reg.get_failed():
        reg.show_logs(reg.get_failed())
    print(pd.DataFrame(reg.get_results(jobids=reg.get_done(), simplify=True)).to_string())
