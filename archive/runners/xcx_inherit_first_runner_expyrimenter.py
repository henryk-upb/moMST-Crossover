#!/usr/bin/env python
import os
import random
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "external", "expyrimenter"))
from Experiments.Registry import Registry
from Experiments.Backend import JoblibRunnerBackend, SequentialRunnerBackend

from Graph.Graph import Graph
from EA.Algorithms import NSGA2
from EA.Operators import XORCrossoverInheritFirst
from EA.utils.RandomWeightSampler import RandomWeightSampler
from EA.utils.EdgeOrderer import EdgeOrdererExact
from crossover_runner_expyrimenter import setup_initializer, objective_fun
import pc_sweep_exact_xor_runner_expyrimenter as hybrid_setup

'''
EX27: XCX WITH THE SYMMETRIC DIFFERENCE INSERTED FIRST (XOR-R)

XORCrossoverInheritFirst: the edges of R = E(T1) xor E(T2) are inserted first (lambda-order);
only if (V, R) is not connected are the intersection edges added on top (lambda-order).
The XCX of the thesis (XORCrossover) instead mixes R and I in one lambda-ordered list in
the fallback case. Without fallback both operators are identical.

  * XOR-R:      pure crossover          (baseline: ex10 XOR)
  * HYB-XOR-R:  XOR-R + USGS-PRE, p_c = 0.4, either/or (baseline: ex19 HYBRID-0.4)

All 40 instances, repl 1-10, same seed rule as ex10/ex19 (common random numbers).
Per job, fallback.csv stores the number of crossover calls and fallback calls.

  python xcx_inherit_first_runner_expyrimenter.py
'''

REGISTRY_PATH = "results/approximations/ex27_xcx_inherit_first"
CONFIGS = ["XOR-R", "HYB-XOR-R"]
REPLS = list(range(1, 11))
HYBRID_PC = 0.4
MU = 100
LAMBDAA = 100
GENS = 100


def make_runner(registry_path, max_gens=None):
    def run_experiment(jobid, params):
        config = params["config"]
        repl = int(params["repl"])

        random.seed(repl)
        seed = random.randint(1, 1_000_000)
        random.seed(seed)

        graph = Graph.import_grapherator_format(params["instance"])
        n = graph.get_n()
        gens = max_gens if max_gens is not None else GENS

        cx = XORCrossoverInheritFirst(graph, EdgeOrdererExact(), RandomWeightSampler())
        crossover = lambda x, y: cx.create(x, y)
        if config == "XOR-R":
            algo_kwargs = dict(crossover=crossover, mutator=None)
        elif config == "HYB-XOR-R":
            algo_kwargs = dict(crossover=crossover, mutator=hybrid_setup.setup_mutator(graph, n),
                               p_crossover=HYBRID_PC)
        else:
            raise ValueError(config)

        algorithm = NSGA2(mu=MU, lambdaa=LAMBDAA, initializer=setup_initializer(graph),
                          objective_fun=objective_fun, max_evals=MU + LAMBDAA * gens,
                          log_every=10, **algo_kwargs)

        start_time = time.time()
        algorithm.run()
        total_time = time.time() - start_time

        out_path = os.path.join(registry_path, "experiments", str(jobid))
        os.makedirs(out_path, exist_ok=True)
        algorithm.write_result(out_path, total_time)
        with open(os.path.join(out_path, "fallback.csv"), "w") as f:
            f.write(f"n_calls,n_fallback\n{cx.n_calls},{cx.n_fallback}\n")

        return {"runtime": total_time, "n_calls": cx.n_calls, "n_fallback": cx.n_fallback}

    return run_experiment


def instance_list(path_to_instances="instances/100"):
    return sorted((os.path.join(path_to_instances, f) for f in os.listdir(path_to_instances)),
                  key=lambda p: (int(p.rsplit("_", 1)[1].split(".")[0]), p))


if __name__ == "__main__":
    reg = Registry(path=REGISTRY_PATH, overwrite=True,
                   backend=JoblibRunnerBackend(ncores=os.cpu_count() - 1))
    reg.add_jobs(instance=instance_list(), config=CONFIGS, repl=REPLS)
    print(reg)
    reg.run(make_runner(REGISTRY_PATH), batchsize=3 * (os.cpu_count() - 1))
    print(reg)
    print("failed:", reg.get_failed())
    if reg.get_failed():
        reg.show_logs(reg.get_failed())
