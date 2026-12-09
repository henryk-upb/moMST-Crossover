#!/usr/bin/env python
import os
import random
import sys
import time

import pandas as pd

# expyrimenter is a git submodule under external/expyrimenter/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "external", "expyrimenter"))
from Experiments.Registry import Registry
from Experiments.Backend import JoblibRunnerBackend, SequentialRunnerBackend

from Graph.Graph import Graph
from EA.Algorithms import NSGA2
from EA.Operators import UnionCrossoverSampled, IntersectionCrossoverSampled, XORCrossoverSampled
from EA.utils.EdgeOrderer import EdgeOrdererExact
from EA.utils.EdgeSampler import EdgeSamplerUniform
from EA.utils.RandomWeightSampler import RandomWeightSampler
from crossover_runner_expyrimenter import setup_initializer, objective_fun
import pc_sweep_exact_xor_runner_expyrimenter as hybrid_setup

'''
SAMPLED CROSSOVER WITH SIGMA = 100 (ex28)

Same setup and seeds as ex18 (pure sampled CX) and ex20 (sampled hybrids),
only the number of sampled edges is sigma = n = 100 instead of n/2 = 50.
  * UNION-S100, INTER-S100, XOR-S100: pure sampled crossover
  * HYB-UCX-S100, HYB-XCX-S100: sampled CX + USGS-PRE, p_crossover = 0.4
Baselines with sigma = 50: ex18 (UNION-S, INTER-S, XOR-S), ex20 (HYB-UCX-S, HYB-XCX-S).
'''

REGISTRY_PATH = "results/approximations/ex28_sampled_sigma100"
SIGMA = 100
PURE = {"UNION-S100": UnionCrossoverSampled, "INTER-S100": IntersectionCrossoverSampled,
        "XOR-S100": XORCrossoverSampled}
HYBRIDS = {"HYB-UCX-S100": UnionCrossoverSampled, "HYB-XCX-S100": XORCrossoverSampled}
CONFIGS = list(PURE) + list(HYBRIDS)
HYBRID_PC = 0.4
MU = 100
LAMBDAA = 100
GENS = 100


def make_crossover(graph, cls):
    # identical construction to crossover_runner_expyrimenter.setup_crossover, only sigma differs
    obj = cls(graph, EdgeSamplerUniform(graph.get_edges()), EdgeOrdererExact(), RandomWeightSampler(), sigma=SIGMA)
    return lambda x, y: obj.create(x, y)


def make_runner(registry_path, max_gens=None):
    def run_experiment(jobid, params):
        path_to_instance = params["instance"]
        config = params["config"]
        repl = int(params["repl"])

        # common random numbers: same seed rule as ex10/ex18/ex20
        random.seed(repl)
        seed = random.randint(1, 1_000_000)
        random.seed(seed)

        graph = Graph.import_grapherator_format(path_to_instance)
        n = graph.get_n()

        gens = max_gens if max_gens is not None else GENS
        max_evals = MU + LAMBDAA * gens

        if config in PURE:
            algo_kwargs = dict(crossover=make_crossover(graph, PURE[config]), mutator=None)
        elif config in HYBRIDS:
            algo_kwargs = dict(crossover=make_crossover(graph, HYBRIDS[config]),
                               mutator=hybrid_setup.setup_mutator(graph, n), p_crossover=HYBRID_PC)
        else:
            raise ValueError(f"unknown configuration {config}")

        algorithm = NSGA2(
            mu=MU,
            lambdaa=LAMBDAA,
            initializer=setup_initializer(graph),
            objective_fun=objective_fun,
            max_evals=max_evals,
            log_every=10,
            **algo_kwargs)

        start_time = time.time()
        start_cpu = time.process_time()
        algorithm.run()
        cpu_time = time.process_time() - start_cpu
        total_time = time.time() - start_time

        out_path = os.path.join(registry_path, "experiments", str(jobid))
        os.makedirs(out_path, exist_ok=True)
        algorithm.write_result(out_path, total_time)
        with open(os.path.join(out_path, "cpu_time.csv"), "w") as f:
            f.write(f"{cpu_time}\n")

        return {"runtime": total_time, "cpu_time": cpu_time}

    return run_experiment


def build_registry(registry_path, instances, configs, repls, backend=None):
    reg = Registry(path=registry_path, overwrite=True, backend=backend or SequentialRunnerBackend())
    reg.add_jobs(instance=instances, config=configs, repl=repls)
    return reg


if __name__ == "__main__":
    path_to_instances = "instances/100"
    instances = sorted((os.path.join(path_to_instances, f) for f in os.listdir(path_to_instances)),
                       key=lambda p: (int(p.rsplit("_", 1)[1].split(".")[0]), p))
    repls = list(range(1, 11))

    reg = build_registry(REGISTRY_PATH, instances, CONFIGS, repls,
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
