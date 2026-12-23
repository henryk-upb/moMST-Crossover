#!/usr/bin/env python
import math
import os
import random
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
sys.path[:0] = [ROOT, os.path.join(ROOT, "external", "expyrimenter")]
os.chdir(ROOT)   # relative paths (instances/, results/) work from any working directory
from Experiments.Registry import Registry
from Experiments.Backend import JoblibRunnerBackend, SequentialRunnerBackend

from Graph.Graph import Graph
from EA.Algorithms import NSGA2
from EA.Operators import RandomWalkMutator, EdgeExchangeMutator, USGMutator
from EA.utils.EdgeSampler import EdgeSamplerUniform
from common_crossover import setup_initializer, setup_crossover, objective_fun
from common_mutation import setup_mutator as setup_mutator_by_name
import common_hybrid as hybrid_setup

'''
ex09: ALL MUTATION OPERATORS OF BOSSEK & GRIMME VS. OUR OPERATORS

Mutation operators from the Bossek & Grimme library (EA/Operators.py), with the parameter
settings of their GECCO'24 runner (experimentsBossek/ex04_runner.py): sigma = ceil(log(n)^2),
except IF-G (sigma = 2n) and IF-L (log^2(n) nodes, linear edge sigma):
  * EX:       classic one-edge exchange (k = 1, uniform edge sampling)
  * RW:       random walk mutation (sigma = log^2(n) added edges, Broder walk)
  * SGS:      scalarised sub-graph mutation (simplified version)
  * USGS:     unconnected sub-graph mutation (no edge filtering)
  * USGS-F:   USGS with edge filtering
  * USGS-PRE: USGS with pre-sorted edge lists
  * IF-G:     insertion-first global
  * IF-L:     insertion-first local
Our operators:
  * UCX:       pure union crossover (exact, registry name UNION)
  * XCX-S:     sampled XOR crossover (sigma = n/2, registry name XOR-S)
  * HYB-UCX-S: UCX-S + USGS-PRE, p_crossover = 0.4 (identical setup to ex05)

All 40 instances (n = 100, C1-C4), 20 repetitions, 100 generations, mu = lambda = 100,
same seed rule as the other experiments. Every job writes its CPU time (cpu_time.csv).
'''

REGISTRY_PATH = "results/approximations/ex09_bossek_grimme_comparison"
BG_MUTATORS = ["EX", "RW", "SGS", "USGS", "USGS-F", "USGS-PRE", "IF-G", "IF-L"]
OURS = ["UCX", "XCX-S", "HYB-UCX-S"]
CONFIGS = BG_MUTATORS + OURS
HYBRID_PC = 0.4
MU = 100
LAMBDAA = 100
GENS = 100


def setup_bg_mutator(graph, name, n):
    sigma = math.ceil(math.log(n) * math.log(n))
    if name == "EX":
        obj = EdgeExchangeMutator(EdgeSamplerUniform(graph.get_edges()), k = 1)
    elif name == "RW":
        obj = RandomWalkMutator(graph, sigma = sigma)
    elif name == "USGS":
        obj = USGMutator(graph, sigma = sigma, filter_edges = False)
    else:  # SGS, USGS-F, USGS-PRE, IF-G, IF-L as in ex04_runner.py
        return setup_mutator_by_name(graph, name, n)
    return lambda x: obj.create(x)


def make_runner(registry_path, max_gens=None):
    def run_experiment(jobid, params):
        path_to_instance = params["instance"]
        config = params["config"]
        repl = int(params["repl"])

        random.seed(repl)
        seed = random.randint(1, 1_000_000)
        random.seed(seed)

        graph = Graph.import_grapherator_format(path_to_instance)
        n = graph.get_n()

        gens = max_gens if max_gens is not None else GENS
        max_evals = MU + LAMBDAA * gens

        if config in BG_MUTATORS:
            algo_kwargs = dict(crossover=None, mutator=setup_bg_mutator(graph, config, n))
        elif config == "UCX":
            algo_kwargs = dict(crossover=setup_crossover(graph, "UNION", n), mutator=None)
        elif config == "XCX-S":
            algo_kwargs = dict(crossover=setup_crossover(graph, "XOR-S", n), mutator=None)
        elif config == "HYB-UCX-S":
            algo_kwargs = dict(crossover=setup_crossover(graph, "UNION-S", n),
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
    smoke = "--smoke" in sys.argv
    path_to_instances = "instances/100"
    instances = sorted((os.path.join(path_to_instances, f) for f in os.listdir(path_to_instances)),
                       key=lambda p: (int(p.rsplit("_", 1)[1].split(".")[0]), p))
    repls = list(range(1, 21))  # 20 repetitions
    path = REGISTRY_PATH
    if smoke:
        instances, repls, path = instances[:1], [1], REGISTRY_PATH + "_smoke"

    reg = build_registry(path, instances, CONFIGS, repls,
                         backend=JoblibRunnerBackend(ncores=os.cpu_count() - 1))
    print(reg)

    runner = make_runner(path, max_gens=2 if smoke else None)
    reg.run(runner, batchsize=3 * (os.cpu_count() - 1))

    print(reg)
    print("failed:", reg.get_failed())
    if reg.get_failed():
        reg.show_logs(reg.get_failed())

    res = reg.get_results(jobids=reg.get_done(), simplify=True)
    print(pd.DataFrame(res).to_string())
