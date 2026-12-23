#!/usr/bin/env python
import os
import random
import sys
import time

import pandas as pd

# expyrimenter is a git submodule under external/expyrimenter/ (see
# .gitmodules) -- it is its own top-level "Experiments" package, so it
# needs its own sys.path entry rather than living at the repo root.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
sys.path[:0] = [ROOT, os.path.join(ROOT, "external", "expyrimenter")]
os.chdir(ROOT)   # relative paths (instances/, results/) work from any working directory
from Experiments.Registry import Registry
from Experiments.Backend import JoblibRunnerBackend, SequentialRunnerBackend

from Graph.Graph import Graph
from EA.Algorithms import NSGA2
from common_crossover import setup_initializer, setup_crossover, objective_fun
from common_mutation import setup_mutator as setup_mutator_by_name
import common_hybrid as hybrid_setup

'''
HYBRIDS WITH SAMPLED CROSSOVER

The sampled crossover operators UCX-S and XCX-S (registry names UNION-S and XOR-S in
common_crossover.setup_crossover, sigma = n/2), each
combined with USGS-PRE in Mode 1 ("either/or") with p_crossover = 0.4, on all
40 instances (C1-C4, 10 each) with 20 repetitions and the same seeds as
ex01/ex03/ex02. References in the same registry:
  * HYB-XCX:  exact XCX + USGS-PRE, p_crossover = 0.4 (identical to ex03/ex02)
  * USGS-PRE: pure mutation (identical to ex01/ex02)

Every job additionally writes the CPU time of the optimisation (cpu_time.csv).
'''

REGISTRY_PATH = "results/approximations/ex05_sampled_hybrids"
SAMPLED_HYBRIDS = {"HYB-UCX-S": "UNION-S", "HYB-ICX-S": "INTER-S", "HYB-XCX-S": "XOR-S"}
CONFIGS = ["HYB-UCX-S", "HYB-XCX-S", "HYB-XCX", "USGS-PRE"]
HYBRID_PC = 0.4
MU = 100
LAMBDAA = 100
GENS = 100


def make_runner(registry_path, max_gens=None):
    """
    Builds the runner function expyrimenter calls as runner(jobid, params).
    max_gens overrides the generation budget for quick smoke tests.
    """

    def run_experiment(jobid, params):
        path_to_instance = params["instance"]
        config = params["config"]
        repl = int(params["repl"])

        # --- common random numbers: same seed for repl=k across all configurations (as ex01/ex03/ex02) ---
        random.seed(repl)
        seed = random.randint(1, 1_000_000)
        random.seed(seed)

        graph = Graph.import_grapherator_format(path_to_instance)
        n = graph.get_n()

        gens = max_gens if max_gens is not None else GENS
        max_evals = MU + LAMBDAA * gens

        if config in SAMPLED_HYBRIDS:
            algo_kwargs = dict(crossover=setup_crossover(graph, SAMPLED_HYBRIDS[config], n),
                               mutator=hybrid_setup.setup_mutator(graph, n), p_crossover=HYBRID_PC)
        elif config == "HYB-XCX":
            algo_kwargs = dict(crossover=hybrid_setup.setup_crossover(graph, n),
                               mutator=hybrid_setup.setup_mutator(graph, n), p_crossover=HYBRID_PC)
        elif config == "USGS-PRE":
            algo_kwargs = dict(crossover=None, mutator=setup_mutator_by_name(graph, "USGS-PRE", n))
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
    repls = list(range(1, 21))  # 20 repetitions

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
