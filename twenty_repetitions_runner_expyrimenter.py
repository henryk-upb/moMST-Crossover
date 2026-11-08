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
from crossover_runner_expyrimenter import setup_initializer, setup_crossover, objective_fun
from operator_comparison_runner_expyrimenter import setup_mutator as setup_mutator_by_name
import pc_sweep_exact_xor_runner_expyrimenter as hybrid_setup

'''
EX26: REPETITIONS 11-20 FOR THE STATISTICAL TESTS OF THE EVALUATION CHAPTERS

The per-instance Wilcoxon-Mann-Whitney tests of the thesis use 10 repetitions per instance.
This registry adds repetitions 11-20 for every configuration of the three evaluation chapters,
so that the tests can be repeated with 20 repetitions per instance (repetitions 1-10 come from
ex10/ex18/ex19/ex20). Same setup and seed rule as those registries (repl = k -> same seed for
all configurations), on all 40 instances (C1-C4, n = 100):
  * UNION, INTER, XOR:        pure exact crossover (as ex10)
  * UNION-S, INTER-S, XOR-S:  pure sampled crossover, sigma = n/2 (as ex18)
  * USGS-PRE:                 pure mutation (as ex10)
  * HYB-XCX:                  exact XCX + USGS-PRE, either/or, p_c = 0.4 (as ex17/ex19 HYBRID-0.4, ex20)
  * HYB-UCX-S, HYB-XCX-S:     sampled crossover + USGS-PRE, either/or, p_c = 0.4 (as ex20)

  python twenty_repetitions_runner_expyrimenter.py
'''

REGISTRY_PATH = "results/approximations/ex26_twenty_repetitions"
PURE_CROSSOVER = ["UNION", "INTER", "XOR", "UNION-S", "INTER-S", "XOR-S"]
SAMPLED_HYBRIDS = {"HYB-UCX-S": "UNION-S", "HYB-XCX-S": "XOR-S"}
CONFIGS = PURE_CROSSOVER + ["USGS-PRE", "HYB-XCX"] + list(SAMPLED_HYBRIDS)
REPLS = list(range(11, 21))
HYBRID_PC = 0.4
MU = 100
LAMBDAA = 100
GENS = 100


def make_runner(registry_path, max_gens=None):
    def run_experiment(jobid, params):
        path_to_instance = params["instance"]
        config = params["config"]
        repl = int(params["repl"])

        # common random numbers: same seed for repl = k across all configurations (as ex10-ex20)
        random.seed(repl)
        seed = random.randint(1, 1_000_000)
        random.seed(seed)

        graph = Graph.import_grapherator_format(path_to_instance)
        n = graph.get_n()

        gens = max_gens if max_gens is not None else GENS
        max_evals = MU + LAMBDAA * gens

        if config in PURE_CROSSOVER:
            algo_kwargs = dict(crossover=setup_crossover(graph, config, n), mutator=None)
        elif config == "USGS-PRE":
            algo_kwargs = dict(crossover=None, mutator=setup_mutator_by_name(graph, "USGS-PRE", n))
        elif config == "HYB-XCX":
            algo_kwargs = dict(crossover=hybrid_setup.setup_crossover(graph, n),
                               mutator=hybrid_setup.setup_mutator(graph, n), p_crossover=HYBRID_PC)
        elif config in SAMPLED_HYBRIDS:
            algo_kwargs = dict(crossover=setup_crossover(graph, SAMPLED_HYBRIDS[config], n),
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


def instance_list(path_to_instances="instances/100"):
    return sorted((os.path.join(path_to_instances, f) for f in os.listdir(path_to_instances)),
                  key=lambda p: (int(p.rsplit("_", 1)[1].split(".")[0]), p))


if __name__ == "__main__":
    reg = build_registry(REGISTRY_PATH, instance_list(), CONFIGS, REPLS,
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
